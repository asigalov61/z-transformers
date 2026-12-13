#===================================================================================================================
#
# Legacy Python Module
#
# Partial legacy x-transformers v2.3.1 code With useful modifications as a stand-alone Python module
#
# Version 1.0
#
# Original source code courtesy of lucidrains
# https://github.com/lucidrains/x-transformers
#
# Original source code retrieved on 04/30/2025
# Original version 2.3.1 / Commit 458bc12
#
# Project Los Angeles
# Tegridy Code 2026
#
#===================================================================================================================
#
# Critical dependencies
#
# !pip install torch
# !pip install einops
# !pip install einx
# !pip install numpy
# !pip install scikit-learn
# !pip install matplotlib
#
#===================================================================================================================

from __future__ import annotations

import os
from typing import Literal

from .midi import TMIDIX
import torch
from torch import Tensor
from torch.amp import autocast
from torch.utils.data import Dataset

os.environ['USE_FLASH_ATTENTION'] = '1'

from z_transformers import (
    AutoregressiveWrapper,
    Decoder,
    Encoder,
    TransformerWrapper,
)

#=================================================================================================================================
# Binary classifier fuctions
# https://github.com/lucidrains/x-transformers/pull/264
#=================================================================================================================================

class ClsInferenceDataset(Dataset):
    """
    Dataset for pairs (src_seq, label).
    src_seq: list of token IDs (ints).
    label: single int or float (0 or 1).
    """
    def __init__(self, data_pairs):
        self.data_pairs = data_pairs

    def __len__(self):
        return len(self.data_pairs)

    def __getitem__(self, idx):
        src_seq = self.data_pairs[idx]
        x = torch.tensor(src_seq, dtype=torch.long)
        return x

def build_cls_model(num_tokens=18819,
                    max_seq_len=1024,
                    logits_dim=1,
                    use_cls_token=True,
                    squeeze_out_last_dim=True,
                    average_pool_embed=False,
                    dim=1024,
                    depth=8,
                    heads=8,
                    attn_flash=True,
                    rotary_pos_emb=False,
                    device='cuda'
                   ):

    """
    Constructs the Transformer model that outputs a single logit per input.
    """

    model = TransformerWrapper(
        num_tokens=num_tokens,
        max_seq_len=max_seq_len,
        logits_dim=logits_dim,
        use_cls_token=use_cls_token,
        squeeze_out_last_dim = squeeze_out_last_dim,
        average_pool_embed=average_pool_embed,
        attn_layers=Encoder(dim=dim,
                            depth=depth,
                            heads=heads,
                            attn_flash=attn_flash,
                            rotary_pos_emb=rotary_pos_emb
                           )
    )

    return model.to(device)

def load_cls_model(checkpoint_path, device='cuda', **kwargs):
    
    """
    Rebuilds the architecture, loads weights.
    """
    
    model = build_cls_model(device=device, **kwargs)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    
    return model

def cls_predict(model,
                seqs,
                batch_size=8,
                threshold=0.5,
                seq_len=1024,
                pad_token=18818,
                device='cuda'
               ):
    
    """
    Returns two lists:
      - probs: float probabilities  
      - preds: int 0/1 predictions  
    """
    
    def collate_fn(batch):
        # batch: list of sequences (list/1D-tensor)
        tensors = [s[:seq_len].detach().clone() for s in batch]
        max_len = min(seq_len, max(t.size(0) for t in tensors))
        padded = torch.full((len(tensors), max_len), pad_token, dtype=torch.long)
        for i, t in enumerate(tensors):
            L = t.size(0)
            padded[i, :L] = t
        return padded

    ds = ClsInferenceDataset(seqs)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    all_probs = []
    all_preds = []

    model.to(device)
    model.eval()
    
    with torch.inference_mode():
        for x in loader:
            
            x = x.to(device)                       # [B, L] (truncated & padded)
            
            logits = model(x).squeeze()            # [B]
            
            probs = torch.sigmoid(logits)         # [B]
            
            preds = (probs >= threshold).long()

            probs = probs.cpu().tolist()
            preds = preds.cpu().tolist()

            if type(preds) == list:
                all_probs.extend(probs)
                all_preds.extend(preds)

            else:
                all_probs.append(probs)
                all_preds.append(preds)                

    return all_preds, all_probs

#=================================================================================================================================
# Sequences probabilities and scores functions
#=================================================================================================================================

import inspect
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def print_probs_scoring_guide():
    print(inspect.getdoc(probs_scoring_guide))

def probs_scoring_guide():

    """
    Return dictionary structure and metric descriptions for generate_with_probs / score_sequences.
    
    Returns
    -------
    result : dict
        A dictionary containing token-level and sequence-level scoring information.
    
        Keys
        ----
        tokens : torch.Tensor
            Tensor of token ids for each batch entry. Shape (batch, seq_len).
            - Meaning: Generated tokens (for generate_with_probs) or the original
              input sequences (for score_sequences).
            - Interpretation: Map ids to text with your tokenizer to inspect outputs.
    
        token_probs : List[List[float]]
            Per-batch lists of probabilities assigned to each chosen token at the time
            it was produced. Values in [0, 1].
            - Meaning: Softmax probability for the selected token at each step.
            - Interpretation: Higher → model more confident about that token. Do not
              multiply many token_probs directly (underflow risk); use log-probs.
    
        token_logprobs : List[List[float]]
            Per-batch lists of natural log probabilities (nats) for each chosen token:
            log p(x_t | x_<t).
            - Meaning: Numerically stable per-token log-probabilities.
            - Interpretation: Less negative = more likely. Sum these to get sequence_logprobs.
    
        token_scores : List[List[float]]
            Per-batch lists of token negative log-probabilities (NLL) computed as -log p.
            - Meaning: Token-level loss (positive).
            - Interpretation: Lower = model found token less surprising. Useful to spot spikes.
    
        sequence_logprobs : List[float]
            Sum of token log-probabilities for each sequence (nats): sum_t log p(x_t | x_<t).
            - Meaning: Canonical sequence score; additive and numerically stable.
            - Interpretation: Use this to compare sequences. Higher (less negative) is better.
    
        nll : List[float]
            Negative sequence log-probabilities (nats): -sequence_logprobs.
            - Meaning: Sequence-level negative log-likelihood (loss).
            - Interpretation: Lower NLL indicates a sequence the model finds more probable.
    
        sequence_probs : List[float]
            Numeric probabilities computed as exp(sequence_logprobs) (float64 when possible).
            - Meaning: Absolute probability of the full sequence.
            - Interpretation: Often underflows to 0.0 for realistic lengths; prefer sequence_logprobs.
    
        sequence_prob_display : List[str]
            Human-readable string for sequence probability. If numeric underflow occurs,
            this shows an approximate scientific form (e.g., "~10^-550.65").
            - Meaning: Readable magnitude of the sequence probability.
            - Interpretation: Use this for reporting instead of raw sequence_probs when it is 0.0.
    
        mask : torch.Tensor
            Boolean tensor indicating which positions were included in scoring.
            Shape (batch, scored_len). False for padded positions or tokens after the first EOS.
            - Meaning: Aligns token-level lists with original sequence positions.
            - Interpretation: Use to ignore padded or post-EOS tokens in aggregates.
    
        metadata : dict
            Miscellaneous run information such as:
            - prompt_len : int or list[int] — length of prompt tokens (if applicable)
            - generated_len : int — number of generated tokens (generate_with_probs)
            - temperature : float — sampling temperature used
            - seq_len : int — original sequence length (score_sequences)
            - Interpretation: Useful for reproducing runs and normalizing comparisons.
    
        metrics : dict
            Per-sequence derived diagnostics (under result["metrics"]["per_sequence"]).
            Each entry contains:
            - sequence_index : int
            - token_count : int
            - sequence_logprob_nats : float
                Sum of log-probs (nats). Primary canonical score.
            - sequence_log10 : float
                Log10 of the sequence probability (for display).
            - sequence_prob_display : str
                Human-friendly scientific display of the sequence probability.
            - avg_logprob_per_token_nats : float
                Average log-prob per token (nats): (1/T) * sum_t log p.
                - Interpretation: Normalizes for length; higher (less negative) is better.
            - avg_logprob_per_token_bits : float
                Average log-prob per token in bits (divide nats by ln(2)).
                - Interpretation: Intuitive unit; lower bits = easier prediction.
            - geometric_mean_token_prob : str
                Geometric mean of token probabilities (display).
                - Interpretation: Typical per-token probability; quick sense of per-token confidence.
            - perplexity : float
                exp(-avg_logprob_per_token). Standard LM metric; lower is better.
    
    Notes
    -----
    - Use `sequence_logprobs` (or `nll`) as the authoritative score for comparisons and ranking.
    - Avoid relying on `sequence_probs` for comparisons because of floating-point underflow.
    - Prefer `avg_logprob_per_token_nats` or `perplexity` when comparing sequences of different lengths.
    - Token-level spikes in `token_scores` (large -log p) indicate surprising tokens and are useful
      for debugging prompts or model behavior.
    
    Examples
    --------
    # Example usage after calling generate_with_probs or score_sequences:
    res = generate_with_probs(...)
    print("Sequence logprob (nats):", res["sequence_logprobs"][0])
    print("Sequence prob (display):", res["sequence_prob_display"][0])
    print("Avg logprob/token (nats):", res["metrics"]["per_sequence"][0]["avg_logprob_per_token_nats"])
    print("Perplexity:", res["metrics"]["per_sequence"][0]["perplexity"])
    """

    return inspect.getdoc(probs_scoring_guide)

# --- helpers ---
def _safe_exp64(logp: float) -> Tuple[float, str]:
    lp64 = torch.tensor(logp, dtype=torch.float64)
    try:
        p64 = float(torch.exp(lp64).item())
    except Exception:
        p64 = 0.0
    if p64 == 0.0:
        log10_prob = float(lp64.item() / math.log(10.0))
        display = f"~10^{log10_prob:.2f}"
    else:
        display = f"{p64:.6e}"
    return p64, display

def _attach_metrics_to_result(result: Dict[str, Any]) -> Dict[str, Any]:
    seq_logprobs: List[float] = result.get("sequence_logprobs", [])
    token_logprobs: List[List[float]] = result.get("token_logprobs", [])
    token_probs: List[List[float]] = result.get("token_probs", [])
    metrics = {"per_sequence": []}
    for i, seq_lp in enumerate(seq_logprobs):
        toks_lp = token_logprobs[i] if i < len(token_logprobs) else []
        token_count = len(toks_lp)
        avg_lp = float(sum(toks_lp) / token_count) if token_count > 0 else 0.0
        avg_lp_bits = avg_lp / math.log(2.0)
        try:
            perplexity = math.exp(-avg_lp)
        except OverflowError:
            perplexity = float("inf")
        log10_prob = seq_lp / math.log(10.0)
        seq_prob_display = result.get("sequence_prob_display", [None]*len(seq_logprobs))[i]
        if seq_prob_display is None:
            seq_prob_display = f"~10^{log10_prob:.2f}"
        if token_count > 0:
            try:
                geom_mean = math.exp(avg_lp)
                geom_mean_display = f"{geom_mean:.6e}"
            except OverflowError:
                geom_mean_display = f"exp({avg_lp:.3f})"
        else:
            geom_mean_display = "n/a"
        metrics["per_sequence"].append({
            "sequence_index": i,
            "token_count": token_count,
            "sequence_logprob_nats": float(seq_lp),
            "sequence_log10": float(log10_prob),
            "sequence_prob_display": seq_prob_display,
            "avg_logprob_per_token_nats": float(avg_lp),
            "avg_logprob_per_token_bits": float(avg_lp_bits),
            "geometric_mean_token_prob": geom_mean_display,
            "perplexity": float(perplexity)
        })
    result["metrics"] = metrics
    return result

def _decode_token(tokenizer, tok_id: int) -> str:
    if tokenizer is None:
        return str(tok_id)
    try:
        if hasattr(tokenizer, "decode"):
            return tokenizer.decode([tok_id])
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            return tokenizer.convert_ids_to_tokens([tok_id])[0]
    except Exception:
        pass
    return str(tok_id)

# ---------------------------
# generate_with_probs (with diff)
# ---------------------------
@torch.inference_mode()
def generate_with_probs(
    model,
    prompts: torch.Tensor,
    seq_len: int,
    eos_token: Optional[int] = None,
    temperature: float = 1.0,
    prompt_lens: Optional[torch.Tensor] = None,
    filter_logits_fn: Optional[Callable] = None,
    filter_kwargs: Optional[Dict[str, Any]] = None,
    pad_value: Optional[int] = None,
    tokenizer = None,
    print_table: bool = False,
    device: Optional[torch.device] = None,
    verbose: bool = True,
    include_top1: bool = True,
    **kwargs
) -> Dict[str, Any]:
    """
    Generate sequences from an autoregressive model while collecting per-token probabilities,
    log-probabilities, scores and an optional "diff" view comparing sampled tokens to the
    model's top-1 (greedy) tokens.

    This function runs the model in inference mode and appends sampled tokens to the provided
    prompts until `seq_len` tokens have been generated (or until an `eos_token` ends all
    sequences). It supports temperature sampling, optional logits filtering, and returns
    detailed diagnostics useful for evaluation, debugging and analysis (per-token probs,
    cumulative sequence log-probabilities, NLL, perplexity, and a diff of sampled vs top-1).

    Key behaviors
    - Operates under `torch.inference_mode()` (no gradients).
    - If `prompt_lens` is provided, prompts are right-aligned into a padded buffer of the
      same shape as `prompts` before generation (useful when prompts are suffixes).
    - If `filter_logits_fn` is provided it is applied to raw logits before softmax.
    - If `temperature == 0.0` the function performs greedy decoding (argmax).
    - If `include_top1` is True, the function computes the top-1 token and its probability
      at each step (after optional filtering) and records whether the sampled token matched it.
    - If `eos_token` is provided, generation stops early when every batch item has produced
      an EOS; generated outputs after the first EOS are optionally padded with `pad_value`.
    - Returned numeric log-probabilities are in natural log (nats) and converted to float64
      for sequence-level aggregation to reduce numerical error.

    Parameters
    - model: A model object exposing a `net` callable with signature
      `logits = model.net(tokens, return_intermediates=True, cache=None, seq_start_pos=None, **kwargs)`.
      `logits` must be a tensor of shape (batch, seq, vocab) or a tuple/list whose first
      element is that tensor.
    - prompts (torch.Tensor): Integer token tensor of shape (batch, prompt_len) containing
      prompt tokens. Prompts are copied and extended in-place to produce generated sequences.
    - seq_len (int): Maximum number of tokens to generate per example (not counting prompt).
    - eos_token (Optional[int]): Token id that marks end-of-sequence. If provided, generation
      may stop early and outputs after the first EOS are optionally replaced with `pad_value`.
    - temperature (float): Sampling temperature. `0.0` forces greedy decoding.
    - prompt_lens (Optional[torch.Tensor]): Optional per-batch prompt lengths (int or tensor)
      used to right-align prompts into the generation buffer when prompts are suffixes.
    - filter_logits_fn (Optional[Callable]): Function applied to raw logits before softmax.
      Signature should accept `(logits, **filter_kwargs)` and return logits of same shape.
    - filter_kwargs (Optional[Dict[str, Any]]): Keyword arguments forwarded to `filter_logits_fn`.
    - pad_value (Optional[int]): Token id used to pad generated outputs after EOS (if any).
    - tokenizer: Optional tokenizer used to decode token ids for human-readable diffs and
      printed tables. If absent, token ids are stringified.
    - print_table (bool): If True, prints a human-readable table summarizing per-token stats.
    - device (Optional[torch.device]): Device to run generation on. Defaults to `prompts.device`.
    - verbose (bool): If True, prints progress messages during generation.
    - include_top1 (bool): If True, compute and return top-1 tokens, their probs/logprobs,
      and a `diff` structure listing positions where sampled != top-1.
    - **kwargs: Additional keyword arguments forwarded to `model.net`.

    Returns
    A dictionary with the following keys (types shown informally):
    - "tokens" (torch.Tensor): Generated tokens (batch, generated_len) as CPU tensor.
    - "token_probs" (List[List[float]]): Per-batch list of per-token sampling probabilities.
    - "token_logprobs" (List[List[float]]): Per-batch list of per-token log-probabilities (nats).
    - "token_scores" (List[List[float]]): Per-token scores (negative log-probabilities).
    - "sequence_logprobs" (List[float]): Sum of token log-probabilities per generated sequence.
    - "sequence_probs" (List[float]): Sequence probabilities (exp of sequence_logprobs) where
      numerically possible; extremely small values may be represented as 0.0.
    - "sequence_prob_display" (List[str]): Human-friendly display of sequence probability
      (either decimal or approximate 10^x form for tiny values).
    - "nll" (List[float]): Negative log-likelihood per sequence (i.e., -sequence_logprob).
    - "metadata" (dict): Contains "prompt_len", "generated_len", and "temperature".
    - "diff" (List[List[Dict]]): Per-batch list of dictionaries for positions where the sampled
      token differed from the top-1 token. Each dict contains:
        - "pos": position index within the generated span (0-based)
        - "token": sampled token id
        - "token_str": decoded sampled token (or id string)
        - "token_prob": sampled token probability
        - "top1_token": top-1 token id
        - "top1_token_str": decoded top-1 token
        - "top1_prob": top-1 probability
        - "match": boolean (always False for entries in diff)
    - If `include_top1` is True, additional keys are included:
      - "top1_tokens", "top1_token_probs", "top1_token_logprobs", "top1_matches"

    After the primary result is assembled the function attaches a "metrics" entry with:
    - "per_sequence": list of per-sequence metric dicts containing:
      - "sequence_index", "token_count", "sequence_logprob_nats", "sequence_log10",
        "sequence_prob_display", "avg_logprob_per_token_nats", "avg_logprob_per_token_bits",
        "geometric_mean_token_prob", "perplexity"

    Notes and caveats
    - Numerical stability: very small probabilities are clamped before log to avoid -inf;
      sequence probabilities that underflow are represented with an approximate 10^x string.
    - The function assumes the model's logits correspond to the next-token distribution for
      the last position of the provided input; it uses `logits[:, -1, :]` for sampling.
    - The function may raise exceptions if `model.net` returns tensors of unexpected shape
      or if device/dtype mismatches occur.
    - This function is intended for analysis and debugging; it is not optimized for maximal
      throughput in production sampling loops.

    Example (conceptual)
    >>> res = generate_with_probs(model, prompts, seq_len=20, temperature=0.8, tokenizer=tok)
    >>> print(res["metrics"]["per_sequence"][0]["perplexity"])
    """
    if filter_kwargs is None:
        filter_kwargs = {}
    if device is None:
        device = prompts.device
    if pad_value is None:
        pad_value = getattr(model, "pad_value", None)

    model.eval()
    with torch.inference_mode():
        prompts_in = prompts.to(device)
        b, t = prompts_in.shape

        if prompt_lens is not None:
            aligned = torch.full_like(prompts_in, pad_value)
            for i in range(b):
                L = int(prompt_lens[i].item()) if isinstance(prompt_lens[i], torch.Tensor) else int(prompt_lens[i])
                if L > 0:
                    aligned[i, -L:] = prompts_in[i, -L:]
            prompts_in = aligned

        out = prompts_in.clone()

        token_probs: List[List[float]] = [[] for _ in range(b)]
        token_logprobs: List[List[float]] = [[] for _ in range(b)]
        token_scores: List[List[float]] = [[] for _ in range(b)]
        seq_logprob_tensors = [torch.tensor(0.0, dtype=torch.float64) for _ in range(b)]

        top1_tokens: List[List[int]] = [[] for _ in range(b)]
        top1_token_probs: List[List[float]] = [[] for _ in range(b)]
        top1_token_logprobs: List[List[float]] = [[] for _ in range(b)]
        top1_matches: List[List[bool]] = [[] for _ in range(b)]

        greedy = (temperature == 0.0)

        if verbose:
            print("Generating sequence of max length:", seq_len)

        for sl in range(seq_len):
            max_seq_len = getattr(model, "max_seq_len", None)
            x = out if max_seq_len is None else out[:, -max_seq_len:]

            logits_out = model.net(x, return_intermediates=True, cache=None, seq_start_pos=None, **kwargs)
            logits = logits_out[0] if isinstance(logits_out, (tuple, list)) else logits_out
            logits = logits[:, -1, :]

            # top1 (greedy) from raw logits
            if include_top1:
                top1_ids = logits.argmax(dim=-1, keepdim=True)  # (batch,1)
                filtered_for_top1 = logits if filter_logits_fn is None else filter_logits_fn(logits, **filter_kwargs)
                probs_for_top1 = F.softmax(filtered_for_top1 / (temperature if temperature > 0 else 1.0), dim=-1)
                top1_p = probs_for_top1.gather(1, top1_ids).squeeze(1)
                top1_lp = torch.log(top1_p.clamp_min(1e-45)).to(dtype=torch.float64)

            if greedy:
                filtered_logits = logits if filter_logits_fn is None else filter_logits_fn(logits, **filter_kwargs)
                probs = F.softmax(filtered_logits / (temperature if temperature > 0 else 1.0), dim=-1)
                sample = logits.argmax(dim=-1, keepdim=True)
            else:
                filtered_logits = logits if filter_logits_fn is None else filter_logits_fn(logits, **filter_kwargs)
                probs = F.softmax(filtered_logits / temperature, dim=-1)
                sample = torch.multinomial(probs, 1)

            picked_probs = probs.gather(1, sample).squeeze(1)
            picked_logprobs = torch.log(picked_probs.clamp_min(1e-45)).to(dtype=torch.float64)

            out = torch.cat((out, sample), dim=-1)

            for i in range(b):
                p = float(picked_probs[i].cpu().item())
                lp = float(picked_logprobs[i].cpu().item())
                token_probs[i].append(p)
                token_logprobs[i].append(lp)
                token_scores[i].append(-lp)
                seq_logprob_tensors[i] = seq_logprob_tensors[i] + torch.tensor(lp, dtype=torch.float64)

                if include_top1:
                    tid = int(top1_ids[i].item())
                    tp = float(top1_p[i].cpu().item())
                    tlp = float(top1_lp[i].cpu().item())
                    top1_tokens[i].append(tid)
                    top1_token_probs[i].append(tp)
                    top1_token_logprobs[i].append(tlp)
                    top1_matches[i].append(int(sample[i].item()) == tid)

            if verbose and (sl % 32 == 0):
                print(f"{sl} / {seq_len}")

            if eos_token is not None:
                last_tokens = out[:, -1]
                if (last_tokens == eos_token).any(dim=-1).all():
                    if verbose:
                        print('Model called the end of sequence at:', sl, '/', seq_len)
                    break

        gen = out[:, t:].cpu()

        if eos_token is not None:
            for i in range(b):
                seq_full = out[i].cpu()
                eos_positions = (seq_full == eos_token).nonzero(as_tuple=False)
                if eos_positions.numel() > 0:
                    first_eos_idx = int(eos_positions[0].item())
                    gen_len_before_eos = max(0, first_eos_idx - t)
                    token_probs[i] = token_probs[i][:gen_len_before_eos]
                    token_logprobs[i] = token_logprobs[i][:gen_len_before_eos]
                    token_scores[i] = token_scores[i][:gen_len_before_eos]
                    seq_logprob_tensors[i] = torch.tensor(sum(token_logprobs[i]), dtype=torch.float64)
                    if include_top1:
                        top1_tokens[i] = top1_tokens[i][:gen_len_before_eos]
                        top1_token_probs[i] = top1_token_probs[i][:gen_len_before_eos]
                        top1_token_logprobs[i] = top1_token_logprobs[i][:gen_len_before_eos]
                        top1_matches[i] = top1_matches[i][:gen_len_before_eos]
                    if pad_value is not None:
                        start_mask = max(0, first_eos_idx - t)
                        if start_mask < gen.shape[1]:
                            gen[i, start_mask:] = pad_value

        sequence_logprobs: List[float] = [float(x.item()) for x in seq_logprob_tensors]
        sequence_probs: List[float] = []
        sequence_prob_display: List[str] = []
        nll: List[float] = []

        for lp in sequence_logprobs:
            pnum, disp = _safe_exp64(lp)
            sequence_probs.append(pnum)
            sequence_prob_display.append(disp)
            nll.append(-lp)

        result = {
            "tokens": gen,
            "token_probs": token_probs,
            "token_logprobs": token_logprobs,
            "token_scores": token_scores,
            "sequence_logprobs": sequence_logprobs,
            "sequence_probs": sequence_probs,
            "sequence_prob_display": sequence_prob_display,
            "nll": nll,
            "metadata": {
                "prompt_len": t,
                "generated_len": gen.shape[1],
                "temperature": temperature
            }
        }

        if include_top1:
            result.update({
                "top1_tokens": top1_tokens,
                "top1_token_probs": top1_token_probs,
                "top1_token_logprobs": top1_token_logprobs,
                "top1_matches": top1_matches
            })

        # build diff view: sampled != top1
        diff_all: List[List[Dict[str, Any]]] = [[] for _ in range(b)]
        if include_top1:
            for i in range(b):
                for pos, (sample_tok, sample_p, t1_tok, t1_p, match) in enumerate(zip(
                    [int(x) for x in gen[i].tolist()],
                    token_probs[i],
                    top1_tokens[i],
                    top1_token_probs[i],
                    top1_matches[i]
                )):
                    if not match:
                        diff_all[i].append({
                            "pos": pos,
                            "token": sample_tok,
                            "token_str": _decode_token(tokenizer, sample_tok),
                            "token_prob": sample_p,
                            "top1_token": int(t1_tok),
                            "top1_token_str": _decode_token(tokenizer, int(t1_tok)),
                            "top1_prob": t1_p,
                            "match": bool(match)
                        })
        result["diff"] = diff_all

        result = _attach_metrics_to_result(result)

        if print_table:
            for i in range(b):
                print("="*110)
                print(f"Batch {i}  (prompt_len={t})")
                print("-"*110)
                print(" idx | token        |   prob    |   logprob   |   cum_logp   | token_nll | top1_token (p) | match")
                print("-"*110)
                cum_logp = 0.0
                for idx, (p, lp, sc) in enumerate(zip(token_probs[i], token_logprobs[i], token_scores[i])):
                    cum_logp += lp
                    tok_id = int(gen[i, idx].item()) if idx < gen.shape[1] else -1
                    tok_display = _decode_token(tokenizer, tok_id)
                    if include_top1:
                        t1_id = top1_tokens[i][idx]
                        t1_p = top1_token_probs[i][idx]
                        match_mark = "*" if top1_matches[i][idx] else " "
                        print(f"{idx:3d} | {tok_display:>12s} | {p:9.6f} | {lp:11.6f} | {cum_logp:12.6f} | {sc:10.6f} | {_decode_token(tokenizer, t1_id):>12s} ({t1_p:5.3f}){match_mark}")
                    else:
                        print(f"{idx:3d} | {tok_display:>12s} | {p:9.6f} | {lp:11.6f} | {cum_logp:12.6f} | {sc:10.6f}")
                print("-"*110)
                print(f"Sequence logprob (nats): {result['sequence_logprobs'][i]:.6f} | Sequence prob: {result['sequence_prob_display'][i]} | NLL: {result['nll'][i]:.6f}")
                m = result["metrics"]["per_sequence"][i]
                print(f"Avg logprob/token: {m['avg_logprob_per_token_nats']:.6f} nats ({m['avg_logprob_per_token_bits']:.4f} bits) | Perplexity: {m['perplexity']:.6f}")
                if result["diff"][i]:
                    print("DIFF (sampled != top1) positions:")
                    for d in result["diff"][i]:
                        print(f" pos={d['pos']} token={d['token_str']}({d['token']}) p={d['token_prob']:.6f} | top1={d['top1_token_str']}({d['top1_token']}) p={d['top1_prob']:.6f}")
                else:
                    print("No diffs: sampled tokens matched top1 at every step.")
                print("="*110)

        return result

# ---------------------------
# score_sequences (with diff)
# ---------------------------
@torch.inference_mode()
def score_sequences(
    model,
    sequences: torch.Tensor,
    prompt_lens: Optional[torch.Tensor] = None,
    eos_token: Optional[int] = None,
    pad_value: Optional[int] = None,
    filter_logits_fn: Optional[Callable] = None,
    filter_kwargs: Optional[Dict[str, Any]] = None,
    tokenizer = None,
    print_table: bool = False,
    device: Optional[torch.device] = None,
    verbose: bool = False,
    include_top1: bool = True,
    **kwargs
) -> Dict[str, Any]:
    """
    Compute per-token and per-sequence likelihood statistics for given full sequences
    under an autoregressive model, optionally comparing each target token to the model's
    top-1 prediction and producing a diff of mismatches.

    This function scores provided sequences by computing the model's next-token distribution
    for each position and extracting the probability and log-probability assigned to the
    actual target token (i.e., the token that follows each input prefix). It supports
    masking of padding tokens, optional EOS-based truncation, and an optional logits filter.
    The function returns detailed per-token lists, aggregated sequence log-probabilities,
    NLLs, human-friendly probability displays, and diagnostic "diff" entries where the
    target token differs from the model's greedy top-1.

    Key behaviors
    - Operates under `torch.inference_mode()` (no gradients).
    - Expects `sequences` shaped (batch, seq_len). The function scores tokens at positions
      1..(seq_len-1) where each target is `sequences[:, pos]` and the corresponding input
      is `sequences[:, :pos]`.
    - If `filter_logits_fn` is provided it is applied to the model logits before softmax.
    - If `pad_value` is provided, positions where the target equals `pad_value` are masked
      out and not counted in sequence sums or per-token lists.
    - If `eos_token` is provided, tokens after the first EOS in each sequence are masked out.
    - If `include_top1` is True, the function computes top-1 ids and probabilities and
      records whether the target matched the top-1 at each scored position.

    Parameters
    - model: A model object exposing a `net` callable with signature
      `logits = model.net(tokens, return_intermediates=True, cache=None, seq_start_pos=None, **kwargs)`.
      `logits` must be a tensor of shape (batch, seq, vocab) or a tuple/list whose first
      element is that tensor.
    - sequences (torch.Tensor): Integer token tensor of shape (batch, seq_len) containing
      full sequences to be scored. The first token of each sequence is treated as context
      and scoring begins at the second token.
    - prompt_lens (Optional[torch.Tensor]): Optional per-batch prompt lengths; included in
      returned metadata for bookkeeping (does not change scoring logic).
    - eos_token (Optional[int]): Token id that marks end-of-sequence. If provided, tokens
      after the first EOS are excluded from scoring.
    - pad_value (Optional[int]): Token id used to indicate padding; masked positions are
      excluded from per-token lists and sequence aggregates.
    - filter_logits_fn (Optional[Callable]): Function applied to raw logits before softmax.
      Signature should accept `(logits, **filter_kwargs)` and return logits of same shape.
    - filter_kwargs (Optional[Dict[str, Any]]): Keyword arguments forwarded to `filter_logits_fn`.
    - tokenizer: Optional tokenizer used to decode token ids for human-readable diffs and
      printed tables. If absent, token ids are stringified.
    - print_table (bool): If True, prints a human-readable table summarizing per-token stats.
    - device (Optional[torch.device]): Device to run scoring on. Defaults to `sequences.device`.
    - verbose (bool): If True, prints progress or extra information (currently minimal).
    - include_top1 (bool): If True, compute and return top-1 tokens, their probs/logprobs,
      and a `diff` structure listing positions where target != top-1.
    - **kwargs: Additional keyword arguments forwarded to `model.net`.

    Returns
    A dictionary with the following keys:
    - "tokens" (torch.Tensor): The input `sequences` returned as a CPU tensor.
    - "token_probs" (List[List[float]]): Per-batch lists of probabilities assigned to each
      scored target token (masked positions removed).
    - "token_logprobs" (List[List[float]]): Per-batch lists of log-probabilities (nats).
    - "token_scores" (List[List[float]]): Per-token scores (negative log-probabilities).
    - "sequence_logprobs" (List[float]): Sum of log-probabilities over unmasked target tokens.
    - "sequence_probs" (List[float]): Sequence probabilities where numerically representable.
    - "sequence_prob_display" (List[str]): Human-friendly display of sequence probability.
    - "nll" (List[float]): Negative log-likelihood per sequence (i.e., -sequence_logprob).
    - "mask" (torch.BoolTensor): Boolean mask (batch, scored_len) indicating which target
      positions were included in scoring (True = scored).
    - "diff" (List[List[Dict]]): Per-batch list of dicts for positions where the target
      token did not match the model's top-1. Each dict contains:
        - "pos": index within the scored positions (0-based)
        - "token": target token id
        - "token_str": decoded target token (or id string)
        - "token_prob": probability assigned to the target token
        - "top1_token": top-1 token id
        - "top1_token_str": decoded top-1 token
        - "top1_prob": top-1 probability
        - "match": boolean (False for entries in diff)
    - "metadata" (dict): Contains "prompt_len" (if provided), "seq_len" (original sequence
      length), and "scored_len_per_batch" (number of scored tokens per batch item).
    - If `include_top1` is True, additional keys are included:
      - "top1_tokens", "top1_token_probs", "top1_token_logprobs", "top1_matches"

    After assembling the primary result the function attaches a "metrics" entry with:
    - "per_sequence": list of per-sequence metric dicts containing:
      - "sequence_index", "token_count", "sequence_logprob_nats", "sequence_log10",
        "sequence_prob_display", "avg_logprob_per_token_nats", "avg_logprob_per_token_bits",
        "geometric_mean_token_prob", "perplexity"

    Notes and caveats
    - The function expects `sequences` to contain at least two tokens per batch item; if
      `seq_len < 2` a minimal result with empty scored lists is returned.
    - Numerical stability: probabilities are clamped before log to avoid -inf; extremely
      small sequence probabilities are represented in approximate 10^x form.
    - The function may raise ValueError if `model.net` returns logits of unexpected shape.
    - This routine is intended for evaluation and analysis of model likelihoods rather than
      high-performance batched scoring in production.

    Example (conceptual)
    >>> res = score_sequences(model, sequences, pad_value=0, eos_token=2, tokenizer=tok)
    >>> print(res["metrics"]["per_sequence"][0]["avg_logprob_per_token_nats"])
    """
    if filter_kwargs is None:
        filter_kwargs = {}
    if device is None:
        device = sequences.device

    model.eval()
    with torch.inference_mode():
        sequences = sequences.to(device)
        b, L = sequences.shape

        if L < 2:
            empty = [[] for _ in range(b)]
            return {
                "tokens": sequences.cpu(),
                "token_probs": empty,
                "token_logprobs": empty,
                "token_scores": empty,
                "sequence_probs": [1.0 for _ in range(b)],
                "sequence_prob_display": [f"{1.0:.6e}" for _ in range(b)],
                "sequence_logprobs": [0.0 for _ in range(b)],
                "nll": [0.0 for _ in range(b)],
                "mask": torch.zeros((b, 0), dtype=torch.bool),
                "diff": [[] for _ in range(b)],
                "metadata": {"prompt_len": None if prompt_lens is None else (prompt_lens.tolist() if isinstance(prompt_lens, torch.Tensor) else prompt_lens),
                             "seq_len": L,
                             "scored_len": 0}
            }

        inputs = sequences[:, :-1]
        targets = sequences[:, 1:]

        logits_out = model.net(inputs, return_intermediates=True, cache=None, seq_start_pos=None, **kwargs)
        logits = logits_out[0] if isinstance(logits_out, (tuple, list)) else logits_out

        if logits.dim() != 3:
            raise ValueError(f"Expected logits with shape (b, seq, vocab), got {logits.shape}")

        filtered_logits = logits if filter_logits_fn is None else filter_logits_fn(logits, **(filter_kwargs or {}))
        probs = F.softmax(filtered_logits, dim=-1)
        targets_unsq = targets.unsqueeze(-1)
        picked_probs = probs.gather(dim=-1, index=targets_unsq).squeeze(-1)
        picked_logprobs = torch.log(picked_probs.clamp_min(1e-45)).to(dtype=torch.float64)

        if include_top1:
            top1_ids = probs.argmax(dim=-1)            # (b, seq)
            top1_p = probs.gather(-1, top1_ids.unsqueeze(-1)).squeeze(-1)
            top1_lp = torch.log(top1_p.clamp_min(1e-45)).to(dtype=torch.float64)

        mask = torch.ones_like(picked_probs, dtype=torch.bool)
        if pad_value is not None:
            mask = mask & (targets != pad_value)

        if eos_token is not None:
            for i in range(b):
                seq_full = sequences[i]
                eos_positions = (seq_full == eos_token).nonzero(as_tuple=False)
                if eos_positions.numel() > 0:
                    first_eos = int(eos_positions[0].item())
                    cutoff = max(0, first_eos - 1)
                    if cutoff + 1 < mask.shape[1]:
                        mask[i, cutoff+1:] = False

        token_probs: List[List[float]] = []
        token_logprobs: List[List[float]] = []
        token_scores: List[List[float]] = []
        sequence_logprobs: List[float] = []
        sequence_probs: List[float] = []
        sequence_prob_display: List[str] = []
        nll: List[float] = []

        top1_tokens: List[List[int]] = [[] for _ in range(b)]
        top1_token_probs: List[List[float]] = [[] for _ in range(b)]
        top1_token_logprobs: List[List[float]] = [[] for _ in range(b)]
        top1_matches: List[List[bool]] = [[] for _ in range(b)]

        diff_all: List[List[Dict[str, Any]]] = [[] for _ in range(b)]

        for i in range(b):
            row_mask = mask[i]
            row_probs = picked_probs[i]
            row_logps = picked_logprobs[i]
            kept_probs = row_probs[row_mask].cpu().tolist()
            kept_logps = row_logps[row_mask].cpu().tolist()
            kept_scores = [-lp for lp in kept_logps]
            token_probs.append([float(x) for x in kept_probs])
            token_logprobs.append([float(x) for x in kept_logps])
            token_scores.append([float(x) for x in kept_scores])

            if include_top1:
                t1_row = top1_ids[i]
                t1_p_row = top1_p[i]
                t1_lp_row = top1_lp[i]
                kept_t1_ids = t1_row[row_mask].cpu().tolist()
                kept_t1_ps = t1_p_row[row_mask].cpu().tolist()
                kept_t1_lps = t1_lp_row[row_mask].cpu().tolist()
                top1_tokens[i] = [int(x) for x in kept_t1_ids]
                top1_token_probs[i] = [float(x) for x in kept_t1_ps]
                top1_token_logprobs[i] = [float(x) for x in kept_t1_lps]
                kept_targets = targets[i][row_mask].cpu().tolist()
                top1_matches[i] = [int(t == top1) for t, top1 in zip(kept_targets, kept_t1_ids)]

                # build diff entries where target != top1
                for pos_idx, (tgt, tgt_p, t1, t1_p, match) in enumerate(zip(kept_targets, kept_probs, kept_t1_ids, kept_t1_ps, top1_matches[i])):
                    if not match:
                        diff_all[i].append({
                            "pos": pos_idx,
                            "token": int(tgt),
                            "token_str": _decode_token(tokenizer, int(tgt)),
                            "token_prob": float(tgt_p),
                            "top1_token": int(t1),
                            "top1_token_str": _decode_token(tokenizer, int(t1)),
                            "top1_prob": float(t1_p),
                            "match": bool(match)
                        })

            seq_lp_tensor = torch.tensor(sum(kept_logprobs := kept_logps), dtype=torch.float64)
            seq_lp = float(seq_lp_tensor.item())
            pnum, disp = _safe_exp64(seq_lp)
            sequence_logprobs.append(seq_lp)
            sequence_probs.append(pnum)
            sequence_prob_display.append(disp)
            nll.append(-seq_lp)

        result = {
            "tokens": sequences.cpu(),
            "token_probs": token_probs,
            "token_logprobs": token_logprobs,
            "token_scores": token_scores,
            "sequence_logprobs": sequence_logprobs,
            "sequence_probs": sequence_probs,
            "sequence_prob_display": sequence_prob_display,
            "nll": nll,
            "mask": mask.cpu(),
            "diff": diff_all,
            "metadata": {
                "prompt_len": None if prompt_lens is None else (prompt_lens.tolist() if isinstance(prompt_lens, torch.Tensor) else prompt_lens),
                "seq_len": L,
                "scored_len_per_batch": [int(m.sum().item()) for m in mask]
            }
        }

        if include_top1:
            result.update({
                "top1_tokens": top1_tokens,
                "top1_token_probs": top1_token_probs,
                "top1_token_logprobs": top1_token_logprobs,
                "top1_matches": top1_matches
            })

        result = _attach_metrics_to_result(result)

        if print_table:
            for i in range(b):
                print("=" * 120)
                header = f"Batch {i}  (seq_len={L})"
                if prompt_lens is not None:
                    header += f"  prompt_len={int(prompt_lens[i].item()) if isinstance(prompt_lens[i], torch.Tensor) else prompt_lens[i]}"
                print(header)
                print("-" * 120)
                print(" idx | token        |   prob    |   logprob   |   cum_logp   |   token_nll | top1_token (p) | match")
                print("-" * 120)
                cum_logp = 0.0
                pos_idx = 0
                for pos in range(1, L):
                    if not mask[i, pos-1]:
                        continue
                    tok_id = int(sequences[i, pos].item())
                    p = float(picked_probs[i, pos-1].cpu().item())
                    lp = float(picked_logprobs[i, pos-1].cpu().item())
                    cum_logp += lp
                    sc = -lp
                    if include_top1:
                        t1_id = top1_tokens[i][pos_idx]
                        t1_p = top1_token_probs[i][pos_idx]
                        match = top1_matches[i][pos_idx]
                        print(f"{pos_idx:3d} | {_decode_token(tokenizer, tok_id):>12s} | {p:9.6f} | {lp:11.6f} | {cum_logp:12.6f} | {sc:10.6f} | {_decode_token(tokenizer, t1_id):>12s} ({t1_p:5.3f}) | {match}")
                    else:
                        print(f"{pos_idx:3d} | {_decode_token(tokenizer, tok_id):>12s} | {p:9.6f} | {lp:11.6f} | {cum_logp:12.6f} | {sc:10.6f}")
                    pos_idx += 1
                print("-" * 120)
                print(f"Sequence logprob (nats): {result['sequence_logprobs'][i]:.6f} | Sequence prob: {result['sequence_prob_display'][i]} | NLL: {result['nll'][i]:.6f}")
                m = result["metrics"]["per_sequence"][i]
                print(f"Avg logprob/token: {m['avg_logprob_per_token_nats']:.6f} nats ({m['avg_logprob_per_token_bits']:.4f} bits) | Perplexity: {m['perplexity']:.6f}")
                if result["diff"][i]:
                    print("DIFF (target != top1) positions:")
                    for d in result["diff"][i]:
                        print(f" pos={d['pos']} token={d['token_str']}({d['token']}) p={d['token_prob']:.6f} | top1={d['top1_token_str']}({d['top1_token']}) p={d['top1_prob']:.6f}")
                else:
                    print("No diffs: target tokens matched top1 at every scored position.")
                print("=" * 120)

        return result

#=================================================================================================================================
# ETA functions
#=================================================================================================================================

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


def calculate_eta(
    hours_until_done: float,
    *,
    tz: str = "America/Los_Angeles",
    now: datetime | None = None,
    return_dict: bool = False,
    verbose: bool = True,
    ):
    
    """
    Compute an ETA timestamp based on the current time (or a provided time)
    in a specified timezone.

    Parameters
    ----------
    hours_until_done : float
        Number of hours remaining until completion.
    tz : str, optional
        IANA timezone name (default: "America/Los_Angeles").
    now : datetime or None, optional
        If provided, use this datetime as the starting point.
        If None, the current time in the given timezone is used.
    return_dict : bool, optional
        If True, return a dictionary with ETA components.
    verbose : bool, optional
        If True, print a formatted ETA string.

    Returns
    -------
    datetime or dict
        ETA as a datetime object or a dictionary (if return_dict=True).

    Examples
    --------
    
    # Simple ETA 5.5 hours from now
    calculate_eta(5.5)
    
    # ETA using a custom starting time in Tokyo
    from datetime import datetime
    calculate_eta(
        12,
        tz="Asia/Tokyo",
        now=datetime(2026, 1, 29, 8, 30),
    )
    
    # Get ETA as a dict without printing
    info = calculate_eta(3, verbose=False, return_dict=True)
    print(info["pretty"])
    """

    # Resolve timezone
    zone = ZoneInfo(tz)

    # Determine current time
    current_time = now.astimezone(zone) if now else datetime.now(zone)

    # Compute ETA
    eta = current_time + timedelta(hours=hours_until_done)

    # Format for printing
    pretty = eta.strftime("ETA: %A, %B %d %Y @ %H:%M")

    if verbose:
        print(pretty)

    if return_dict:
        return {
            "eta_datetime": eta,
            "year": eta.year,
            "month": eta.month,
            "day": eta.day,
            "hour": eta.hour,
            "minute": eta.minute,
            "second": eta.second,
            "timezone": tz,
            "pretty": pretty,
        }

    return eta

def calculate_training_run_eta(
    num_epochs: int,
    num_steps_per_epoch: int,
    sec_per_iter: float,
    *,
    cost_per_hr: float = 0.0,
    tz: str = "America/Los_Angeles",
    now: datetime | None = None,
    return_dict: bool = False,
    verbose: bool = True,
):
    """
    Compute ETA and cost for a full training run based on:
    - number of epochs
    - number of steps per epoch
    - seconds per iteration
    - optional cost per hour of compute

    Prints:
        - start time
        - ETA timestamp
        - per-epoch runtime (h/m/s)
        - total runtime (h/m/s)
        - cost per epoch
        - total run cost

    Returns:
        datetime or dict (if return_dict=True)

    Examples:

    # 2 epochs, 7770 steps each, 15.07 sec/iter, $5.3 per/hr
    calculate_training_run_eta(
        num_epochs=2,
        num_steps_per_epoch=7771,
        cost_per_hr=5.3,
        sec_per_iter=15.07,
    )
    
    # Get structured info without printing
    info = calculate_training_run_eta(
        3, 1000, 0.5,
        verbose=False,
        return_dict=True
    )
    print(info["eta_str"])
    """

    zone = ZoneInfo(tz)
    start_time = now.astimezone(zone) if now else datetime.now(zone)

    # Core calculations
    total_iters = num_epochs * num_steps_per_epoch
    total_seconds = total_iters * sec_per_iter
    epoch_seconds = num_steps_per_epoch * sec_per_iter

    eta = start_time + timedelta(seconds=total_seconds)

    # Formatting helpers
    def fmt(seconds: float) -> str:
        seconds = int(seconds)
        h = seconds // 3600
        m = (seconds % 3600) // 60
        s = seconds % 60
        return f"{h}h {m}m {s}s"

    # Cost calculations
    total_hours = total_seconds / 3600
    epoch_hours = epoch_seconds / 3600

    cost_epoch = epoch_hours * cost_per_hr
    cost_total = total_hours * cost_per_hr

    # Pretty strings
    start_str = start_time.strftime("%A, %B %d %Y @ %H:%M")
    eta_str = eta.strftime("%A, %B %d %Y @ %H:%M")

    if verbose:
        print(f"Start Time: {start_str}")
        print(f"ETA:        {eta_str}")
        print(f"Per Epoch:  {fmt(epoch_seconds)}")
        print(f"Total Run:  {fmt(total_seconds)}")
        print(f"Cost/Epoch: ${cost_epoch:,.2f}")
        print(f"Cost/Run:   ${cost_total:,.2f}")

    if return_dict:
        return {
            "start_time": start_time,
            "eta": eta,
            "start_str": start_str,
            "eta_str": eta_str,
            "epoch_seconds": epoch_seconds,
            "total_seconds": total_seconds,
            "epoch_runtime_hms": fmt(epoch_seconds),
            "total_runtime_hms": fmt(total_seconds),
            "epoch_hours": epoch_hours,
            "total_hours": total_hours,
            "cost_per_hr": cost_per_hr,
            "cost_epoch": cost_epoch,
            "cost_total": cost_total,
            "timezone": tz,
        }

    return eta

#=================================================================================================================================
# Autoregressive embeddings retrieval functions
#=================================================================================================================================

from contextlib import nullcontext
from typing import Dict, List, Optional, Set, Union

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

#===================================================================================================================
# Advanced Embeddings Retrieval Function for Autoregressive X-Transformers
#===================================================================================================================

def get_embeddings(
    model,
    inputs: torch.Tensor,
    pooling: str = 'mean',
    mask: Optional[torch.Tensor] = None,
    token_ids: Optional[List[int]] = None,
    token_weights: Optional[Dict[int, float]] = None,
    layer_index: int = -1,
    normalize: bool = False,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.bfloat16,
    pad_idx: int = 18819,
    use_amp: bool = True,
    verbose: bool = True,
    _max_concat_tokens: Optional[int] = None,
    ) -> np.ndarray:
    
    """
    Get embeddings for a single batch of inputs.
    
    Parameters
    ----------
    model : AutoregressiveWrapper
        Your trained transformer model
    inputs : torch.Tensor
        Input token sequences of shape (batch, seq_len)
    pooling : str
        Pooling strategy: 'mean' or 'concat'
    mask : Optional[torch.Tensor]
        Boolean mask, True for valid tokens. Auto-generated if None
    token_ids : Optional[List[int]]
        Token IDs to include. Works independently or with token_weights.
    token_weights : Optional[Dict[int, float]]
        Token ID to weight/priority mapping:
        - 'mean': weights for weighted average
        - 'concat': priority scores for selection when limiting count
        - If provided WITHOUT token_ids: keys become the filter
        - If provided WITH token_ids: only tokens in BOTH are used (intersection)
    layer_index : int
        Which layer's hidden states to use (-1 for last)
    normalize : bool
        L2-normalize output embeddings
    device : Optional[torch.device]
        Device for inference
    dtype : torch.dtype
        Dtype for autocast
    pad_idx : int
        Padding token index
    use_amp : bool
        Use automatic mixed precision
    verbose : bool
        Print warnings and info
    _max_concat_tokens : Optional[int]
        Internal: pre-computed max tokens for concat mode
    
    Returns
    -------
    np.ndarray
        Embeddings array:
        - 'mean': (batch, dim)
        - 'concat': (batch, max_tokens * dim)
    """
    
    model.eval()
    
    if device is None:
        device = next(model.parameters()).device
    
    inputs = inputs.to(device)
    
    if inputs.ndim == 1:
        inputs = inputs.unsqueeze(0)
    
    batch_size, seq_len = inputs.shape
    
    if mask is None:
        mask = (inputs != pad_idx)
    else:
        mask = mask.to(device)
    
    if mask.dtype != torch.bool:
        mask = mask.bool()
    
    if hasattr(model, 'net'):
        net_model = model.net
    else:
        net_model = model
    
    if use_amp and device.type == 'cuda':
        ctx = torch.amp.autocast(device_type='cuda', dtype=dtype)
    else:
        ctx = nullcontext()
    
    try:
        with torch.no_grad():
            with ctx if use_amp else nullcontext():
                output = net_model(
                    inputs,
                    mask=mask if mask.ndim == 2 else mask.squeeze(),
                    return_intermediates=True,
                )
                
                if isinstance(output, tuple) and len(output) == 2:
                    _, intermediates = output
                else:
                    intermediates = None
                
                hidden = _extract_hidden_states(intermediates, layer_index, verbose=verbose)
                
                if hidden is None:
                    raise ValueError("Could not extract hidden states")
                
    except Exception as e:
        if verbose:
            print(f"Warning: Could not extract hidden states, using token embeddings. Error: {e}")
        hidden = _get_token_embeddings(net_model, inputs)
    
    seq_mask = (inputs != pad_idx)
    seq_mask_expanded = seq_mask.unsqueeze(-1)
    hidden = hidden * seq_mask_expanded.float()
    
    # Compute effective token IDs with INTUITIVE logic
    effective_token_ids = _compute_effective_token_ids(token_ids, token_weights)
    
    if pooling == 'mean':
        emb = _mean_pooling(hidden, inputs, seq_mask, effective_token_ids, token_weights, verbose=verbose)
    elif pooling == 'concat':
        emb = _concat_pooling(hidden, inputs, seq_mask, effective_token_ids, token_weights, 
                             max_tokens=_max_concat_tokens, verbose=verbose)
    else:
        raise ValueError(f"Unknown pooling strategy: {pooling}. Use 'mean' or 'concat'")
    
    if normalize:
        emb = F.normalize(emb, p=2, dim=-1)
    
    return emb.cpu().detach().numpy()


#===================================================================================================================
# Batched Processing Function
#===================================================================================================================

def get_embeddings_batched(
    model,
    sequences: List[List[int]],
    pooling: str = 'mean',
    token_ids: Optional[List[int]] = None,
    token_weights: Optional[Dict[int, float]] = None,
    max_seq_len: int = 8192,
    pad_idx: int = 18819,
    batch_size: int = 8,
    use_amp: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    verbose: bool = True,
    show_progress: bool = True,
    normalize: bool = False,
    ) -> np.ndarray:
    
    """
    Process multiple sequences in TRUE batches for memory efficiency.
    
    Parameters
    ----------
    model : AutoregressiveWrapper
        Your trained transformer model
    sequences : List[List[int]]
        List of token sequences (list of lists)
    pooling : str
        Pooling strategy: 'mean' or 'concat'
    token_ids : Optional[List[int]]
        Token IDs to include
    token_weights : Optional[Dict[int, float]]
        Token ID to weight/priority mapping
    max_seq_len : int
        Maximum sequence length
    pad_idx : int
        Padding token index
    batch_size : int
        Batch size for processing
    use_amp : bool
        Use automatic mixed precision
    dtype : torch.dtype
        Dtype for autocast
    verbose : bool
        Print messages
    show_progress : bool
        Show tqdm progress bar
    normalize : bool
        L2-normalize output embeddings
    
    Returns
    -------
    np.ndarray
        Embeddings array with consistent dimensions
    """
    
    model.eval()
    
    num_sequences = len(sequences)
    
    if verbose:
        print(f"Processing {num_sequences} sequences in batches of {batch_size}...")
    
    # For concat mode: pre-scan to find max matching tokens across ALL sequences
    max_concat_tokens = None
    if pooling == 'concat':
        effective_token_ids = _compute_effective_token_ids(token_ids, token_weights)
        max_concat_tokens = _scan_max_matching_tokens(sequences, effective_token_ids, pad_idx, max_seq_len)
        if verbose and max_concat_tokens is not None:
            print(f"Auto-detected max matching tokens: {max_concat_tokens}")
        elif verbose and max_concat_tokens == 0:
            print("Warning: No sequences contain matching token IDs, using 1 token placeholder")
            max_concat_tokens = 1
    
    all_embeddings = []
    num_batches = (num_sequences + batch_size - 1) // batch_size
    
    batch_iterator = tqdm(range(num_batches), desc="Extracting embeddings", disable=not (show_progress and verbose)) if show_progress and verbose else range(num_batches)
    
    for batch_idx in batch_iterator:
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, num_sequences)
        
        batch_sequences = sequences[start_idx:end_idx]
        max_len_in_batch = min(max_seq_len, max(len(seq) for seq in batch_sequences))
        
        padded_batch = []
        for seq in batch_sequences:
            if len(seq) > max_len_in_batch:
                seq = seq[:max_len_in_batch]
            else:
                seq = seq + [pad_idx] * (max_len_in_batch - len(seq))
            padded_batch.append(seq)
        
        batch_inputs = torch.tensor(padded_batch, dtype=torch.long)
        
        batch_embeddings = get_embeddings(
            model,
            batch_inputs,
            pooling=pooling,
            token_ids=token_ids,
            token_weights=token_weights,
            pad_idx=pad_idx,
            use_amp=use_amp,
            dtype=dtype,
            verbose=verbose and batch_idx == 0,
            normalize=normalize,
            _max_concat_tokens=max_concat_tokens,
        )
        
        all_embeddings.append(batch_embeddings)
    
    final_embeddings = np.concatenate(all_embeddings, axis=0)
    
    if verbose:
        print(f"Final embeddings shape: {final_embeddings.shape}")
    
    return final_embeddings

#===================================================================================================================
# Helper Functions
#===================================================================================================================

def _compute_effective_token_ids(token_ids: Optional[List[int]], token_weights: Optional[Dict[int, float]]) -> Optional[Set[int]]:
    """
    Compute effective token IDs with INTUITIVE logic:
    
    - token_ids=None, token_weights=None → None (all valid tokens)
    - token_ids=[...], token_weights=None → token_ids
    - token_ids=None, token_weights={...} → keys from token_weights
    - token_ids=[...], token_weights={...} → INTERSECTION (only tokens in BOTH)
    
    This ensures token_weights acts as a filter when provided, not just weights.
    """
    if token_ids is None and token_weights is None:
        return None
    
    token_ids_set = set(token_ids) if token_ids is not None else None
    weights_keys_set = set(token_weights.keys()) if token_weights is not None else None
    
    if token_ids_set is None and weights_keys_set is not None:
        # Only token_weights provided: use its keys as filter
        return weights_keys_set
    elif token_ids_set is not None and weights_keys_set is None:
        # Only token_ids provided: use token_ids as filter
        return token_ids_set
    elif token_ids_set is not None and weights_keys_set is not None:
        # Both provided: INTERSECTION (only tokens in BOTH lists)
        # This is the key fix for intuitive behavior
        intersection = token_ids_set & weights_keys_set
        if len(intersection) == 0:
            # Warn but fall back to token_ids (more permissive)
            print(f"Warning: token_ids and token_weights have no overlap. Using token_ids only.")
            return token_ids_set
        return intersection
    else:
        return None

def _scan_max_matching_tokens(sequences: List[List[int]], 
                              token_ids: Optional[Set[int]], 
                              pad_idx: int, 
                              max_seq_len: int) -> int:
    """
    Scan all sequences to find maximum number of tokens matching token_ids.
    """
    if token_ids is None:
        return max(min(len(seq), max_seq_len) for seq in sequences) if sequences else 0
    
    max_count = 0
    for seq in sequences:
        truncated = seq[:max_seq_len]
        count = sum(1 for tok in truncated if tok in token_ids and tok != pad_idx)
        max_count = max(max_count, count)
    
    return max_count

def _extract_hidden_states(intermediates, layer_index: int = -1, verbose: bool = True):
    """Extract hidden states from LayerIntermediates object."""
    if intermediates is None:
        if verbose:
            print("Warning: intermediates is None")
        return None
    
    if hasattr(intermediates, 'layer_hiddens') and intermediates.layer_hiddens is not None:
        if len(intermediates.layer_hiddens) > 0:
            return intermediates.layer_hiddens[layer_index]
    
    if hasattr(intermediates, 'hiddens') and intermediates.hiddens is not None:
        if len(intermediates.hiddens) > 0:
            return intermediates.hiddens[layer_index]
    
    if hasattr(intermediates, 'attn_intermediates') and intermediates.attn_intermediates is not None:
        if len(intermediates.attn_intermediates) > 0:
            attn_int = intermediates.attn_intermediates[layer_index]
            if hasattr(attn_int, 'values') and attn_int.values is not None:
                return attn_int.values
    
    if verbose:
        print("Warning: Could not find layer_hiddens in intermediates")
    
    return None


def _get_token_embeddings(net_model, inputs: torch.Tensor):
    """Get token embeddings directly from embedding layer."""
    if hasattr(net_model, 'token_emb'):
        if hasattr(net_model.token_emb, 'emb'):
            return net_model.token_emb.emb(inputs)
        else:
            return net_model.token_emb(inputs)
    elif hasattr(net_model, 'emb'):
        return net_model.emb(inputs)
    else:
        raise ValueError("Could not find embedding layer in model")

def _mean_pooling(
    hidden: torch.Tensor, 
    inputs: torch.Tensor,
    mask: torch.Tensor, 
    token_ids: Optional[Set[int]],
    token_weights: Optional[Dict[int, float]],
    verbose: bool = True
) -> torch.Tensor:
    """
    Mean pooling with token ID filtering and weighted averaging.
    """
    batch_size, seq_len, dim = hidden.shape
    device = hidden.device
    
    if mask.ndim > 2:
        mask = mask.squeeze()
    
    effective_mask = mask.clone()
    
    if token_ids is not None:
        token_mask = torch.zeros_like(mask, dtype=torch.bool, device=device)
        for tid in token_ids:
            token_mask = token_mask | (inputs == tid)
        effective_mask = effective_mask & token_mask
        
        if verbose and effective_mask.sum() == 0:
            print(f"Warning: No tokens match filter, falling back to all valid tokens")
            effective_mask = mask
    
    if token_weights is not None:
        weights = torch.zeros_like(effective_mask, dtype=torch.float32, device=device)
        
        for token_id, weight in token_weights.items():
            id_mask = (inputs == token_id) & effective_mask
            weights = weights.masked_fill(id_mask, float(weight))
        
        weights = weights.masked_fill(effective_mask & (weights == 0), 1.0)
        
        weighted_hidden = hidden * weights.unsqueeze(-1)
        sum_weighted = weighted_hidden.sum(dim=1)
        sum_weights = weights.sum(dim=1, keepdim=True).clamp(min=1e-9)
        return sum_weighted / sum_weights
    else:
        masked_hidden = hidden * effective_mask.unsqueeze(-1).float()
        sum_hidden = masked_hidden.sum(dim=1)
        count = effective_mask.sum(dim=1, keepdim=True).clamp(min=1e-9)
        return sum_hidden / count

def _concat_pooling(
    hidden: torch.Tensor, 
    inputs: torch.Tensor,
    mask: torch.Tensor, 
    token_ids: Optional[Set[int]],
    token_weights: Optional[Dict[int, float]],
    max_tokens: Optional[int],
    verbose: bool = True
) -> torch.Tensor:
    """
    Concat pooling with token ID filtering and weight-based priority selection.
    """
    batch_size, seq_len, dim = hidden.shape
    device = hidden.device
    
    if max_tokens is None:
        max_tokens = 1
    
    output_dim = max_tokens * dim
    
    all_token_embs = []
    
    for i in range(batch_size):
        seq_mask = mask[i]
        seq_inputs = inputs[i]
        
        if token_ids is not None:
            matching_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
            for tid in token_ids:
                matching_mask = matching_mask | ((seq_inputs == tid) & seq_mask)
            valid_indices = matching_mask.nonzero(as_tuple=True)[0]
        else:
            valid_indices = seq_mask.nonzero(as_tuple=True)[0]
        
        if len(valid_indices) == 0:
            emb = torch.zeros(dim, device=device)
            emb = F.pad(emb, (0, output_dim - dim))
            all_token_embs.append(emb)
            continue
        
        matching_embs = hidden[i, valid_indices, :]
        
        if token_weights is not None and len(valid_indices) > max_tokens:
            weights_list = []
            for idx in valid_indices:
                tok_id = seq_inputs[idx].item()
                weights_list.append(token_weights.get(tok_id, 1.0))
            
            sorted_pairs = sorted(zip(range(len(valid_indices)), weights_list), 
                                key=lambda x: x[1], reverse=True)
            top_indices = [valid_indices[p[0]] for p in sorted_pairs[:max_tokens]]
            matching_embs = hidden[i, torch.tensor(top_indices, device=device), :]
        elif len(valid_indices) > max_tokens:
            matching_embs = matching_embs[:max_tokens]
        
        if len(valid_indices) < max_tokens:
            padding_needed = max_tokens - len(valid_indices)
            padding = torch.zeros(padding_needed, dim, device=device)
            matching_embs = torch.cat([matching_embs, padding], dim=0)
        
        emb = matching_embs.reshape(-1)
        all_token_embs.append(emb)
    
    return torch.stack(all_token_embs, dim=0)

#=================================================================================================================================
# Non-Autoregressive Encoder Embeddings Retrieval Functions
#=================================================================================================================================

def get_enc_embeddings(
    model,
    sequences: List[List[int]],
    seq_len: Optional[int] = 3072,
    seq_pad_idx: int = 385,
    batch_size: int = 64,
    save_every_num_batches: int = -1,
    save_file_path: str = "saved_embeddings.npy",
    device: Optional[torch.device] = None,
    normalize: bool = False,
    pooling: str = "auto",  # "auto" | "mean" | "weighted_mean"
    token_type_weights: Optional[Tuple[float, float, float]] = None,  # (onset_w, duration_w, pitch_w)
    use_bfloat16: bool = True,  # enable bfloat16 autocast when possible
    return_dtype: str = "float32",  # "float32" or "float16" for returned embeddings
    return_numpy: bool = False,
    verbose: bool = True,
    show_progress_bar: bool = True
    ) -> Union[Tensor, np.ndarray]:

    """
    Compute embeddings for a list of token sequences using a PyTorch model with optional bfloat16/autocast,
    pooling, normalization, and periodic saving.
    
    This function batches input token id sequences, pads/truncates them to a fixed length, runs the model
    in evaluation mode under `torch.no_grad()` and optional mixed-precision autocast, and returns a single
    tensor (or NumPy array) containing per-sequence embeddings. The model is expected to accept a LongTensor
    of token ids `x` and a boolean mask `mask` and to return either:
      - a 2-D tensor `(B, D)` of already-pooled embeddings, or
      - a 3-D tensor `(B, L, D)` of per-token embeddings (which will be pooled according to `pooling`).
    
    Key behaviors:
    - Sequences are padded with `seq_pad_idx` and masked so padding does not affect pooling.
    - If `seq_len` is provided, sequences longer than `seq_len` are truncated; otherwise the batch max length is used.
    - Mixed-precision autocast is used when `use_bfloat16` is True and supported by the device; the function
      falls back to the default autocast or no autocast if unavailable.
    - Supports three pooling modes for per-token embeddings:
        - `"auto"` or `"mean"`: simple masked mean pooling across tokens.
        - `"weighted_mean"`: weighted mean pooling by token type (onset/duration/pitch) inferred from token ids;
          weights are provided via `token_type_weights` and padding tokens are ignored.
    - Optionally L2-normalizes embeddings (in float32) when `normalize=True`.
    - Returned embeddings can be cast to `float16` for storage/transfer via `return_dtype`.
    - Embeddings are collected on CPU; intermediate results can be periodically saved to `save_file_path`.
    - If `return_numpy=True`, a NumPy array is returned; otherwise a CPU `torch.Tensor` is returned.
    
    Args:
        model (torch.nn.Module):
            PyTorch model used to compute embeddings. The model will be moved to `device` (or its current
            parameter device if `device` is None) and set to `eval()` for inference. The forward call must
            accept `x` (LongTensor) and `mask` (BoolTensor) and return embeddings when called with
            `return_embeddings=True`.
        sequences (List[List[int]]):
            Batch of token id sequences (each sequence is a list of ints). Can be empty; an empty result
            with shape `(0, 0)` will be returned in that case.
        seq_len (Optional[int], default=3072):
            Target sequence length for truncation/padding. If None, the maximum sequence length in the
            current batch is used.
        seq_pad_idx (int, default=385):
            Token id used for padding positions.
        batch_size (int, default=64):
            Number of sequences processed per forward pass.
        save_every_num_batches (int, default=-1):
            If > 0, the function will save accumulated embeddings to `save_file_path` every
            `save_every_num_batches` batches. A non-positive value disables periodic saving.
        save_file_path (str, default="saved_embeddings.npy"):
            File path used by `np.save` when periodic saving is enabled.
        device (Optional[torch.device], default=None):
            Device to run the model and tensors on. If None, the device of the model parameters is used.
        normalize (bool, default=False):
            If True, L2-normalize each embedding vector (done in float32 for numerical stability).
        pooling (str, default="auto"):
            Pooling strategy applied when model returns per-token embeddings:
              - "auto" or "mean": masked mean pooling.
              - "weighted_mean": weighted mean pooling by token type using `token_type_weights`.
            Any other value raises `ValueError`.
        token_type_weights (Optional[Tuple[float, float, float]], default=None):
            Per-token-type weights `(onset_w, duration_w, pitch_w)` used when `pooling="weighted_mean"`.
            If None, defaults to `(1.0, 1.0, 1.0)`. Token type ranges are inferred as:
              onset:   token_id in [0, 127]
              duration:token_id in [128, 255]
              pitch:   token_id in [256, 383]
        use_bfloat16 (bool, default=True):
            If True, attempts to use `torch.bfloat16` autocast for the device; falls back gracefully if not supported.
        return_dtype (str, default="float32"):
            Data type for returned embeddings: `"float32"` or `"float16"`. Internally embeddings are normalized
            in float32; casting to float16 happens just before collecting results if requested.
        return_numpy (bool, default=False):
            If True, the final result is returned as a NumPy array; otherwise a CPU `torch.Tensor` is returned.
        verbose (bool, default=True):
            If True, prints progress and short diagnostic messages via `tqdm`.
        show_progress_bar (bool, default=True)
            If True, displays tqdm progress bar.
    
    Returns:
        Union[torch.Tensor, numpy.ndarray]:
            - If `return_numpy` is False: a CPU `torch.Tensor` of shape `(N, D)` and dtype `torch.float32`
              or `torch.float16` depending on `return_dtype`.
            - If `return_numpy` is True: a NumPy array of shape `(N, D)` and dtype `np.float32` or `np.float16`.
            `N` is the total number of input sequences and `D` is the embedding dimensionality produced by the model.
    
    Raises:
        AssertionError:
            If `return_dtype` is not one of `"float32"` or `"float16"`.
        RuntimeError:
            If the model returns `None` for embeddings (indicates incorrect forward flags or model behavior).
        ValueError:
            If the model returns an embedding tensor with unexpected dimensionality or if `pooling` is unsupported.
    
    Notes:
        - The function uses `pad_and_mask` to produce `x` (LongTensor) and `mask` (BoolTensor). Padding tokens
          are ignored by pooling operations.
        - When `pooling="weighted_mean"`, if `token_ids` are not available or the model returns a 2-D tensor,
          the function falls back to masked mean pooling.
        - Periodic saving concatenates all embeddings collected so far and writes them with `np.save`. Save
          failures are caught and reported when `verbose=True` but do not abort processing.
        - The function runs the model under `torch.no_grad()` and sets `model.eval()`; it will move the model
          to `device` if provided.
        - For reproducible numeric behavior across devices, ensure the model and device support the requested
          autocast dtype (bfloat16) and that any randomness is controlled externally.
    
    Example:
        >>> # simple usage
        >>> embs = get_embeddings_bf16(model, sequences, seq_len=1024, batch_size=32, pooling="mean",
        ...                           normalize=True, return_dtype="float32", return_numpy=False)
    """

    assert return_dtype in ("float32", "float16"), "return_dtype must be 'float32' or 'float16'"

    model_device = next(model.parameters()).device if device is None else device
    model.to(model_device)
    model.eval()

    all_embs: List[Tensor] = []
    total_batches = math.ceil(len(sequences) / batch_size) if batch_size > 0 else 0

    if verbose:
        tqdm.write(
            f"[get_embeddings_bf16] sequences={len(sequences)}, batch_size={batch_size}, "
            f"batches={total_batches}, device={model_device}, seq_len={seq_len}, pooling={pooling}"
        )
        
    # Prepare autocast context using torch.amp.autocast
    autocast_ctx = None
    if use_bfloat16:
        try:
            autocast_ctx = torch.amp.autocast(device_type=model_device.type, dtype=torch.bfloat16)
        except Exception:
            try:
                autocast_ctx = torch.amp.autocast(device_type=model_device.type)
            except Exception:
                autocast_ctx = None
    else:
        try:
            autocast_ctx = torch.amp.autocast(device_type=model_device.type)
        except Exception:
            autocast_ctx = None

    with torch.inference_mode():
        batch_iter = range(0, len(sequences), batch_size)
        pbar = tqdm(batch_iter, disable=not show_progress_bar, total=total_batches, desc="Embedding batches")
        for batch_idx, i in enumerate(pbar):
            batch_seqs = sequences[i : i + batch_size]
            x, mask = pad_and_mask(batch_seqs, pad_idx=seq_pad_idx, seq_len=seq_len, device=model_device, verbose=verbose)
            # x: (B, L) LongTensor token ids, mask: (B, L) boolean

            # Run forward under autocast if available
            if autocast_ctx is not None:
                with autocast_ctx:
                    out = model(x, return_embeddings=True, mask=mask)
            else:
                out = model(x, return_embeddings=True, mask=mask)

            if out is None:
                raise RuntimeError("model returned None for embeddings. Check forward flags.")

            # Handle shapes
            if out.dim() == 2:
                # already pooled: (B, D)
                emb = out
            elif out.dim() == 3:
                # per-token embeddings: (B, L, D)
                if pooling in ("mean", "auto"):
                    emb = masked_mean_pool(out, mask, dim=1, verbose=verbose)
                elif pooling == "weighted_mean":
                    # Use token ids to compute per-token weights; fallback to mean if token ids missing
                    emb = masked_weighted_mean_pool(out, mask, token_ids=x, token_type_weights=token_type_weights, dim=1, verbose=verbose)
                else:
                    raise ValueError(f"unsupported pooling: {pooling}")
            else:
                raise ValueError(f"unexpected embedding tensor shape: {out.shape}")

            # Ensure embeddings are float32 for stable normalization/indexing
            if emb.dtype != torch.float32:
                emb = emb.float()

            # L2 normalize in float32
            if normalize:
                emb = F.normalize(emb, p=2, dim=-1)

            # Optionally cast to float16 for return/storage
            if return_dtype == "float16":
                emb = emb.half()

            all_embs.append(emb.cpu())

            # Update progress bar postfix with shapes and dtype
            if verbose:
                pbar.set_postfix({"batch": batch_idx + 1, "emb_shape": f"{emb.shape}", "dtype": str(emb.dtype)})

            # Save intermediate results periodically
            if save_every_num_batches > 0:
                # compute 0-based batch number
                bnum = batch_idx
                if (bnum + 1) % save_every_num_batches == 0:
                    try:
                        concatenated = torch.cat(all_embs, dim=0).numpy()
                        np.save(save_file_path, concatenated)
                        if verbose:
                            tqdm.write(f"[get_embeddings_bf16] saved {concatenated.shape[0]} embeddings to {save_file_path}")
                    except Exception as e:
                        # Do not crash the whole run for a save failure; report if verbose
                        if verbose:
                            tqdm.write(f"[get_embeddings_bf16] warning: failed to save embeddings: {e}")

    if len(all_embs) == 0:
        # return empty tensor/array with shape (0, 0)
        empty = torch.empty((0, 0), dtype=(torch.float16 if return_dtype == "float16" else torch.float32))
        if verbose:
            tqdm.write("[get_embeddings_bf16] no embeddings were produced; returning empty tensor")
        return empty.numpy() if return_numpy else empty

    result = torch.cat(all_embs, dim=0)  # (N, D) on CPU

    if verbose:
        tqdm.write(f"[get_embeddings_bf16] finished: total_embeddings={result.shape[0]}, dim={result.shape[1]}, dtype={result.dtype}")

    if return_numpy:
        return result.numpy()

    return result

###################################################################################

def masked_mean_pool(
    token_embeddings: Tensor,
    mask: Tensor,
    dim: int = 1,
    eps: float = 1e-9,
    verbose: bool = True,
    ) -> Tensor:
    
    """
    Compute a masked mean pooling over a specified dimension.

    This function computes the mean of `token_embeddings` along `dim`, ignoring
    positions where `mask` is False. The mask is cast to the same dtype as the
    embeddings to allow safe multiplication. A small epsilon is used to avoid
    division by zero for sequences that are entirely masked out.

    Args:
        token_embeddings: Tensor of shape (B, L, D) or similar where `dim` indexes
            the sequence length. Embeddings dtype can be float16/float32/bfloat16.
        mask: Boolean tensor of shape broadcastable to the sequence dimension
            (e.g., (B, L)). True indicates valid tokens; False indicates padding.
        dim: Dimension along which to pool (default: 1, the sequence length).
        eps: Small value to avoid division by zero when a row has zero valid tokens.
        verbose: If True, prints a short summary about the pooling operation.

    Returns:
        Tensor of pooled embeddings with the sequence dimension removed, typically
        shape (B, D). The returned dtype matches `token_embeddings.dtype`.
    """
    
    mask_f = mask.to(token_embeddings.dtype)  # (B, L)
    summed = (token_embeddings * mask_f.unsqueeze(-1)).sum(dim=dim)  # (B, D)
    counts = mask_f.sum(dim=dim).clamp_min(eps).unsqueeze(-1)  # (B, 1)
    pooled = summed / counts  # (B, D)

    if verbose:
        # Use tqdm.write so it doesn't interfere with progress bars
        valid_counts = counts.squeeze(-1)
        tqdm.write(
            f"[masked_mean_pool] pooled shape={pooled.shape}, "
            f"counts min={valid_counts.min().item():.3f}, max={valid_counts.max().item():.3f}"
        )

    return pooled

###################################################################################

def masked_weighted_mean_pool(
    token_embs: Tensor,
    valid_mask: Tensor,
    token_ids: Optional[Tensor] = None,
    token_type_weights: Optional[Tuple[float, float, float]] = None,
    dim: int = 1,
    verbose: bool = False,
    ) -> Tensor:
    
    """
    Weighted mean pooling across tokens. If token_ids is provided, token types are
    inferred using the same ranges as the reference code:
      - onset:   token_id in [0, 127]
      - duration:token_id in [128, 255]
      - pitch:   token_id in [256, 383]
    token_type_weights: (onset_w, duration_w, pitch_w). If None, defaults to (1.0,1.0,1.0)
    The function multiplies each token embedding by its scalar weight and divides
    by the sum of weights for valid tokens per sequence.
    """
    
    B, L, D = token_embs.shape
    device = token_embs.device
    dtype = token_embs.dtype

    if token_ids is None:
        # No token-level ids available: fallback to simple masked mean
        if verbose:
            tqdm.write("[masked_weighted_mean_pool] token_ids is None, falling back to masked_mean_pool")
        return masked_mean_pool(token_embs, valid_mask, dim=dim, verbose=verbose)

    # Default weights
    if token_type_weights is None:
        onset_w, duration_w, pitch_w = 1.0, 1.0, 1.0
    else:
        onset_w, duration_w, pitch_w = token_type_weights

    # Build per-type boolean masks based on token id values (same ranges as reference)
    onset_mask = (token_ids >= 0) & (token_ids < 128)
    duration_mask = (token_ids >= 128) & (token_ids < 256)
    pitch_mask = (token_ids >= 256) & (token_ids < 384)

    # Combine with valid_mask to ignore padding positions
    onset_mask = onset_mask & valid_mask
    duration_mask = duration_mask & valid_mask
    pitch_mask = pitch_mask & valid_mask

    # Build per-token scalar weight tensor (B, L)
    w = torch.ones((B, L), device=device, dtype=dtype)
    if onset_w != 1.0:
        w = torch.where(onset_mask, torch.tensor(onset_w, device=device, dtype=dtype), w)
    if duration_w != 1.0:
        w = torch.where(duration_mask, torch.tensor(duration_w, device=device, dtype=dtype), w)
    if pitch_w != 1.0:
        w = torch.where(pitch_mask, torch.tensor(pitch_w, device=device, dtype=dtype), w)

    # Zero out weights for padding positions
    valid_mask_f = valid_mask.to(dtype)  # (B, L)
    w = w * valid_mask_f  # (B, L)

    # Weighted sum and normalization
    denom = w.sum(dim=1, keepdim=True).clamp(min=1e-6)  # (B, 1)
    w_exp = w.unsqueeze(-1)  # (B, L, 1)
    summed = (token_embs * w_exp).sum(dim=dim)  # (B, D)
    pooled = summed / denom  # (B, D)

    return pooled

###################################################################################

def pad_and_mask(
    sequences: List[List[int]],
    pad_idx: int = 385,
    seq_len: Optional[int] = None,
    device: Optional[torch.device] = None,
    verbose: bool = False,
    ) -> Tuple[Tensor, Tensor]:
    
    """
    Pad and create a boolean mask for a batch of integer token sequences.

    This utility converts a list of variable-length integer sequences into a
    padded LongTensor and a corresponding boolean mask indicating valid token
    positions. Sequences longer than `seq_len` are truncated. If `seq_len` is
    None, the function uses the maximum sequence length in the batch.

    Args:
        sequences: List of token id sequences (each a list of ints).
        pad_idx: Integer token id used for padding positions (default: 385).
        seq_len: Optional target sequence length. If provided, sequences are
            truncated or padded to this length. If None, the maximum length in
            `sequences` is used.
        device: Optional torch.device where the returned tensors will be placed.
            If None, tensors are created on the default device.
        verbose: If True, shows a small progress bar while processing sequences
            and prints a summary.

    Returns:
        A tuple (x, mask):
            - x: LongTensor of shape (B, T) containing padded token ids.
            - mask: BoolTensor of shape (B, T) where True indicates a real token.
    """
    
    # Fast path for empty batch
    if not sequences:
        empty = torch.empty((0, 0), dtype=torch.long, device=device)
        empty_mask = torch.empty((0, 0), dtype=torch.bool, device=device)
        return empty, empty_mask

    # Compute lengths and the batch maximum length
    lengths = [len(s) for s in sequences]
    batch_max = max(lengths)

    # If seq_len is given, only use it to cap lengths; but if the batch max is smaller,
    # use the smaller value to avoid extra allocation/work.
    if seq_len is None:
        target_len = batch_max
    else:
        target_len = min(seq_len, batch_max)

    b = len(sequences)
    if target_len == 0:
        x = torch.full((b, 0), pad_idx, dtype=torch.long, device=device)
        mask = torch.zeros((b, 0), dtype=torch.bool, device=device)
        return x, mask

    x = torch.full((b, target_len), pad_idx, dtype=torch.long, device=device)
    mask = torch.zeros((b, target_len), dtype=torch.bool, device=device)

    # iterate with optional progress display
    iterator = enumerate(sequences)
    if verbose:
        iterator = enumerate(tqdm(sequences, disable=not verbose, desc="Pad & mask"))

    for i, seq in iterator:
        if not seq:
            continue
        # Only truncate if seq is longer than the chosen target_len
        L = len(seq)
        if L > target_len:
            L = target_len
            # slice once to avoid creating a larger tensor then slicing
            seq_slice = seq[:L]
            seq_tensor = torch.tensor(seq_slice, dtype=torch.long, device=device)
        else:
            seq_tensor = torch.tensor(seq, dtype=torch.long, device=device)

        x[i, :L] = seq_tensor[:L]
        mask[i, :L] = True

    if verbose:
        tqdm.write(
            f"[pad_and_mask] batch_size={b}, target_len={target_len}, "
            f"min_len={min(lengths)}, max_len={max(lengths)}"
        )

    return x, mask

#=================================================================================================================================
# Embeddings similarity comparison functions
#=================================================================================================================================

from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
from tqdm import tqdm


def topk_cosine_neighbors(embeddings: torch.Tensor,
                          k: int = 10,
                          key_embeddings: Optional[torch.Tensor] = None,
                          row_batch: Optional[int] = None,
                          col_batch: Optional[int] = None,
                          device: Optional[Union[str, torch.device]] = None,
                          normalize: bool = True,
                          dtype: Optional[torch.dtype] = None,
                          show_progress: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    
    """
    For each query embedding, find the indices and similarities of its top-k neighbors
    from a set of key embeddings, sorted by descending similarity.
    
    Supports both self-similarity (single array, excludes self) and pairwise 
    retrieval (two arrays, no exclusion).
    
    Optimized for maximum speed and memory efficiency across CPU, CUDA, and MPS.
    Uses a streaming batched approach to handle datasets larger than GPU memory.

    Args:
        embeddings (torch.Tensor): Query embeddings, shape (N_q, D).
        k (int): How many neighbors to return.
        key_embeddings (torch.Tensor, optional): Database/Key embeddings, shape (N_k, D).
                                                 If None, defaults to 'embeddings' (self-search).
        row_batch (int, optional): Number of query rows to process at once. Auto-tuned if None.
        col_batch (int, optional): Number of key columns to process at once. Auto-tuned if None.
        device (str or torch.device, optional): Target device. If None, uses embeddings.device.
        normalize (bool): If True, L2-normalize embeddings. Skip if already normalized.
        dtype (torch.dtype, optional): Compute dtype (e.g., torch.float16, torch.bfloat16).
                                       If None, uses embeddings.dtype.
        show_progress (bool): Show tqdm progress bar.

    Returns:
        top_idx (torch.Tensor): shape (N_q, k), int32 indices of nearest neighbors (indices into key_embeddings).
        top_sim (torch.Tensor): shape (N_q, k), float32 cosine similarities.
    """
    
    # 1. Determine Search Mode (Self vs. Pairwise)
    is_self_search = (key_embeddings is None)
    if is_self_search:
        key_embeddings = embeddings
    
    # 2. Device & Dtype Setup
    if device is None:
        device = embeddings.device
    else:
        device = torch.device(device)
    
    # Determine compute dtype
    if dtype is None:
        dtype = embeddings.dtype
    else:
        assert dtype.is_floating_point, "dtype must be a floating point type"
    
    # Move and cast embeddings
    # Ensure contiguous for efficient matmul
    query_embeddings = embeddings.to(device=device, dtype=dtype).contiguous()
    key_embeddings = key_embeddings.to(device=device, dtype=dtype).contiguous()
    
    N_q, D = query_embeddings.shape
    N_k, D_k = key_embeddings.shape
    
    if D != D_k:
        raise ValueError(f"Query and Key embeddings must have same dimension. Got {D} and {D_k}")
    
    # Validation
    if k < 1:
        raise ValueError(f"k must be >= 1; got {k}")
    
    if is_self_search:
        if k >= N_q:
            raise ValueError(f"For self-search, k must be < N (to exclude self). Got N={N_q}, k={k}")
    else:
        if k > N_k:
            raise ValueError(f"For pairwise search, k must be <= N_k. Got N_k={N_k}, k={k}")

    # 3. Auto-tune batch sizes based on device and memory
    # Heuristics adjusted for potentially different N_q and N_k
    if row_batch is None:
        if device.type == 'cuda':
            row_batch = 16384
        elif device.type == 'mps':
            row_batch = 8192
        else:
            row_batch = 4096  # CPU
    
    if col_batch is None:
        if device.type == 'cuda':
            col_batch = 16384
        elif device.type == 'mps':
            col_batch = 8192
        else:
            col_batch = 4096  # CPU

    # Clamp batch sizes to actual dimensions
    row_batch = min(row_batch, N_q)
    col_batch = min(col_batch, N_k)

    # 4. Optional Normalization
    if normalize:
        # Normalize in-place if possible, or reassign
        query_embeddings = F.normalize(query_embeddings, p=2, dim=1)
        key_embeddings = F.normalize(key_embeddings, p=2, dim=1)

    # 5. Initialize Result Tensors (always float32 for precision in output)
    top_sim = torch.empty((N_q, k), dtype=torch.float32, device=device)
    top_idx = torch.empty((N_q, k), dtype=torch.int, device=device)
    
    # Pre-allocate reusable buffers for inner loop (memory efficiency)
    # Buffers for top-k merge (size 2k)
    merge_sim_buffer = torch.empty((row_batch, 2 * k), dtype=dtype, device=device)
    merge_idx_buffer = torch.empty((row_batch, 2 * k), dtype=torch.int, device=device)
    
    # Buffer for column batch similarities
    sim_buffer = torch.empty((row_batch, col_batch), dtype=dtype, device=device)
    
    # Value for masking (minimum possible float for the dtype)
    min_val = -torch.finfo(dtype).max

    # 6. Inference Context
    with torch.no_grad():
        iterator = range(0, N_q, row_batch)
        if show_progress:
            desc = "Query Batches" if not is_self_search else "Row Batches"
            iterator = tqdm(iterator, desc=desc, leave=True)
        
        for i in iterator:
            i_end = min(i + row_batch, N_q)
            rb = i_end - i
            
            rows = query_embeddings[i:i_end]  # (rb, D)
            
            # Initialize current batch top-k
            # Use a tensor that persists across column batches for the current row batch
            curr_sim = torch.full((rb, k), min_val, dtype=dtype, device=device)
            curr_idx = torch.full((rb, k), -1, dtype=torch.int, device=device)
            
            for j in range(0, N_k, col_batch):
                j_end = min(j + col_batch, N_k)
                cb = j_end - j
                
                cols = key_embeddings[j:j_end]  # (cb, D)
                
                # Compute similarities in-place into buffer
                # sim_block shape: (rb, cb)
                sim_block = sim_buffer[:rb, :cb]
                torch.matmul(rows, cols.T, out=sim_block)
                
                # Mask self-similarity ONLY if self-search
                if is_self_search:
                    offset = i - j
                    r_start = max(0, -offset)
                    r_end = min(rb, cb - offset)
                    
                    if r_start < r_end:
                        # Vectorized masking of the diagonal
                        r_range = torch.arange(r_start, r_end, dtype=torch.long, device=device)
                        c_range = r_range + offset
                        sim_block[r_range, c_range] = min_val
                
                # Top-k in block
                if cb >= k:
                    blk_s, blk_p = torch.topk(sim_block, k, dim=1, largest=True, sorted=True)
                    blk_i = blk_p + j
                else:
                    # Pad block to k if remaining keys are fewer than k
                    pad_size = k - cb
                    pad_vals = torch.full((rb, pad_size), min_val, dtype=dtype, device=device)
                    sims_padded = torch.cat([sim_block, pad_vals], dim=1)
                    blk_s, blk_p = torch.topk(sims_padded, k, dim=1, largest=True, sorted=True)
                    blk_i = blk_p + j
                    # Invalidate padded indices
                    blk_i[blk_s == min_val] = -1
                
                # Merge with current best
                # Layout: [curr_sim (k), blk_s (k)] -> topk(2k) -> keep k
                merge_sim_buffer[:rb, :k] = curr_sim
                merge_sim_buffer[:rb, k:2*k] = blk_s
                merge_idx_buffer[:rb, :k] = curr_idx
                merge_idx_buffer[:rb, k:2*k] = blk_i
                
                curr_sim, top_p = torch.topk(merge_sim_buffer[:rb, :2*k], k, dim=1, largest=True, sorted=True)
                curr_idx = torch.gather(merge_idx_buffer[:rb, :2*k], dim=1, index=top_p)
            
            # Write results (convert to float32 for consistency)
            top_sim[i:i_end] = curr_sim.to(torch.float32)
            top_idx[i:i_end] = curr_idx

    # 7. Post-processing return format
    if k == 1:
        return top_idx.view(-1), top_sim.view(-1)
    
    return top_idx, top_sim

#=================================================================================================================================
# Embeddings visualization functions
#=================================================================================================================================

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import pairwise_distances


def plot_emb_cosine_similarity(embeddings, 
                               clip=2.0,
                               gamma=0.55,
                               cmap="inferno",
                               figsize=(20, 20),
                               dpi=300,
                               output_fname='embeddings_similarity_plot.png',
                               return_sims=False
                              ):
    
    """
    Produces a crisp, high-contrast cosine similarity heatmap.
    - clip: percentile clipping (1–5 recommended)
    - gamma: nonlinear contrast (0.4–0.8 recommended)

    -----------
    Use Example
    -----------

    tok_emb = model.net.token_emb.emb.weight.detach().cpu()

    plot_cosine_similarity(tok_emb)
    """

    # 1. Compute cosine similarity (not distance)
    cos_dist = pairwise_distances(embeddings, metric="cosine")
    cos_sim = 1 - cos_dist

    # 2. Gamma correction for contrast
    sim = np.sign(cos_sim) * (np.abs(cos_sim) ** gamma)

    # 3. Percentile clipping to remove flat tails
    vmin, vmax = np.percentile(sim, [clip, 100 - clip])

    # 4. Plot
    plt.figure(figsize=figsize, dpi=dpi)
    plt.imshow(sim, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title("Embeddings Pairwise Cosine Similarity")
    plt.xlabel("Embedding Index")
    plt.ylabel("Embeddings Index")
    plt.tight_layout()
    plt.savefig(output_fname)
    plt.show()

    if return_sims:
        return sim
    
#=================================================================================================================================
# Fine-tuning functions
#=================================================================================================================================

def unfreeze_last_n_blocks_and_norms(model,
                                     n_last=2,
                                     verbose=True
                                     ):

    """
    2-3 unfrozen layers usually produce good results. Default is 2

    Returns: configured model and optimizer
    """
    
    # freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    # unfreeze head
    for p in model.net.to_logits.parameters():
        p.requires_grad = True

    # unfreeze last n blocks' params and any LayerNorms inside them that have params
    layers = model.net.attn_layers.layers  # ModuleList of blocks
    last_blocks = list(layers)[-n_last:]
    for block in last_blocks:
        for name, p in block.named_parameters():
            p.requires_grad = True

    # unfreeze final norm if it has parameters
    final_norm = getattr(model.net.attn_layers, "final_norm", None)
    if final_norm is not None:
        for p in final_norm.parameters():
            p.requires_grad = True

    # verify counts
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    
    if verbose:
        print(f"Trainable params {trainable:,} / {total:,}")
    
    # collect ids for head params
    head_params = list(model.net.to_logits.parameters())
    head_param_ids = {id(p) for p in head_params}
    
    # group trainable params into two buckets without tensor comparisons
    pretrained_params = []
    head_only = []
    
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in head_param_ids:
            head_only.append(p)
        else:
            pretrained_params.append(p)
    
    # sanity checks
    trainable = sum(p.numel() for p in pretrained_params) + sum(p.numel() for p in head_only)
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    assert trainable == total_trainable, "Mismatch in grouped trainable params"

    if verbose:
        print(f"Pretrained params: {sum(p.numel() for p in pretrained_params):,}")
        print(f"Head params: {sum(p.numel() for p in head_only):,}")
        print(f"Total trainable: {total_trainable:,}")

    optim = torch.optim.Adam([
        {"params": pretrained_params, "lr": 1e-5},
        {"params": head_params, "lr": 5e-5}
    ])

    return model, optim

def unfreeze_last_n_blocks_and_norms_full(model,
                                          n_last_encoder=1,
                                          n_last_decoder=2,
                                          verbose=True
                                         ):
    
    """
    Freeze entire XTransformer, then unfreeze:
      - Last `n_last_encoder` encoder blocks (including all parameters in those blocks, e.g., LayerNorms)
      - Last `n_last_decoder` decoder blocks (including all parameters in those blocks)
      - Final encoder/decoder LayerNorms (if present and has params)
      - Decoder's output head (`to_logits`)
      
    """
    
    from x_transformer_2_3_1 import (
        AdaptiveLayerNorm,
        AdaptiveRMSNorm,
        LayerNorm,
        RMSNorm,
        ScaleNorm,
    )

    # 1. Freeze everything
    for p in model.parameters():
        p.requires_grad = False

    # 2. Unfreeze decoder head
    for p in model.decoder.net.to_logits.parameters():
        p.requires_grad = True

    # 3. Helper to detect if a module is a parameterized LayerNorm-like module
    def is_parametrized_norm(module):
        # Custom norms from x-transformers
        norm_types = (LayerNorm, RMSNorm, ScaleNorm, AdaptiveLayerNorm, AdaptiveRMSNorm)
        if isinstance(module, norm_types):
            return True
        # Also include PyTorch built-in LayerNorm if used
        if isinstance(module, torch.nn.LayerNorm):
            return True
        return False

    # 4. Helper to unfreeze last N blocks + norms inside them + final norm
    def unfreeze_last_blocks(transformer_wrapper, n_last):
        if n_last <= 0:
            return

        # The actual AttentionLayers module
        attn_layers = transformer_wrapper.attn_layers
        layers = attn_layers.layers  # ModuleList of blocks
        last_blocks = list(layers)[-n_last:]

        for block in last_blocks:
            # Unfreeze all parameters in the block (includes attention, FFN, and any embedded LayerNorms)
            for p in block.parameters():
                p.requires_grad = True

            # Additionally, explicitly unfreeze any LayerNorm-like submodules with params (defensive)
            for submodule in block.modules():
                if is_parametrized_norm(submodule):
                    for p in submodule.parameters():
                        p.requires_grad = True

        # Unfreeze final norm (if exists and has params)
        final_norm = getattr(attn_layers, 'final_norm', None)
        if final_norm is not None and list(final_norm.parameters()):
            for p in final_norm.parameters():
                p.requires_grad = True

    # 5. Apply to encoder and decoder
    unfreeze_last_blocks(model.encoder, n_last_encoder)
    unfreeze_last_blocks(model.decoder.net, n_last_decoder)  # note: .net because of AutoregressiveWrapper

    # ======================
    # Parameter grouping (same as before)
    # ======================
    head_params = list(model.decoder.net.to_logits.parameters())
    head_param_ids = {id(p) for p in head_params}
    
    pretrained_params = []
    head_only = []
    
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in head_param_ids:
            head_only.append(p)
        else:
            pretrained_params.append(p)
    
    # Sanity check
    trainable = sum(p.numel() for p in pretrained_params) + sum(p.numel() for p in head_only)
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == total_trainable, "Mismatch in grouped trainable params"
    
    if verbose:
        print(f"Trainable params {trainable:,} / {total_trainable:,}")
        print(f"Pretrained (enc/dec): {sum(p.numel() for p in pretrained_params):,}")
        print(f"Head: {sum(p.numel() for p in head_only):,}")
        print(f"Total trainable: {total_trainable:,}")
    
    # Optimizer
    optim = torch.optim.Adam([
        {"params": pretrained_params, "lr": 1e-5},
        {"params": head_only, "lr": 5e-5}
    ])

    return model, optim

#=================================================================================================================================
# Merging functions
#=================================================================================================================================

def merge_encoder_and_decoder(model,
                              encoder_ckpt,
                              decoder_ckpt,
                              print_keys=False,
                              verbose=True
                             ):

    if verbose:
        print('=' * 70)
        print('Merging...')
        print('=' * 70)

    if print_keys:
        print('=' * 70)
        print('Merged model keys:', model.state_dict().keys())
        print('=' * 70)

    if verbose:
        print('=' * 70)
        print('Loading encoder model...')
        print('=' * 70)

    enc_ckpt   = torch.load(decoder_ckpt, map_location='cpu')
    enc_pre_sd = enc_ckpt.get('state_dict', enc_ckpt)

    if print_keys:
        print('=' * 70)
        print('Encoder model keys:', enc_pre_sd.keys())
        print('=' * 70)

    if verbose:
        print('=' * 70)
        print('Loading decoder model...')
        print('=' * 70)
    
    dec_ckpt   = torch.load(encoder_ckpt, map_location='cpu')
    dec_pre_sd = dec_ckpt.get('state_dict', dec_ckpt)

    if print_keys:
        print('=' * 70)
        print('Decoder model keys', dec_pre_sd.keys())
        print('=' * 70)

    if verbose:
        print('=' * 70)
        print('Prepping merged model...')
        print('=' * 70)
    
    model_new_sd = model.state_dict()

    for old_key, tensor in enc_pre_sd.items():
    
        new_key = 'encoder.' + old_key
        if new_key in model_new_sd:
            model_new_sd[new_key] = tensor
    
    for old_key, tensor in dec_pre_sd.items():
    
        new_key = old_key.replace('net.', 'decoder.net.')
        if new_key in model_new_sd:
            model_new_sd[new_key] = tensor

    if verbose:
        print('=' * 70)
        print('Final integrity check...')
        print('=' * 70)

    # new_sd is your merged/updated state_dict
    incompat = model.load_state_dict(model_new_sd, strict=False)

    if verbose:
        # incompat is an IncompatibleKeys(namedtuple)
        print("Missing keys:    ", incompat.missing_keys)
        print("Unexpected keys: ", incompat.unexpected_keys)

    try:
        if verbose:
            print('=' * 70)
            print('Loading merged model...')
            
        model.load_state_dict(model_new_sd, strict=True)

        if verbose:
            print('Done!')
            print('=' * 70)
            
        return model

    except:
        if verbose:
            print('Failed to create merged model!')
            print('=' * 70)
            
        return incompat

#=================================================================================================================================
# Boundary Classifier functions
#=================================================================================================================================

import os
import time
from collections import deque
from math import ceil
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


class BoundaryDataset(Dataset):
    def __init__(self, inputs_list, labels_list):
        self.inputs = inputs_list
        self.labels = labels_list

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.labels[idx], None

class BoundaryClassifier(nn.Module):
    def __init__(self, num_tokens: int, max_seq_len: int, dim: int = 512,
                 depth: int = 12, heads: int = 16, num_labels: int = 2,
                 pad_token_id: int = 384, dropout: float = 0.1):
        super().__init__()
        self.pad_token_id = pad_token_id

        self.backbone = TransformerWrapper(
            num_tokens=num_tokens,
            max_seq_len=max_seq_len,
            attn_layers=Encoder(dim=dim, depth=depth, heads=heads,
                                rotary_pos_emb=True, attn_flash=True)
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, num_labels)
        )

    def forward(self, input_ids, attn_mask=None):
        hidden = self.backbone(input_ids, mask=attn_mask, return_embeddings=True)
        logits = self.classifier(hidden)
        return logits

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, ignore_index=384):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # Tensor of shape [num_classes]
        self.ignore_index = ignore_index

    def forward(self, logits, targets, mask=None):
        B, N, C = logits.shape
        logits_flat = logits.view(B * N, C)
        targets_flat = targets.view(B * N)

        # 1. Create valid mask (ignore PAD and any explicit mask)
        if mask is not None:
            valid_mask = (targets_flat != self.ignore_index) & mask.view(-1)
        else:
            valid_mask = (targets_flat != self.ignore_index)

        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device)

        # 2. Numerically stable log_softmax
        log_probs = torch.log_softmax(logits_flat, dim=-1)

        # 3. CRITICAL FIX: Clamp targets to valid range [0, C-1] before indexing
        # This prevents CUDA assert when targets contain PAD_IDX (e.g., 384)
        targets_clamped = targets_flat.clamp(0, C - 1)

        # 4. Gather probabilities safely
        p_t = log_probs[torch.arange(len(logits_flat), device=logits.device), targets_clamped]
        p_t = torch.exp(p_t)  # Convert back to probability for focal factor

        # 5. Calculate NLL Loss
        nll_loss = -log_probs[torch.arange(len(logits_flat), device=logits.device), targets_clamped]

        # 6. Focal Factor
        focal_factor = (1.0 - p_t) ** self.gamma
        loss = focal_factor * nll_loss

        # 7. Apply Class Weights (Alpha)
        if self.alpha is not None:
            # Alpha must also be gathered using clamped indices
            alpha_t = self.alpha[targets_clamped]
            loss = alpha_t * loss

        # 8. Apply Mask (Zero out loss for PAD tokens)
        loss = loss * valid_mask.float()

        return loss.sum() / valid_mask.sum().clamp(min=1.0)

Logger = Optional[Callable[[str], None]]

def filter_balanced_sequences(
    sequences: List[List[int]],
    token_types: List[List[int]],
    tol: float = 0.1,
    min_len: int = 1,
    max_len: Optional[int] = None,
    balance_target: float = 0.5,
    return_indices: bool = False,
    verbose: int = 2,
    logger: Logger = None,
    progress_chunk: int = 50000
    ) -> Tuple[List[List[int]], List[List[int]], Optional[List[int]]]:
    
    """
    Filter sequence/token-type pairs to those whose token-type distribution is near-balanced,
    with verbosity and lightweight progress reporting.

    Parameters
    ----------
    sequences : List[List[int]]
        Token sequences (not used for balance computation).
    token_types : List[List[int]]
        Binary token-type lists (0/1) corresponding to sequences.
    tol : float
        Allowed absolute deviation from balance_target.
    min_len : int
        Minimum token_types length to consider.
    max_len : Optional[int]
        Maximum token_types length to consider.
    balance_target : float
        Target proportion of 1s (0..1).
    return_indices : bool
        If True, also return kept indices.
    verbose : int
        0 = silent, 1 = concise, 2 = detailed chunk diagnostics.
    logger : callable or None
        If provided, called with status strings instead of/in addition to printing.
    progress_chunk : int
        Emit chunk updates every `progress_chunk` items when verbose >= 1.

    Returns
    -------
    filtered_sequences, filtered_token_types, indices_or_none
    """
    
    def _log(msg: str):
        if logger:
            try:
                logger(msg)
            except Exception:
                pass
        if verbose >= 1:
            print(msg)

    if len(sequences) != len(token_types):
        raise ValueError("`sequences` and `token_types` must have the same length.")

    n = len(token_types)
    if n == 0:
        _log("Input empty: nothing to do.")
        return [], [], ([] if return_indices else None)

    start_all = time.perf_counter()
    _log(f"Starting filter: {n} pairs; tol={tol}; target={balance_target}; min_len={min_len}; max_len={max_len}")

    # Compute lengths and counts using Python builtins (fast for lists of ints)
    # We iterate once and optionally emit chunk diagnostics to avoid storing huge intermediate lists.
    lengths = np.empty(n, dtype=np.int32)
    counts = np.empty(n, dtype=np.int32)

    t0 = time.perf_counter()
    for i, tlist in enumerate(token_types):
        lengths[i] = len(tlist)
        # sum on list of ints is C-optimized and fast
        counts[i] = sum(tlist)
        # chunked progress logging to avoid I/O overhead
        if verbose >= 2 and (i + 1) % progress_chunk == 0:
            elapsed = time.perf_counter() - t0
            _log(f"  scanned {i+1}/{n} token_types (elapsed {elapsed:.2f}s)")

    scan_time = time.perf_counter() - t0
    _log(f"Scanned counts and lengths in {scan_time:.2f}s")

    # Mask length constraints and nonzero lengths
    nonzero_mask = lengths > 0
    mask = nonzero_mask.copy()
    if min_len > 1:
        mask &= (lengths >= min_len)
    if max_len is not None:
        mask &= (lengths <= max_len)

    candidates = int(mask.sum())
    _log(f"Candidates after length filtering: {candidates}/{n}")

    if candidates == 0:
        _log("No candidates after length filtering. Exiting.")
        return [], [], ([] if return_indices else None)

    # Compute proportions for candidates only
    lengths_f = lengths.astype(np.float32)
    proportions = np.empty_like(lengths_f)
    # safe division only for masked entries
    proportions[mask] = counts[mask].astype(np.float32) / lengths_f[mask]
    proportions[~mask] = -1.0  # sentinel

    # Balanced criterion
    balance_mask = np.abs(proportions - float(balance_target)) <= float(tol)
    final_mask = mask & balance_mask
    kept = int(final_mask.sum())
    elapsed_total = time.perf_counter() - start_all
    _log(f"Kept {kept}/{n} sequences (elapsed total {elapsed_total:.2f}s)")

    if kept == 0:
        _log("No sequences met the balance criterion. Exiting.")
        return [], [], ([] if return_indices else None)

    # Get indices to keep
    keep_idx = np.nonzero(final_mask)[0].tolist()

    # Build filtered lists (list comprehension over kept indices)
    # This is the only place we materialize the filtered lists.
    t_build = time.perf_counter()
    filtered_sequences = [sequences[i] for i in keep_idx]
    filtered_token_types = [token_types[i] for i in keep_idx]
    build_time = time.perf_counter() - t_build

    _log(f"Built filtered lists: {kept} items (build time {build_time:.2f}s)")

    # Optional detailed stats
    if verbose >= 1:
        # compute some quick stats on proportions of kept items
        kept_props = proportions[final_mask]
        mean_prop = float(np.mean(kept_props))
        std_prop = float(np.std(kept_props))
        min_prop = float(np.min(kept_props))
        max_prop = float(np.max(kept_props))
        _log(f"Kept proportions stats: mean={mean_prop:.4f}, std={std_prop:.4f}, min={min_prop:.4f}, max={max_prop:.4f}")

    if return_indices:
        return filtered_sequences, filtered_token_types, keep_idx
    else:
        return filtered_sequences, filtered_token_types, None

def compute_class_counts_from_list(labels_list: Sequence[Sequence[int]],
                                   num_labels: int = 2,
                                   pad_idx: int = 384) -> torch.LongTensor:
    if len(labels_list) == 0:
        return torch.zeros(num_labels, dtype=torch.long)

    counts = [0] * num_labels
    for lbl in range(num_labels):
        counts[lbl] = sum(seq.count(lbl) for seq in labels_list)

    if 0 <= pad_idx < num_labels:
        pad_total = sum(seq.count(pad_idx) for seq in labels_list)
        counts[pad_idx] = max(0, counts[pad_idx] - pad_total)

    return torch.tensor(counts, dtype=torch.long)

def compute_class_weights(
    labels_list,
    num_labels=2,
    pad_idx=384,
    smoothing=0.0,
    power=1.0,
    max_ratio=50.0
    ):
    
    """
    Stable, imbalance-preserving class weights.
    - No renormalization that destroys imbalance
    - Optional smoothing (default 0)
    - Optional exponent scaling (power)
    - Optional cap on extreme ratios
    """
    
    # Count tokens
    counts = compute_class_counts_from_list(labels_list, num_labels, pad_idx).float()
    counts = torch.clamp(counts, min=1.0)

    # Inverse frequency
    inv = 1.0 / counts

    # Optional smoothing
    if smoothing > 0:
        inv = inv + smoothing

    # Optional exponent scaling
    if power != 1.0:
        inv = inv ** power

    # Normalize so smallest class = 1.0
    inv = inv / inv.min()

    # Cap extreme ratios
    inv = torch.clamp(inv, max=max_ratio)

    return inv

def collate_fn_from_lists(batch, pad_token_id=384):
    input_seqs = [list(x[0]) for x in batch]
    label_seqs = [list(x[1]) for x in batch]
    
    # Get actual lengths
    lengths = [len(s) for s in input_seqs]
    max_len = max(lengths) if lengths else 0
    B = len(input_seqs)

    input_ids = torch.full((B, max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((B, max_len), pad_token_id, dtype=torch.long)
    attn_mask = torch.zeros((B, max_len), dtype=torch.bool)

    for i, (xseq, yseq, length) in enumerate(zip(input_seqs, label_seqs, lengths)):
        if length > 0:
            input_ids[i, :length] = torch.LongTensor(xseq)
            labels[i, :length] = torch.LongTensor(yseq[:length])
            # IMPROVEMENT: Mask based on length, not token ID content
            attn_mask[i, :length] = True 

    return input_ids, labels, attn_mask

#=================================================================================================================================
# Masked Encoder functions
#=================================================================================================================================

import torch
import torch.nn.functional as F


def predict_masked_tokens(
    model,
    input_ids,
    mask_prob=None,
    mask_positions=None,
    topk=5,
    seq_len=2048,
    mask_idx=18819,
    pad_idx=18820,
    vocab_size=18821,
    device='cuda',
    dtype=torch.bfloat16
):
    """
    Predict masked token indices in an input sequence.

    Args:
        model: Trained transformer model accepting token IDs.
        input_ids: List or 1D tensor of token indices (length ≤ SEQ_LEN).
        mask_prob: Float in [0,1] for random masking probability.
                   Ignored if mask_positions is provided.
        mask_positions: List of integer positions to mask explicitly.
                        If provided, random masking is skipped.
        topk: Number of top predictions to return per masked position.
        device: torch device for computation.

    Returns:
        {
            'original_ids': List of original token IDs (truncated to SEQ_LEN),
            'masked_ids':   List of token IDs after masking,
            'predictions': [
                {
                    'position': int,            # index in the sequence
                    'original_id': int,         # true token ID at that position
                    'predicted_id': int,        # top‐1 predicted ID
                    'topk': [(id, prob), …]     # topk predictions with their probabilities
                }, …
            ]
        }
    """
    # Ensure input_ids is a Python list
    if isinstance(input_ids, torch.Tensor):
        input_ids = input_ids.tolist()

    # Truncate or pad to SEQ_LEN
    seq = input_ids[:seq_len]
    n = len(seq)
    if n < seq_len:
        seq += [pad_idx] * (seq_len - n)

    # Build batch tensor and move to device
    batch = torch.tensor([seq], dtype=torch.long, device=device)
    
    if mask_positions is not None:
        # Explicit masking at given positions (apply to all batch rows unless positions are per-example)
        labels = batch.clone()
        mask = torch.zeros_like(batch, dtype=torch.bool, device=device)
    
        # If mask_positions is a list of positions (ints) apply to every example in the batch.
        # If you intended per-example positions, pass mask_positions as a tensor of shape (batch_size, seq_len).
        for pos in mask_positions:
            if 0 <= pos < seq_len:
                mask[:, pos] = True
    
        labels[~mask] = -100  # ignore non-masked tokens
    
        masked_input = batch.clone()
    
        # Create one random matrix and split ranges to get exact 80/10/10 behavior
        probs = torch.rand(batch.shape, device=device)
    
        replace_mask = mask & (probs < 0.8)            # 80% -> replace with MASK_IDX
        random_mask  = mask & (probs >= 0.8) & (probs < 0.9)  # 10% -> random token
        # keep_mask = mask & (probs >= 0.9)            # 10% -> keep original (no change)
    
        masked_input[replace_mask] = mask_idx
        rand_tokens = torch.randint(0, vocab_size, batch.shape, device=device)
        masked_input[random_mask] = rand_tokens[random_mask]
    
    else:
        # Random masking across the sequence
        prob = mask_prob if mask_prob is not None else 0.15
        labels = batch.clone()
    
        prob_matrix = torch.full(labels.shape, prob, device=device)
        prob_matrix[batch == pad_idx] = 0.0  # never mask PAD tokens
        mask = torch.bernoulli(prob_matrix).bool()
        labels[~mask] = -100
    
        masked_input = batch.clone()
    
        # Use one random matrix to get exact 80/10/10 split among masked positions
        probs = torch.rand(batch.shape, device=device)
    
        replace_mask = mask & (probs < 0.8)
        random_mask  = mask & (probs >= 0.8) & (probs < 0.9)
        # keep_mask = mask & (probs >= 0.9)
    
        masked_input[replace_mask] = mask_idx
        rand_tokens = torch.randint(0, vocab_size, batch.shape, device=device)
        masked_input[random_mask] = rand_tokens[random_mask]

    # Attention mask: ignore padding
    attn_mask = (masked_input != pad_idx).to(device)

    # Inference
    model.eval()
    with torch.no_grad():
        with autocast(device_type=device, dtype=dtype):
            logits = model(masked_input, mask=attn_mask)    # [1, SEQ_LEN, VOCAB_SIZE]
    probs = F.softmax(logits, dim=-1)                  # [1, SEQ_LEN, VOCAB_SIZE]

    masked_ids = masked_input[0].cpu().tolist()
    labels_ids = labels[0].cpu().tolist()

    predictions = []
    for pos, label_id in enumerate(labels_ids[:n]):
        if label_id == -100:
            continue

        token_probs = probs[0, pos]                   # [VOCAB_SIZE]
        topk_probs, topk_ids = torch.topk(token_probs, k=topk)

        topk_list = list(zip(topk_ids.cpu().tolist(),
                             topk_probs.cpu().tolist()))

        predictions.append({
            'position': pos,
            'original_id': label_id,
            'predicted_id': topk_list[0][0],
            'topk': topk_list
        })

    # Build a “filled‐in” version of your input
    predicted_ids = seq.copy()   # start from the (truncated) original
    for pred in predictions:
        predicted_ids[pred['position']] = pred['predicted_id']

    return {
        'original_ids':    seq[:n],         # your un-masked inputs
        'masked_ids':      masked_ids[:n],  # what the model actually saw
        'predicted_ids':   predicted_ids[:n],
        'predictions':     predictions
    }

def predict_masked_tokens_iter(
    model,
    input_ids,
    mask_prob=None,
    mask_positions=None,
    topk=5,
    seq_len=2048,
    mask_idx=18819,
    pad_idx=18820,
    vocab_size=18821,
    device='cuda',
    dtype=torch.bfloat16,
    temperature=1.0,
    iterations=5,
):
    """
    Predict masked token indices using iterative "easy-first" non-autoregressive decoding.

    Instead of predicting all tokens at once, this performs multiple forward passes.
    In each pass, it identifies the most confident predictions, writes them into the
    sequence, and uses them as context to improve the remaining predictions.

    Args:
        model: Trained transformer model accepting token IDs.
        input_ids: List or 1D tensor of token indices (length ≤ seq_len).
        mask_prob: Float in [0,1] for random masking probability.
        mask_positions: List of integer positions to mask explicitly.
        topk: Number of top predictions to return per masked position.
        seq_len: Maximum sequence length.
        mask_idx: Token ID used for [MASK].
        pad_idx: Token ID used for padding.
        vocab_size: Size of the vocabulary.
        device: Torch device for computation.
        dtype: Autocast dtype for inference.
        temperature: Temperature for logit calibration (1.0 = unchanged).
        iterations: Max number of forward passes for iterative decoding.
                    If 1, behaves like standard single-pass MLM prediction.

    Returns:
        {
            'original_ids':  List[int],
            'masked_ids':    List[int],
            'predicted_ids': List[int],
            'predictions': [ { ... }, ... ]
        }
    """
    model.eval()

    # Normalise device type for autocast
    dev_type = device.split(':')[0] if isinstance(device, str) else device.type

    # ---- Prepare input sequence -------------------------------------------
    if isinstance(input_ids, torch.Tensor):
        input_ids = input_ids.tolist()

    original_seq = input_ids[:seq_len]
    n = len(original_seq)
    padded_seq = (
        original_seq + [pad_idx] * (seq_len - n)
        if n < seq_len
        else original_seq[:]
    )
    batch = torch.tensor([padded_seq], dtype=torch.long, device=device)

    # ---- Determine mask ---------------------------------------------------
    if mask_positions is not None:
        mask = torch.zeros_like(batch, dtype=torch.bool)
        for pos in mask_positions:
            if 0 <= pos < seq_len:
                mask[:, pos] = True
    else:
        p = mask_prob if mask_prob is not None else 0.15
        prob_matrix = torch.full(batch.shape, p, device=device)
        prob_matrix[batch == pad_idx] = 0.0          # never mask padding
        mask = torch.bernoulli(prob_matrix).bool()

    # Labels: original IDs at masked positions, −100 elsewhere
    labels = batch.clone()
    labels[~mask] = -100

    # ---- Apply 80/10/10 corruption ----------------------------------------
    masked_input = batch.clone()
    r = torch.rand(batch.shape, device=device)

    replace_mask = mask & (r < 0.8)                        # 80 % → [MASK]
    random_mask  = mask & (r >= 0.8) & (r < 0.9)           # 10 % → random
    # remaining 10 %: keep original (no-op)

    masked_input[replace_mask] = mask_idx
    rand_tokens = torch.randint(0, vocab_size, batch.shape, device=device)
    masked_input[random_mask] = rand_tokens[random_mask]

    # Store the initial state of the masked input before iterative filling
    initial_masked_ids = masked_input[0, :n].cpu().tolist()

    # ---- Attention mask ---------------------------------------------------
    # Built from original batch (bool) to satisfy scaled_dot_product_attention
    attn_mask = (batch != pad_idx)

    # ---- Iterative "Easy-First" Decoding ---------------------------------
    remaining_masked_pos = mask[0].nonzero(as_tuple=True)[0]
    remaining_masked_pos = remaining_masked_pos[remaining_masked_pos < n].tolist()

    predictions_dict = {}

    max_iters = max(1, int(iterations))
    actual_vocab = vocab_size

    for iter_step in range(max_iters):
        if not remaining_masked_pos:
            break

        with torch.no_grad():
            with autocast(device_type=dev_type, dtype=dtype):
                logits = model(masked_input, mask=attn_mask)

        # Upcast to float32 → log_softmax → exp for probabilities
        logits = logits.float()
        if temperature != 1.0:
            logits = logits / temperature

        log_probs = F.log_softmax(logits, dim=-1)
        probs     = log_probs.exp()

        # Get data for all currently remaining masked positions
        pos_tensor = torch.tensor(remaining_masked_pos, device=device, dtype=torch.long)
        mp_probs     = probs[0, pos_tensor]
        mp_log_probs = log_probs[0, pos_tensor]
        orig_ids     = labels[0, pos_tensor]

        k = min(topk, actual_vocab)
        topk_probs, topk_ids = torch.topk(mp_probs, k=k, dim=-1)

        # Confidence metric: probability of the top-1 prediction
        confidence = topk_probs[:, 0]

        # Determine how many tokens to commit this iteration
        # Dynamically scale based on remaining tokens and iterations left
        remaining_iters = max_iters - iter_step
        num_to_commit = max(1, len(remaining_masked_pos) // remaining_iters)

        # Find the indices of the most confident predictions
        conf_vals, conf_indices = torch.topk(confidence, k=num_to_commit)
        
        # Map back to actual sequence positions
        committed_pos_tensor = pos_tensor[conf_indices]
        
        # Extract metrics for the committed tokens
        committed_topk_ids = topk_ids[conf_indices]
        committed_topk_probs = topk_probs[conf_indices]
        committed_orig_ids = orig_ids[conf_indices]
        
        # Log-likelihood / probability of the *original* token
        committed_orig_ll = mp_log_probs.gather(1, committed_orig_ids.unsqueeze(1)).squeeze(1)
        committed_orig_p  = mp_probs.gather(1, committed_orig_ids.unsqueeze(1)).squeeze(1)

        # Shannon entropy (nats)
        committed_entropy = -(mp_probs[conf_indices] * mp_log_probs[conf_indices]).sum(dim=-1)

        # Margin between top-1 and top-2
        if k >= 2:
            committed_margin = committed_topk_probs[:, 0] - committed_topk_probs[:, 1]
        else:
            committed_margin = torch.ones_like(committed_topk_probs[:, 0])

        # Write top-1 predictions into the sequence for the next iteration
        masked_input[0, committed_pos_tensor] = committed_topk_ids[:, 0]

        # Transfer committed data to CPU and store
        _cpos   = committed_pos_tensor.cpu().tolist()
        _coids  = committed_orig_ids.cpu().tolist()
        _ctids  = committed_topk_ids.cpu().tolist()
        _ctprobs= committed_topk_probs.cpu().tolist()
        _coll   = committed_orig_ll.cpu().tolist()
        _cop    = committed_orig_p.cpu().tolist()
        _cent   = committed_entropy.cpu().tolist()
        _cmgn   = committed_margin.cpu().tolist()

        for pos, oid, tids, tprobs, oll, op, ent, mgn in zip(
            _cpos, _coids, _ctids, _ctprobs, _coll, _cop, _cent, _cmgn
        ):
            predictions_dict[pos] = {
                'position': pos,
                'original_id': oid,
                'predicted_id': tids[0],
                'topk': list(zip(tids, tprobs)),
                'original_log_likelihood': oll,
                'original_prob': op,
                'entropy': ent,
                'top1_margin': mgn,
            }

        # Remove committed positions from the remaining list
        committed_set = set(_cpos)
        remaining_masked_pos = [p for p in remaining_masked_pos if p not in committed_set]

    # ---- Assemble output --------------------------------------------------
    # Sort predictions by position index to match original behavior
    predictions = [predictions_dict[p] for p in sorted(predictions_dict.keys())]

    predicted_ids = original_seq[:]
    for pred in predictions:
        predicted_ids[pred['position']] = pred['predicted_id']

    return {
        'original_ids':  original_seq,
        'masked_ids':    initial_masked_ids,
        'predicted_ids': predicted_ids,
        'predictions':   predictions,
    }

def print_masked_predictions_ids(
    results,
    topk=1,
    mask_token='[MASK]',
    mask_idx=18819
):
    """
    Prints aligned views for token-ID–based prediction results:
      • Original      (token IDs)
      • Masked        (token IDs or mask_token placeholder)
      • Predicted     (mask slots filled with colored top-1 IDs)
      • Reconstructed (mask slots filled with plain top-1 IDs)

    Then prints a per-position breakdown of top-k predictions by ID.

    Args:
        results: dict from predict_masked_tokens, with keys
                 'original_ids', 'masked_ids', 'predictions'
        topk: how many of the top predictions to list in the detail section
        mask_token: printed placeholder for a masked slot
        mask_idx: integer ID used to represent the mask in masked_ids
    """
    orig_ids   = results["original_ids"]
    masked_ids = results["masked_ids"]
    preds_map  = {p["position"]: p for p in results["predictions"]}
    n          = len(orig_ids)

    # 1) Prepare display tokens (as strings)
    original_tokens = [str(tid) for tid in orig_ids]
    masked_tokens   = [
        mask_token if tid == mask_idx else str(tid)
        for tid in masked_ids
    ]

    # 2) Build Predicted & Reconstructed views
    predicted_tokens   = []
    reconstructed_ids  = original_tokens.copy()

    for idx in range(n):
        if idx in preds_map:
            top1_id, top1_prob = preds_map[idx]["topk"][0]
            tok_str = str(top1_id)
            # green if correct, red if wrong
            color = "\033[92m" if top1_id == orig_ids[idx] else "\033[91m"
            predicted_tokens.append(f"{color}{tok_str}\033[0m")
            reconstructed_ids[idx] = tok_str
        else:
            predicted_tokens.append(masked_tokens[idx])

    # 3) Print the three aligned lines
    print(f"Original:      {' '.join(original_tokens)}")
    print(f"Masked:        {' '.join(masked_tokens)}")
    print(f"Predicted:     {' '.join(predicted_tokens)}")
    print(f"Reconstructed: {' '.join(reconstructed_ids)}\n")

    # 4) Detailed per-position breakdown
    print("Prediction Details:")
    for pos in sorted(preds_map):
        orig_id      = orig_ids[pos]
            
        pred_id, p   = preds_map[pos]["topk"][0]
            
        status       = "\033[92m✓\033[0m" if pred_id == orig_id else "\033[91m✗\033[0m"
        print(f"Position {pos:2d}: {status}"
              f" Original {orig_id} → Predicted {pred_id} (P={p:.2%})")

        if topk > 1:
            for rank, (tid, prob) in enumerate(preds_map[pos]["topk"][:topk], start=1):
                print(f"    Top-{rank}: {tid} (P={prob:.2%})")

def predict_masked_text(
    model,  
    text, 
    mask_prob=None, 
    mask_positions=None, 
    topk=5, 
    seq_len=2048,
    mask_idx=128,
    pad_idx=129,
    vocab_size=130,
    device='cuda',
    dtype=torch.bfloat16
):
    """
    Predict masked tokens in input text with flexible masking options.
    
    Args:
        model: Trained transformer model
        tokenizer: CharTokenizer instance
        text: Input text string
        mask_prob: Probability for random masking (None for no random masking)
        mask_positions: Specific positions to mask (list of indices)
        topk: Number of top predictions to return per masked position
        device: Device to run inference on
        
    Returns:
        Dictionary containing:
        - 'original_text': Original input text
        - 'masked_text': Text with masks applied
        - 'predictions': List of prediction details for each masked token
    """
    # Convert text to tokens and handle padding
    tokens = [ord(c) for c in text if ord(c) < 128]
    n = len(tokens)
    if n > seq_len:
        tokens = tokens[:seq_len]
        n = seq_len
    padded_tokens = tokens + [pad_idx] * (seq_len - n)
    
    # Convert to tensor and move to device
    input_tensor = torch.tensor([padded_tokens], dtype=torch.long).to(device)
    
    # Handle masking
    if mask_positions is not None:
        # Mask specific positions
        labels = input_tensor.clone()
        mask = torch.zeros_like(input_tensor, dtype=torch.bool, device=device)
        for pos in mask_positions:
            if pos < n:  # Only mask within actual text
                mask[0, pos] = True
        labels[~mask] = -100  # Ignore non-masked positions
        
        # Apply 80-10-10 masking strategy
        masked_input = input_tensor.clone()
        mask_replace = mask & (torch.rand(labels.shape, device=device) < 0.8)
        rand_replace = mask & ~mask_replace & (torch.rand(labels.shape, device=device) < 0.5)
        
        masked_input[mask_replace] = mask_idx
        random_tokens = torch.randint(0, vocab_size-1, labels.shape, device=device)
        masked_input[rand_replace] = random_tokens[rand_replace]
    else:
        # Apply random masking using the mask_tokens function (modified for device consistency)
        mask_prob = mask_prob or 0.15
        labels = input_tensor.clone()
        prob_matrix = torch.full(labels.shape, mask_prob, device=device)
        prob_matrix[input_tensor == pad_idx] = 0.0
        mask_pos = torch.bernoulli(prob_matrix).bool()
        labels[~mask_pos] = -100
        
        masked_input = input_tensor.clone()
        mask_replace = mask_pos & (torch.rand(labels.shape, device=device) < 0.8)
        rand_replace = mask_pos & ~mask_replace & (torch.rand(labels.shape, device=device) < 0.5)
        random_tokens = torch.randint(0, vocab_size-1, labels.shape, device=device)
        
        masked_input[mask_replace] = mask_idx
        masked_input[rand_replace] = random_tokens[rand_replace]
    
    # Create attention mask
    attn_mask = (masked_input != pad_idx).to(device)
    
    # Run model inference
    model.eval()
    with torch.no_grad():
        logits = model(masked_input, mask=attn_mask)
    probs = F.softmax(logits, dim=-1)
    
    # Convert token IDs to characters
    def token_to_char(token_id):
        if token_id < 128:
            return chr(token_id)
        if token_id == mask_idx:
            return "[M]"
        if token_id == pad_idx:
            return "[P]"
        return f"[{token_id}]"
    
    # Process predictions
    masked_tokens = masked_input[0, :n].cpu().tolist()
    label_tokens = labels[0, :n].cpu().tolist()
    
    predictions = []
    masked_display = []
    
    for i, (token, label) in enumerate(zip(masked_tokens, label_tokens)):
        char = token_to_char(token)
        masked_display.append(char)
        
        # Only process actual masked positions
        if label != -100:
            # Get topk predictions
            token_probs = probs[0, i].cpu()
            topk_probs, topk_ids = torch.topk(token_probs, k=topk)
            
            # Convert predictions to characters
            topk_chars = []
            for prob, token_id in zip(topk_probs.tolist(), topk_ids.tolist()):
                pred_char = token_to_char(token_id)
                topk_chars.append((pred_char, prob))
            
            # Get original character
            orig_char = token_to_char(label)
            
            predictions.append({
                'position': i,
                'original_char': orig_char,
                'predicted_char': topk_chars[0][0],
                'topk': topk_chars
            })
    
    return {
        'original_text': [chr(c) for c in tokens],
        'masked_text': ''.join(masked_display),
        'predictions': predictions
    }

def print_masked_predictions(results, topk=1, mask_token='[M]'):
    """
    Prints three aligned views:
      • Original text
      • Masked text (re-parsed so each original index maps to either a char or mask_token)
      • Predicted text    (mask slots filled in with colored predictions)
      • Reconstructed     (mask slots filled in with plain-text predictions)

    Then gives a per-position breakdown of top-k predictions.
    """
    original    = results['original_text']
    masked_text = results['masked_text']
    preds       = {p['position']: p for p in results['predictions']}
    n           = len(original)

    # 1) Turn the raw masked_text into a list of tokens, one per original character.
    masked_tokens = []
    i = 0
    while i < len(masked_text):
        if masked_text.startswith(mask_token, i):
            masked_tokens.append(mask_token)
            i += len(mask_token)
        else:
            masked_tokens.append(masked_text[i])
            i += 1

    if len(masked_tokens) != n:
        print(f"Warning: parsed {len(masked_tokens)} tokens but original length is {n}")

    # 2) Build the colored‐prediction display and the reconstructed string
    predicted_tokens = []
    reconstructed   = list(original)

    for idx, orig_ch in enumerate(original):
        if idx in preds:
            pred_ch, pred_p = preds[idx]['topk'][0]
            color = '\033[92m' if pred_ch == orig_ch else '\033[91m'
            predicted_tokens.append(f"{color}{pred_ch}\033[0m")
            reconstructed[idx] = pred_ch
        else:
            # leave it exactly as it was masked
            predicted_tokens.append(masked_tokens[idx])

    # 3) Print the three lines
    print(f"Original:      {original}")
    print(f"Masked:        {''.join(masked_tokens)}")
    print(f"Predicted:     {''.join(predicted_tokens)}")
    print(f"Reconstructed: {''.join(reconstructed)}")

    # 4) Detail per position
    print("\nPrediction Details:")
    for pos in sorted(preds):
        orig_ch = original[pos]
        pred_ch, pred_p = preds[pos]['topk'][0]
        ok = (pred_ch == orig_ch)
        status = '\033[92m✓\033[0m' if ok else '\033[91m✗\033[0m'
        print(f"Position {pos:2d}: {status} Original '{orig_ch}' → Predicted '{pred_ch}' (P={pred_p:.2%})")
        if topk > 1:
            for rank, (c, p) in enumerate(preds[pos]['topk'][:topk], start=1):
                print(f"    Top-{rank}: {c} (P={p:.2%})")
                
#=================================================================================================================================
# Cross-modal embeddings functions
#=================================================================================================================================

import os
from dataclasses import dataclass
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset


# ==========================================
# 1. Configuration
# ==========================================
@dataclass
class Config:
    lyrics_dim: int = 2048      # Dimension of pre-computed lyrics embeddings
    midi_dim: int = 2048        # Dimension of pre-computed MIDI embeddings
    shared_dim: int = 2048      # Dimension of the shared cross-modal space
    hidden_dim: int = 2048      # Hidden layer size in projection heads
    
    batch_size: int = 512
    epochs: int = 400
    lr: float = 1e-4
    weight_decay: float = 1e-4
    temperature: float = 0.07
    
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_amp: bool = True       # Enable bfloat16 mixed precision
    
    # Plotting and Logging
    print_every_n_steps: int = 100
    plot_every_n_epochs: int = 1
    plot_save_path: str = "cross_modal_training_metrics.png"

# ==========================================
# 2. Dataset
# ==========================================
class CrossModalDataset(Dataset):
    def __init__(self, lyrics_embeddings: np.ndarray, midi_embeddings: np.ndarray):
        assert len(lyrics_embeddings) == len(midi_embeddings), "Mismatched dataset lengths!"
        self.lyrics = torch.tensor(lyrics_embeddings, dtype=torch.float32)
        self.midi = torch.tensor(midi_embeddings, dtype=torch.float32)

    def __len__(self):
        return len(self.lyrics)

    def __getitem__(self, idx):
        return self.lyrics[idx], self.midi[idx]

# ==========================================
# 3. Model Architecture
# ==========================================
class ProjectionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)

class CrossModalBridge(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.lyrics_proj = ProjectionHead(cfg.lyrics_dim, cfg.hidden_dim, cfg.shared_dim)
        self.midi_proj = ProjectionHead(cfg.midi_dim, cfg.hidden_dim, cfg.shared_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / cfg.temperature))

    def forward(self, lyrics_emb, midi_emb):
        lyrics_features = self.lyrics_proj(lyrics_emb)
        midi_features = self.midi_proj(midi_emb)
        lyrics_features = F.normalize(lyrics_features, dim=-1)
        midi_features = F.normalize(midi_features, dim=-1)
        return lyrics_features, midi_features

# ==========================================
# 4. Metrics & Loss
# ==========================================
def compute_batch_metrics(logits: torch.Tensor, labels: torch.Tensor):
    """
    Computes retrieval metrics for a batch.
    logits: (batch_size, batch_size) similarity matrix
    labels: (batch_size,) ground truth indices [0, 1, ..., batch_size-1]
    """
    _, top_indices = logits.topk(5, dim=1) # Get top 5 predictions
    
    # Recall@1 and Recall@5
    correct_top5 = (top_indices == labels.unsqueeze(1))
    recall_at_1 = correct_top5[:, 0].float().mean().item()
    recall_at_5 = correct_top5.any(dim=1).float().mean().item()
    
    # Mean Reciprocal Rank (MRR)
    # Find the rank of the first correct item
    ranks = (correct_top5 == True).max(dim=1).indices.float() + 1.0
    # If no correct item in top 5, rank is infinite (1/rank = 0)
    has_correct = correct_top5.any(dim=1)
    ranks[~has_correct] = float('inf')
    mrr = (1.0 / ranks).mean().item()
    
    # F1 Score (Based on Top-1 predictions)
    preds_top1 = top_indices[:, 0].cpu().numpy()
    labels_np = labels.cpu().numpy()
    f1 = f1_score(labels_np, preds_top1, average='macro')
    
    return recall_at_1, recall_at_5, mrr, f1

def contrastive_loss_with_metrics(lyrics_features, midi_features, logit_scale):
    logit_scale = logit_scale.exp()
    logits_per_lyrics = logit_scale * lyrics_features @ midi_features.t()
    logits_per_midi = logits_per_lyrics.t()

    labels = torch.arange(logits_per_lyrics.shape[0]).to(logits_per_lyrics.device)

    # Loss
    loss_l2m = F.cross_entropy(logits_per_lyrics, labels)
    loss_m2l = F.cross_entropy(logits_per_midi, labels)
    loss = (loss_l2m + loss_m2l) / 2

    # Metrics (Average metrics for both directions)
    r1_l, r5_l, mrr_l, f1_l = compute_batch_metrics(logits_per_lyrics, labels)
    r1_m, r5_m, mrr_m, f1_m = compute_batch_metrics(logits_per_midi, labels)
    
    metrics = {
        'recall@1': (r1_l + r1_m) / 2,
        'recall@5': (r5_l + r5_m) / 2,
        'mrr': (mrr_l + mrr_m) / 2,
        'f1': (f1_l + f1_m) / 2
    }

    return loss, metrics

# ==========================================
# 5. Plotting Utility
# ==========================================
def plot_training_curves(history: dict, save_path: str):
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    
    axs[0, 0].plot(history['loss'], color='red')
    axs[0, 0].set_title('Contrastive Loss')
    axs[0, 0].set_xlabel('Epoch')
    
    axs[0, 1].plot(history['recall@1'], color='blue', label='Recall@1 (Acc)')
    axs[0, 1].plot(history['recall@5'], color='cyan', label='Recall@5')
    axs[0, 1].set_title('Retrieval Recall')
    axs[0, 1].legend()
    axs[0, 1].set_xlabel('Epoch')
    
    axs[1, 0].plot(history['f1'], color='green')
    axs[1, 0].set_title('F1 Score (Top-1)')
    axs[1, 0].set_xlabel('Epoch')
    
    axs[1, 1].plot(history['mrr'], color='purple')
    axs[1, 1].set_title('Mean Reciprocal Rank (MRR)')
    axs[1, 1].set_xlabel('Epoch')
    
    for ax in axs.flat:
        ax.grid(True, linestyle='--', alpha=0.6)
        
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"📊 Plot saved to {save_path}")

# ==========================================
# 6. Training Loop
# ==========================================
def train(model, dataloader, cfg: Config):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    
    model.to(cfg.device)
    
    # Determine device_type for AMP
    device_type = 'cuda' if 'cuda' in cfg.device else 'cpu'
    
    history = {'loss': [], 'recall@1': [], 'recall@5': [], 'mrr': [], 'f1': []}

    for epoch in range(cfg.epochs):
        model.train()
        epoch_loss = 0.0
        epoch_metrics = {k: 0.0 for k in history.keys() if k != 'loss'}
        num_batches = 0
        
        for batch_idx, (lyrics, midi) in enumerate(dataloader):
            lyrics, midi = lyrics.to(cfg.device), midi.to(cfg.device)
            
            # --- Mixed Precision Forward Pass ---
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=cfg.use_amp):
                lyrics_feat, midi_feat = model(lyrics, midi)
                loss, batch_metrics = contrastive_loss_with_metrics(lyrics_feat, midi_feat, model.logit_scale)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            for k, v in batch_metrics.items():
                epoch_metrics[k] += v
            num_batches += 1
            
            # Print step metrics
            if (batch_idx + 1) % cfg.print_every_n_steps == 0:
                print(f"  Epoch {epoch+1} | Step {batch_idx+1}/{len(dataloader)} | Step Loss: {loss.item():.4f}")

        scheduler.step()
        
        # Epoch Averages
        avg_loss = epoch_loss / num_batches
        avg_metrics = {k: v / num_batches for k, v in epoch_metrics.items()}
        
        history['loss'].append(avg_loss)
        for k, v in avg_metrics.items():
            history[k].append(v)
            
        print(f"\n✅ Epoch {epoch+1}/{cfg.epochs} Summary:")
        print(f"   Loss: {avg_loss:.4f} | Acc/R@1: {avg_metrics['recall@1']:.4f} | R@5: {avg_metrics['recall@5']:.4f} | F1: {avg_metrics['f1']:.4f} | MRR: {avg_metrics['mrr']:.4f}\n")
        
        # Plotting
        if (epoch + 1) % cfg.plot_every_n_epochs == 0 or epoch == cfg.epochs - 1:
            plot_training_curves(history, cfg.plot_save_path)

            if epoch % 50 == 0:
                TMIDIX.Tegridy_Any_Pickle_File_Writer([model, history], 'model.pth', verbose=False)

    return model, history

# ==========================================
# 7. Evaluation & Inference
# ==========================================
class CrossModalRetriever:
    def __init__(self, model: CrossModalBridge, cfg: Config):
        self.model = model.to(cfg.device)
        self.model.eval()
        self.cfg = cfg
        self.device_type = 'cuda' if 'cuda' in cfg.device else 'cpu'

    @torch.no_grad()
    def project_lyrics(self, lyrics_emb: torch.Tensor) -> torch.Tensor:
        lyrics_emb = lyrics_emb.to(self.cfg.device)
        with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16, enabled=self.cfg.use_amp):
            return F.normalize(self.model.lyrics_proj(lyrics_emb), dim=-1)

    @torch.no_grad()
    def project_midi(self, midi_emb: torch.Tensor) -> torch.Tensor:
        midi_emb = midi_emb.to(self.cfg.device)
        with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16, enabled=self.cfg.use_amp):
            return F.normalize(self.model.midi_proj(midi_emb), dim=-1)

    @torch.no_grad()
    def retrieve_midi_from_lyrics(self, query_lyrics: torch.Tensor, midi_database: torch.Tensor, top_k=5) -> Tuple[torch.Tensor, torch.Tensor]:
        query_proj = self.project_lyrics(query_lyrics)
        db_proj = self.project_midi(midi_database)
        similarities = query_proj @ db_proj.t()
        scores, indices = similarities.topk(top_k, dim=-1)
        return scores, indices

    @torch.no_grad()
    def retrieve_lyrics_from_midi(self, query_midi: torch.Tensor, lyrics_database: torch.Tensor, top_k=5) -> Tuple[torch.Tensor, torch.Tensor]:
        query_proj = self.project_midi(query_midi)
        db_proj = self.project_lyrics(lyrics_database)
        similarities = query_proj @ db_proj.t()
        scores, indices = similarities.topk(top_k, dim=-1)
        return scores, indices

r'''
--------------
Usage examples
--------------

cfg = Config()

# Create Mock Data
num_samples = 1000
print("Generating mock data...")
mock_lyrics = np.random.randn(num_samples, cfg.lyrics_dim).astype(np.float32)
mock_midi = np.random.randn(num_samples, cfg.midi_dim).astype(np.float32)

dataset = CrossModalDataset(mock_lyrics, mock_midi)
dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=True)

model = CrossModalBridge(cfg)

print(f"Starting training with AMP bfloat16={cfg.use_amp} on device={cfg.device}...")
trained_model, history = train(model, dataloader, cfg)

print("\nTesting Cross-Modal Inference...")
retriever = CrossModalRetriever(trained_model, cfg)

midi_db = torch.tensor(mock_midi[:100], dtype=torch.float32)
lyrics_db = torch.tensor(mock_lyrics[:100], dtype=torch.float32)

query_lyric = lyrics_db[0:1] 
scores, indices = retriever.retrieve_midi_from_lyrics(query_lyric, midi_db, top_k=5)
print(f"Top 5 MIDI indices matching Lyric 0: {indices.cpu().numpy()}")

query_midi = midi_db[5:6] 
scores, indices = retriever.retrieve_lyrics_from_midi(query_midi, lyrics_db, top_k=5)
print(f"Top 5 Lyrics indices matching MIDI 5: {indices.cpu().numpy()}")
'''

#=================================================================================================================================
# MIDI PCA functions for non-autoregressive masked encoder models
#=================================================================================================================================

from contextlib import contextmanager

# ──────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────

@contextmanager
def _no_flash(model):
    """Temporarily disable flash attention so that attention weight
    matrices are materialised and returned in intermediates."""
    saved: dict[str, bool] = {}
    for name, mod in model.named_modules():
        if hasattr(mod, 'flash'):
            saved[name] = mod.flash
            mod.flash = False
    try:
        yield
    finally:
        for name, mod in model.named_modules():
            if name in saved:
                mod.flash = saved[name]


def _call(model, input_ids, **kw):
    """Call the model; always return (output, intermediates).
    Handles versions that return either a dataclass, a plain list, or a tuple."""
    out = model(input_ids, **kw)
    if isinstance(out, tuple):
        return out[0], out[1]
    return out, None


def _hidden(output, intermediates):
    """Return hidden states (before any logits projection) whenever
    possible, falling back to the raw output."""
    if intermediates is not None:
        if hasattr(intermediates, 'last_hidden'):
            lh = intermediates.last_hidden
            if lh is not None:
                return lh
    return output


def _extract_attn_layers(intermediates) -> List[torch.Tensor]:
    """
    Extract attention weight matrices from the model intermediates,
    supporting all x-transformers return formats:
      - A LayerIntermediates dataclass
      - A flat list of Tensors
      - A list of Intermediates objects
      - Nested lists / tuples
    """
    if intermediates is None:
        return []

    # 1. LayerIntermediates dataclass
    if hasattr(intermediates, 'attn_intermediates'):
        raw = intermediates.attn_intermediates
        if raw is None:
            return []
        intermediates = raw

    # 2. Ensure we are working with an iterable
    if not isinstance(intermediates, (list, tuple)):
        return []

    # 3. Unwrap any nested structures (e.g. list of tuples containing Tensors)
    flat_list = []
    stack = list(intermediates)
    while stack:
        item = stack.pop(0)
        if isinstance(item, (list, tuple)):
            stack.extend(item)
        else:
            flat_list.append(item)

    # 4. Extract actual attention Tensor from each item
    attn_mats = []
    for item in flat_list:
        if isinstance(item, torch.Tensor):
            attn_mats.append(item)
        elif hasattr(item, 'post_softmax_attn') and item.post_softmax_attn is not None:
            attn_mats.append(item.post_softmax_attn)
        elif hasattr(item, 'pre_softmax_attn') and item.pre_softmax_attn is not None:
            a = item.pre_softmax_attn.float().softmax(dim=-1)
            attn_mats.append(a)

    return [a.float() for a in attn_mats]


def _exclude_pad(scores, ids, pad_id):
    return scores.masked_fill(ids == pad_id, float('-inf'))


def _topk(scores, ids, k, pad_id):
    n_valid = int((ids != pad_id).sum(dim=-1).min().item())
    k = min(k, max(n_valid, 1))
    top_scores, top_indices = _exclude_pad(scores, ids, pad_id).topk(k, dim=-1)
    return top_indices, top_scores

# ──────────────────────────────────────────────────────────
# METHOD 1 — Gradient Saliency
# ──────────────────────────────────────────────────────────

def principal_tokens_gradient(
    model: TransformerWrapper,
    input_ids: torch.Tensor,
    top_k: int = 10,
    pad_id: int = 334,
    pool: Literal['mean', 'cls', 'max'] = 'mean',
    device='cuda'
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Gradient saliency: token importance = ‖∂S / ∂E_i‖₂  where *S* is a
    scalar summarising the encoder output and *E_i* is the embedding of
    token *i*.

    * One forward + one backward pass → **fast**
    * Compatible with flash attention (no attention matrices needed)
    * Rooted in Simonyan et al. (2014) deep-LIFT / saliency maps

    Parameters
    ----------
    pool : how to reduce the (B, N, D) hidden states to a scalar *S*
           'mean' – mean-pool over non-pad positions  (default, stable)
           'cls'  – use the first position
           'max'  – max-over-pos of the L2 norm per position
    """
    was_grad = torch.is_grad_enabled()
    torch.set_grad_enabled(True)

    model.eval()
    input_ids = input_ids.to(device)
    B, N = input_ids.shape

    emb_out: Union[torch.Tensor, None] = None

    def _hook(_module, _inp, out):
        nonlocal emb_out
        emb_out = out.detach().requires_grad_(True)
        return emb_out

    handle = model.token_emb.register_forward_hook(_hook)

    output, intermediates = _call(model, input_ids)
    h = _hidden(output, intermediates).float()

    pad_m = (input_ids != pad_id).unsqueeze(-1).float()

    if pool == 'mean':
        repr_ = (h * pad_m).sum(1) / pad_m.sum(1).clamp(min=1)
    elif pool == 'cls':
        repr_ = h[:, 0]
    elif pool == 'max':
        repr_ = h.norm(dim=-1).masked_fill(~(input_ids != pad_id), 0).max(dim=1).values
    else:
        raise ValueError(f"Unknown pool '{pool}'")

    score = repr_.norm()

    model.zero_grad()
    score.backward()

    importance = emb_out.grad.float().norm(dim=-1)

    handle.remove()
    torch.set_grad_enabled(was_grad)

    return _topk(importance, input_ids, top_k, pad_id)


# ──────────────────────────────────────────────────────────
# METHOD 2 — Attention Received / Rollout
# ──────────────────────────────────────────────────────────

def principal_tokens_attention(
    model: TransformerWrapper,
    input_ids: torch.Tensor,
    top_k: int = 10,
    pad_id: int = 334,
    mode: Literal['received', 'rollout'] = 'received',
    device='cuda'
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Attention-based importance.

    * One forward pass (flash is **temporarily disabled** so that
      post-softmax attention matrices are returned).
    * ``'received'`` – average column-sum of attention across all layers
      & heads (how much each token is *attended to*).
    * ``'rollout'``  – attention rollout (Abnar & Zuidema, 2020) which
      propagates attention through layers while accounting for residual
      connections.

    **Note:** materialising (N × N) attention for long sequences and many
    layers is memory-intensive.  For N > 512 consider the gradient method
    instead.
    """
    model.eval()
    input_ids = input_ids.to(device)
    B, N = input_ids.shape

    with _no_flash(model):
        with torch.no_grad():
            _, intermediates = _call(model, input_ids, return_attn=True)

            mats = _extract_attn_layers(intermediates)

            if not mats:
                raise RuntimeError(
                    "No attention weights found in intermediates. Ensure "
                    "flash was successfully disabled and the encoder stores intermediates."
                )

            eye = torch.eye(N, device=device, dtype=torch.float32)

            if mode == 'received':
                importance = torch.zeros(B, N, device=device, dtype=torch.float32)
                for a in mats:
                    importance += a.sum(dim=(1, 2))
                importance /= len(mats)

            elif mode == 'rollout':
                result = eye.unsqueeze(0).expand(B, -1, -1).clone()
                for a in mats:
                    a_mean = a.mean(dim=1)
                    a_res  = 0.5 * a_mean + 0.5 * eye
                    result = torch.bmm(a_res, result)
                importance = result.sum(dim=1)
            else:
                raise ValueError(f"Unknown mode '{mode}'")

    return _topk(importance, input_ids, top_k, pad_id)


# ──────────────────────────────────────────────────────────
# METHOD 3 — Occlusion / Leave-One-Out
# ──────────────────────────────────────────────────────────

def principal_tokens_occlusion(
    model: TransformerWrapper,
    input_ids: torch.Tensor,
    top_k: int = 10,
    mask_id: int = 333,
    pad_id: int = 334,
    chunk: int = 64,
    device='cuda'
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Occlusion: replace each token with ``<MASK>`` one at a time and
    measure the change in the encoder's pooled representation.
    Tokens whose removal causes the **largest** change are the most
    principal.

    * O(N) forward passes, batched for efficiency.
    * Most principled / interpretable method.
    * Currently supports **batch_size = 1**.

    Parameters
    ----------
    chunk : how many positions to process per batched forward pass
            (trade memory ↔ speed).
    """
    model.eval()
    input_ids = input_ids.to(device)
    assert input_ids.shape[0] == 1, "Occlusion currently supports batch_size=1"
    _, N = input_ids.shape

    valid = (input_ids[0] != pad_id).nonzero(as_tuple=True)[0]

    with torch.no_grad():
        out, inter = _call(model, input_ids)
        h0 = _hidden(out, inter).float()
        pm = (input_ids != pad_id).unsqueeze(-1).float()
        base = (h0 * pm).sum(1) / pm.sum(1).clamp(min=1)

    importance = torch.zeros(1, N, device=device, dtype=torch.float32)

    for s in range(0, len(valid), chunk):
        pos = valid[s : s + chunk]
        bs  = pos.shape[0]
        batch = input_ids.expand(bs, -1).clone()
        batch[torch.arange(bs, device=device), pos] = mask_id

        with torch.no_grad():
            out, inter = _call(model, batch)
            h = _hidden(out, inter).float()
            pm_b = (input_ids != pad_id).unsqueeze(-1).float().expand(bs, -1, -1)
            repr_ = (h * pm_b).sum(1) / pm_b.sum(1).clamp(min=1)

        dist = F.mse_loss(repr_, base.expand(bs, -1), reduction='none').sum(-1)
        importance[0, pos] = dist

    return _topk(importance, input_ids, top_k, pad_id)


# ──────────────────────────────────────────────────────────
# METHOD 4 — MLM Prediction Difficulty
# ──────────────────────────────────────────────────────────

def principal_tokens_prediction(
    model: TransformerWrapper,
    input_ids: torch.Tensor,
    top_k: int = 10,
    mask_id: int = 333,
    pad_id: int = 334,
    chunk: int = 64,
    device='cuda'
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Mask each token individually and compute the cross-entropy of the
    model's prediction for that token.  Tokens with **higher** loss
    carry more unique, irreplaceable information → more principal.

    * O(N) forward passes (batched).
    * Requires a logits head (``to_logits``) or tied embeddings.
    * Currently supports **batch_size = 1**.
    """
    model.eval()
    input_ids = input_ids.to(device)
    assert input_ids.shape[0] == 1, "Prediction method supports batch_size=1"
    _, N = input_ids.shape

    valid = (input_ids[0] != pad_id).nonzero(as_tuple=True)[0]

    importance = torch.zeros(1, N, device=device, dtype=torch.float32)

    has_logits = hasattr(model, 'to_logits') and model.to_logits is not None

    for s in range(0, len(valid), chunk):
        pos = valid[s : s + chunk]
        bs  = pos.shape[0]
        batch = input_ids.expand(bs, -1).clone()
        batch[torch.arange(bs, device=device), pos] = mask_id

        with torch.no_grad():
            out, _ = _call(model, batch)

            if has_logits:
                logits = out.float()
            else:
                logits = F.linear(
                    out.float(),
                    model.token_emb.emb.weight.float(),
                )

            logits_at = logits[torch.arange(bs, device=device), pos]
            targets   = input_ids[0, pos]
            loss = F.cross_entropy(logits_at, targets, reduction='none')
        importance[0, pos] = loss

    return _topk(importance, input_ids, top_k, pad_id)


# ──────────────────────────────────────────────────────────
# METHOD 5 — Ultimate (Multi-Method Consensus + Interaction)
# ──────────────────────────────────────────────────────────
#
# Internal score-computation helpers used only by the ultimate method.
# These return raw (B, N) score tensors without top-k selection so the
# ultimate method can normalise and fuse them.
# ──────────────────────────────────────────────────────────

def _compute_ig_scores(
    model: TransformerWrapper,
    input_ids: torch.Tensor,
    mask_id: int,
    pad_id: int,
    pool: str,
    steps: int,
) -> torch.Tensor:
    """
    Integrated Gradients (Sundararajan et al., 2017).

    Computes path-attributed gradients from a *masked baseline* to the
    actual input along a straight-line interpolation in embedding space.
    At each step α ∈ (0, 1] the token-embedding output is replaced by
    ``baseline + α · (actual − baseline)`` via a forward hook.

    Key advantages over vanilla gradient saliency
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    * **Completeness axiom** — attributions sum exactly to the output
      difference (F(actual) − F(baseline)), guaranteeing no missing
      or excess attribution.
    * **Saturation-immune** — by averaging gradients along the full
      path the method is not fooled by saturated activations.
    * **Implementation-invariant** — two functionally equivalent
      networks receive the same attribution.
    """
    was_grad = torch.is_grad_enabled()
    torch.set_grad_enabled(True)
    model.eval()

    B, N = input_ids.shape

    # Baseline: replace every non-pad token with <MASK>
    baseline_ids = input_ids.clone()
    baseline_ids[baseline_ids != pad_id] = mask_id

    with torch.no_grad():
        actual_emb   = model.token_emb(input_ids).detach()     # native dtype
        baseline_emb = model.token_emb(baseline_ids).detach()  # native dtype

    delta    = actual_emb - baseline_emb                       # native dtype
    pad_mask = (input_ids != pad_id).unsqueeze(-1).float()     # (B, N, 1)

    # Accumulate in float32 for numerical precision
    accumulated = torch.zeros_like(actual_emb.float())

    for step_idx in range(1, steps + 1):
        alpha  = step_idx / steps
        # Keep interp in native dtype so the hook output matches model expectations
        interp = (baseline_emb + alpha * delta).detach().requires_grad_(True)

        # ---- hook to inject the interpolated embedding ----
        def _make_hook(emb):
            def _hook(_module, _inp, out):
                return emb
            return _hook

        handle = model.token_emb.register_forward_hook(_make_hook(interp))

        output, intermediates = _call(model, input_ids)
        h = _hidden(output, intermediates).float()

        # Scalar summary (same logic as gradient method)
        if pool == 'mean':
            repr_ = (h * pad_mask).sum(1) / pad_mask.sum(1).clamp(min=1)
        elif pool == 'cls':
            repr_ = h[:, 0]
        elif pool == 'max':
            repr_ = h.norm(dim=-1).masked_fill(~(input_ids != pad_id), 0).max(dim=1).values
        else:
            raise ValueError(f"Unknown pool '{pool}'")

        score = repr_.norm()

        model.zero_grad()
        score.backward()

        # Accumulate gradients in float32
        accumulated += interp.grad.float()
        handle.remove()

    avg_grad = accumulated / steps
    ig = delta.float() * avg_grad                              # (B, N, D)
    importance = ig.abs().sum(dim=-1)                           # (B, N)

    torch.set_grad_enabled(was_grad)
    return importance


def _compute_occlusion_scores(
    model: TransformerWrapper,
    input_ids: torch.Tensor,
    mask_id: int,
    pad_id: int,
    chunk: int,
    device='cuda'
) -> torch.Tensor:
    """Leave-one-out occlusion: raw (B, N) MSE-distance scores."""
    model.eval()
    B, N = input_ids.shape
    valid = (input_ids[0] != pad_id).nonzero(as_tuple=True)[0]

    with torch.no_grad():
        out, inter = _call(model, input_ids)
        h0 = _hidden(out, inter).float()
        pm = (input_ids != pad_id).unsqueeze(-1).float()
        base = (h0 * pm).sum(1) / pm.sum(1).clamp(min=1)

    importance = torch.zeros(B, N, device=device, dtype=torch.float32)

    for s in range(0, len(valid), chunk):
        pos = valid[s : s + chunk]
        bs  = pos.shape[0]
        batch = input_ids.expand(bs, -1).clone()
        batch[torch.arange(bs, device=device), pos] = mask_id

        with torch.no_grad():
            out, inter = _call(model, batch)
            h = _hidden(out, inter).float()
            pm_b = (input_ids != pad_id).unsqueeze(-1).float().expand(bs, -1, -1)
            repr_ = (h * pm_b).sum(1) / pm_b.sum(1).clamp(min=1)

        dist = F.mse_loss(repr_, base.expand(bs, -1), reduction='none').sum(-1)
        importance[0, pos] = dist

    return importance


def _compute_prediction_scores(
    model: TransformerWrapper,
    input_ids: torch.Tensor,
    mask_id: int,
    pad_id: int,
    chunk: int,
    device='cuda'
) -> torch.Tensor:
    """MLM prediction difficulty: raw (B, N) cross-entropy scores."""
    model.eval()
    B, N = input_ids.shape
    valid = (input_ids[0] != pad_id).nonzero(as_tuple=True)[0]
    has_logits = hasattr(model, 'to_logits') and model.to_logits is not None

    importance = torch.zeros(B, N, device=device, dtype=torch.float32)

    for s in range(0, len(valid), chunk):
        pos = valid[s : s + chunk]
        bs  = pos.shape[0]
        batch = input_ids.expand(bs, -1).clone()
        batch[torch.arange(bs, device=device), pos] = mask_id

        with torch.no_grad():
            out, _ = _call(model, batch)

            if has_logits:
                logits = out.float()
            else:
                logits = F.linear(out.float(), model.token_emb.emb.weight.float())

            logits_at = logits[torch.arange(bs, device=device), pos]
            targets   = input_ids[0, pos]
            loss = F.cross_entropy(logits_at, targets, reduction='none')
        importance[0, pos] = loss

    return importance


def _compute_attention_scores(
    model: TransformerWrapper,
    input_ids: torch.Tensor,
    pad_id: int,
    device='cuda'
) -> torch.Tensor:
    """Attention rollout: raw (B, N) centrality scores."""
    model.eval()
    B, N = input_ids.shape

    with _no_flash(model):
        with torch.no_grad():
            _, intermediates = _call(model, input_ids, return_attn=True)
            mats = _extract_attn_layers(intermediates)

            if not mats:
                raise RuntimeError("No attention weights found.")

            eye = torch.eye(N, device=device, dtype=torch.float32)
            result = eye.unsqueeze(0).expand(B, -1, -1).clone()

            for a in mats:
                a_mean = a.mean(dim=1)               # (B, N, N)
                a_res  = 0.5 * a_mean + 0.5 * eye    # residual
                result = torch.bmm(a_res, result)

            importance = result.sum(dim=1)            # (B, N)

    return importance


def _compute_pairwise_synergy(
    model: TransformerWrapper,
    input_ids: torch.Tensor,
    positions: List[int],
    mask_id: int,
    pad_id: int,
    individual_occ: torch.Tensor,
    chunk: int,
    device='cuda'
) -> torch.Tensor:
    """
    Pairwise occlusion synergy for second-order interaction effects.

    For every pair (i, j) among *positions* we mask both tokens at once
    and measure::

        Synergy(i, j) = max(0,  Δ(i,j) − Δ(i) − Δ(j))

    where Δ(S) is the MSE change in the pooled representation when the
    token set *S* is masked.  Positive synergy means that tokens *i* and
    *j* are **super-additive**: their combined importance exceeds the sum
    of their individual contributions, revealing contextual dependencies
    that first-order occlusion misses.

    Returns a (B, N) tensor with the *average positive synergy* per token.
    """
    B, N = input_ids.shape
    n_pos = len(positions)
    if n_pos < 2:
        return torch.zeros(B, N, device=device, dtype=torch.float32)

    # Baseline representation
    with torch.no_grad():
        out, inter = _call(model, input_ids)
        h0 = _hidden(out, inter).float()
        pm = (input_ids != pad_id).unsqueeze(-1).float()
        base = (h0 * pm).sum(1) / pm.sum(1).clamp(min=1)

    # Enumerate all pairs
    pairs = []
    for i in range(n_pos):
        for j in range(i + 1, n_pos):
            pairs.append((positions[i], positions[j]))

    synergy_accum = torch.zeros(B, N, device=device, dtype=torch.float32)
    synergy_count = torch.zeros(N, device=device, dtype=torch.long)

    for s in range(0, len(pairs), chunk):
        batch_pairs = pairs[s : s + chunk]
        bs = len(batch_pairs)
        batch = input_ids.expand(bs, -1).clone()

        for b, (pi, pj) in enumerate(batch_pairs):
            batch[b, pi] = mask_id
            batch[b, pj] = mask_id

        with torch.no_grad():
            out, inter = _call(model, batch)
            h = _hidden(out, inter).float()
            pm_b = (input_ids != pad_id).unsqueeze(-1).float().expand(bs, -1, -1)
            repr_ = (h * pm_b).sum(1) / pm_b.sum(1).clamp(min=1)

        dist = F.mse_loss(repr_, base.expand(bs, -1), reduction='none').sum(-1)

        for b, (pi, pj) in enumerate(batch_pairs):
            dij = dist[b].item()
            di  = individual_occ[0, pi].item()
            dj  = individual_occ[0, pj].item()
            syn = max(0.0, dij - di - dj)

            synergy_accum[0, pi] += syn
            synergy_accum[0, pj] += syn
            synergy_count[pi] += 1
            synergy_count[pj] += 1

    mask = synergy_count > 0
    synergy_accum[0, mask] /= synergy_count[mask].float()

    return synergy_accum


def _minmax_norm(
    tensor: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Min-max normalise to [0, 1] over valid (non-pad) positions only."""
    t = tensor.float().clone()
    masked = t.masked_fill(~valid_mask, float('-inf'))
    t_min  = masked.min(dim=-1, keepdim=True).values
    t_max  = masked.max(dim=-1, keepdim=True).values
    t_range = (t_max - t_min).clamp(min=1e-8)
    t = (t - t_min) / t_range
    return t.masked_fill(~valid_mask, 0.0)


def _borda_ranks(
    tensor: torch.Tensor,
    valid_mask: torch.Tensor,
    device='cuda'
) -> torch.Tensor:
    """
    Borda count rank scores: convert a (B, N) importance tensor into
    Borda rank points.  The token with the highest score receives
    rank ``n_valid − 1``, the lowest receives ``0``.  Pad positions
    receive ``0``.
    """
    B, N = tensor.shape
    t = tensor.float().clone()
    t = t.masked_fill(~valid_mask, float('-inf'))   # pads sort first
    sorted_idx = t.argsort(dim=-1)                   # ascending
    rank_vals  = torch.arange(N, device=device, dtype=torch.float32)
    rank_vals  = rank_vals.unsqueeze(0).expand(B, -1)
    borda = torch.zeros(B, N, device=device, dtype=torch.float32)
    borda.scatter_(dim=-1, index=sorted_idx, src=rank_vals)
    return borda.masked_fill(~valid_mask, 0.0)


# ──────────────────────────────────────────────────────────
# METHOD 5 — Ultimate: public entry point
# ──────────────────────────────────────────────────────────

def principal_tokens_ultimate(
    model: TransformerWrapper,
    input_ids: torch.Tensor,
    top_k: int = 10,
    mask_id: int = 333,
    pad_id: int = 334,
    chunk: int = 64,
    pool: Literal['mean', 'cls', 'max'] = 'mean',
    ig_steps: int = 20,
    weights: dict | None = None,
    fusion: Literal['rank', 'score', 'both'] = 'both',
    pairwise_refine: bool = True,
    pairwise_top_n: int = 20,
    device='cuda'
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    **Ultimate** precision principal token identification.

    Combines four orthogonal importance signals via multi-method
    consensus and optionally refines with pairwise interaction analysis.

    Signals
    ~~~~~~~
    1. **Integrated Gradients** — Path-attributed gradients from a
       masked baseline to the actual input.  Satisfies the completeness
       axiom, is immune to gradient saturation, and provides faithful
       attribution of each token's contribution to the output.

    2. **Leave-One-Out Occlusion** — Directly measures each token's
       causal contribution to the pooled representation.  The most
       principled first-order method.

    3. **MLM Prediction Difficulty** — Cross-entropy of predicting the
       original token when masked.  Quantifies information uniqueness.

    4. **Attention Rollout** — Centrality in the attention graph with
       residual propagation.  Captures structural / positional importance.

    Fusion strategies
    ~~~~~~~~~~~~~~~~~
    ``'rank'``
      Borda count rank aggregation.  Each method ranks all tokens; rank
      points are summed across methods (weighted).  Robust to scale
      differences and outliers.

    ``'score'``
      Weighted sum of min-max normalised scores.  Preserves magnitude
      information that rank aggregation discards.

    ``'both'`` *(default)*
      Average of the rank-fusion and score-fusion maps (each first
      normalised to [0, 1]).  Captures the strengths of both approaches
      — the robustness of ranks and the discriminative power of
      magnitudes.

    Pairwise occlusion refinement
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    When ``pairwise_refine=True``, the top ``pairwise_top_n`` candidates
    from the initial consensus are subjected to a second-order analysis:
    every pair is masked simultaneously and the *synergy*
    (Δ(i,j) − Δ(i) − Δ(j)) is computed.  Tokens that participate in
    super-additive pairs receive a bonus, ensuring that tokens whose
    importance is primarily contextual are not overlooked.

    Precision: ULTIMATE  |  Accuracy: ULTIMATE

    Parameters
    ----------
    top_k : int
        Number of principal tokens to return.
    chunk : int
        Batch size for occlusion / prediction forward passes.
    pool : str
        Pooling strategy for integrated gradients ('mean', 'cls', 'max').
    ig_steps : int
        Number of interpolation steps for integrated gradients.
        More steps → more faithful attribution but slower.
    weights : dict or None
        Per-method weights, e.g.
        ``{'occlusion': 1.0, 'prediction': 1.0,
          'integrated_gradients': 0.7, 'attention': 0.3}``.
        A weight of 0 skips that method entirely.  If *None*, sensible
        defaults are used (occlusion & prediction weighted highest).
    fusion : str
        ``'rank'``, ``'score'``, or ``'both'``.
    pairwise_refine : bool
        Whether to run pairwise synergy refinement on top candidates.
    pairwise_top_n : int
        How many top candidates to consider for pairwise refinement.

    Returns
    -------
    indices : (batch, top_k)  positions of the principal tokens
    scores  : (batch, top_k)  importance scores  (higher ⇒ more principal)
    """
    model.eval()
    input_ids = input_ids.to(device)
    B, N = input_ids.shape
    assert B == 1, "Ultimate method currently supports batch_size=1"

    valid_mask = (input_ids != pad_id)                              # (B, N)
    n_valid    = int(valid_mask.sum(dim=-1).min().item())

    # ── Default weights (occlusion & prediction most reliable) ──────
    if weights is None:
        weights = {
            'occlusion':            1.0,
            'prediction':           1.0,
            'integrated_gradients': 0.7,
            'attention':            0.3,
        }

    # ── Step 1: Compute individual method scores ────────────────────
    raw_scores: dict[str, torch.Tensor] = {}

    if weights.get('integrated_gradients', 0) > 0 and ig_steps > 0:
        raw_scores['integrated_gradients'] = _compute_ig_scores(
            model, input_ids, mask_id, pad_id, pool, ig_steps,
        )

    if weights.get('occlusion', 0) > 0:
        raw_scores['occlusion'] = _compute_occlusion_scores(
            model, input_ids, mask_id, pad_id, chunk,
        )

    if weights.get('prediction', 0) > 0:
        raw_scores['prediction'] = _compute_prediction_scores(
            model, input_ids, mask_id, pad_id, chunk,
        )

    if weights.get('attention', 0) > 0:
        try:
            raw_scores['attention'] = _compute_attention_scores(
                model, input_ids, pad_id,
            )
        except RuntimeError:
            pass  # gracefully skip if attention weights unavailable

    if not raw_scores:
        raise ValueError(
            "No importance methods could be computed.  Check weights and model configuration."
        )

    # ── Step 2: Normalise & rank each method ────────────────────────
    normed: dict[str, torch.Tensor] = {}
    ranks:  dict[str, torch.Tensor] = {}

    for name, score in raw_scores.items():
        normed[name] = _minmax_norm(score, valid_mask)
        ranks[name]  = _borda_ranks(score, valid_mask)

    # ── Step 3: Fuse scores ─────────────────────────────────────────
    active = {k: v for k, v in weights.items() if k in raw_scores and v > 0}
    w_sum  = sum(active.values())

    if fusion in ('rank', 'both'):
        rank_fused = sum(
            ranks[name] * active[name] for name in active
        ) / w_sum
        rank_fused = _minmax_norm(rank_fused, valid_mask)

    if fusion in ('score', 'both'):
        score_fused = sum(
            normed[name] * active[name] for name in active
        ) / w_sum
        score_fused = _minmax_norm(score_fused, valid_mask)

    if fusion == 'rank':
        consensus = rank_fused
    elif fusion == 'score':
        consensus = score_fused
    else:                                                           # 'both'
        consensus = 0.5 * rank_fused + 0.5 * score_fused

    # ── Step 4: Pairwise occlusion refinement ───────────────────────
    if pairwise_refine and 'occlusion' in raw_scores and pairwise_top_n >= 2:
        refine_k   = min(pairwise_top_n, n_valid)
        cand_scores = consensus.masked_fill(~valid_mask, float('-inf'))
        _, cand_idx = cand_scores.topk(refine_k, dim=-1)
        positions   = cand_idx[0].tolist()

        if len(positions) >= 2:
            occ_scores = raw_scores['occlusion']
            synergy    = _compute_pairwise_synergy(
                model, input_ids, positions, mask_id, pad_id, occ_scores, chunk,
            )
            synergy_normed = _minmax_norm(synergy, valid_mask)
            # Blend synergy into consensus (weight 0.2 keeps it as a
            # tie-breaker / refinement without overpowering first-order signals)
            consensus = consensus + 0.2 * synergy_normed

    # ── Step 5: Return top-k ────────────────────────────────────────
    return _topk(consensus, input_ids, top_k, pad_id)


# ──────────────────────────────────────────────────────────
# Unified interface
# ──────────────────────────────────────────────────────────

def find_principal_tokens(
    model: TransformerWrapper,
    input_ids: torch.Tensor,
    top_k: int = 10,
    device='cuda',
    method: Literal[
        'gradient',
        'attention',
        'occlusion',
        'prediction',
        'ultimate',
    ] = 'gradient',
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return the top-k most important (principal) token positions in
    ``input_ids`` according to the chosen ``method``.

    Parameters
    ----------
    model     : pre-trained TransformerWrapper encoder
    input_ids : (batch, seq_len) integer token IDs
    top_k     : number of principal tokens to return
    method    : importance-scoring method

        ``'gradient'``
            Gradient saliency – **fast** (1 fwd + 1 bwd), works with
            flash attention.  Recommended default.

        ``'attention'``
            Attention received or rollout – 1 forward pass; flash is
            temporarily disabled.  ``mode='received'`` (default) or
            ``mode='rollout'``.

        ``'occlusion'``
            Leave-one-out masking – **principled** but O(N) forward
            passes.  Set ``chunk=…`` to control memory.

        ``'prediction'``
            MLM prediction difficulty – masks each token and measures
            cross-entropy.  O(N) forward passes.

        ``'ultimate'``
            Multi-method consensus — fuses Integrated Gradients,
            Occlusion, Prediction Difficulty, and Attention Rollout
            via dual Borda rank + normalised score fusion, with
            optional pairwise synergy refinement.  **Highest possible
            precision and accuracy** at greater computational cost.

    **kwargs  : forwarded to the chosen method (see individual
                docstrings for details).

    Returns
    -------
    indices : (batch, top_k)  positions of the principal tokens
    scores  : (batch, top_k)  importance scores  (higher ⇒ more principal)
    """
    dispatch = {
        'gradient':   principal_tokens_gradient,
        'attention':  principal_tokens_attention,
        'occlusion':  principal_tokens_occlusion,
        'prediction': principal_tokens_prediction,
        'ultimate':   principal_tokens_ultimate,
    }
    if method not in dispatch:
        raise ValueError(
            f"method must be one of {list(dispatch)}, got '{method}'"
        )
    return dispatch[method](model, input_ids, top_k=top_k, device=device, **kwargs)

'''
# ──────────────────────────────────────────────────────────
# Example usage
# ──────────────────────────────────────────────────────────

if __name__ == '__main__':

    seq = torch.tensor([chords]).cuda()

    # ── 1. Gradient saliency  (recommended – fast & flash-safe) ────
    idx, val = find_principal_tokens(model, seq, top_k=10, method='gradient')
    print("Gradient saliency")
    print(f"  indices (positions) : {idx}")
    print(f"  scores  (importance): {val}\n")

    # ── 2. Attention received  (interpretable, disables flash) ─────
    idx, val = find_principal_tokens(
        model, seq, top_k=10, method='attention', mode='received',
    )
    print("Attention received")
    print(f"  indices (positions) : {idx}")
    print(f"  scores  (importance): {val}\n")

    # ── 2b. Attention rollout ──────────────────────────────────────
    idx, val = find_principal_tokens(
        model, seq, top_k=10, method='attention', mode='rollout',
    )
    print("Attention rollout")
    print(f"  indices (positions) : {idx}")
    print(f"  scores  (importance): {val}\n")

    # ── 3. Occlusion  (principled, slow) ──────────────────────────
    idx, val = find_principal_tokens(
        model, seq, top_k=10, method='occlusion', chunk=32,
    )
    print("Occlusion")
    print(f"  indices (positions) : {idx}")
    print(f"  scores  (importance): {val}\n")

    # ── 4. Prediction difficulty  (for masked LMs) ────────────────
    idx, val = find_principal_tokens(
        model, seq, top_k=10, method='prediction', chunk=32,
    )
    print("Prediction difficulty")
    print(f"  indices (positions) : {idx}")
    print(f"  scores  (importance): {val}\n")

    # ── 5. Ultimate  (maximum precision & accuracy) ───────────────
    idx, val = find_principal_tokens(
        model, seq, top_k=10, method='ultimate',
        ig_steps=20, chunk=32, pool='mean',
        fusion='both', pairwise_refine=True, pairwise_top_n=20,
    )
    print("Ultimate consensus")
    print(f"  indices (positions) : {idx}")
    print(f"  scores  (importance): {val}\n")
'''

#=================================================================================================================================
# This is the end of Legacy Python module
#=================================================================================================================================