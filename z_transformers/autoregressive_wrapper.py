"""Autoregressive wrapper - enhanced drop-in replacement for x-transformers (v2.34.5+)

A fully self-contained, drop-in replacement for `autoregressive_wrapper.py` from
https://github.com/lucidrains/x-transformers, with a set of opt-in generation and
training enhancements. With none of the new keyword arguments used, behavior is
identical to the original module (same tokens, same losses, same returns).

New opt-in features
------------------

1.  token bias       - `token_bias`, given as a dict {token_id: bias} (shared across
                       the batch) or a tensor of shape (vocab,) (shared) or
                       (batch, vocab) (per sequence), added to the logits each step

2.  token masking    - `masked_tokens`, a list / tuple / set or tensor of token ids
                       that are forbidden from being generated (-inf logits)

3.  penalties        - `repetition_penalty` (ctrl paper), `presence_penalty` and
                       `frequency_penalty` (openai)

4.  return prime     - `return_prime`, returns the prompt tokens (as aligned)
                       followed by the generated tokens

5.  verbosity        - `verbose` for per-step logging, `tqdm` for a progress bar
                       (falls back to verbose logging if tqdm is not installed)

6.  generation       - `return_metrics`, returning next_token_prob / entropy /
       metrics         top_k_gap / hidden_cos_sim, each as a (num_steps, batch)
                       tensor, all computed on the raw (un-filtered,
                       un-temperature-scaled) next-token distribution

7.  training         - `return_metrics` in forward, returning token-level accuracy
       metrics         and macro F1 (computed on non-ignored positions, under
                       no_grad, with static shapes - torch.compile friendly)

Ordering of the logit interventions at every generation step:

    1. network forward (+ contrastive decoding, if an amateur model is given)
    2. token_bias
    3. masked_tokens (masking always wins over bias)
    4. penalties (repetition -> presence -> frequency)
    5. filter_logits_fn (top_k / top_p / top_a / min_p / custom)
    6. temperature + multinomial sampling (or greedy argmax)

Generation metrics are always computed on the raw distribution of (1), i.e. before
token biasing, masking, penalties, filtering and temperature scaling, so that they
reflect what the model itself believes.

The module keeps working with torch.compile - both the wrapped network and the
whole wrapper can be compiled (tested with backend 'eager').
"""

from __future__ import annotations

import math
import time
import warnings
from math import ceil
from typing import Tuple, Callable

import torch
from torch import nn, tensor, Tensor, stack
from torch.nn import Module
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from einops import rearrange, repeat, pack, unpack

from torch_einops_utils import masked_mean, pad_at_dim, lens_to_mask, cross_entropy, tree_map_tensor

# optional dependency - only needed for `tqdm = True` during generation

try:
    from tqdm import tqdm as _tqdm
except (ImportError, ModuleNotFoundError):
    _tqdm = None

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def identity(t, *args, **kwargs):
    return t

def join(arr, delimiter = ', '):
    return delimiter.join(arr)

def cast_tuple(t, length = 1):
    return t if isinstance(t, tuple) else (t,) * length

def eval_decorator(fn):
    def inner(self, *args, **kwargs):
        was_training = self.training
        self.eval()
        out = fn(self, *args, **kwargs)
        self.train(was_training)
        return out
    return inner

# gumbel topk

def log(t, eps = 1e-20):
    return t.clamp(min = eps).log()

def gumbel_noise(t):
    return -log(-log(torch.rand_like(t)))

def gumbel_sample(logits, temperature = 1., eps = 1e-6):
    noise = gumbel_noise(logits)
    return ((logits / max(temperature, eps)) + noise).argmax(dim = -1)

# function for modifying all the cached key / values

def modify_cached_kv(cache, fn, modify_seq_cond = False):
    for inter in cache.attn_intermediates:
        if inter.layer_type == 'a':
            inter.cached_kv = [fn(t) for t in inter.cached_kv]

    if modify_seq_cond and exists(cache.seq_cond_caches):
        cache.seq_cond_caches = tree_map_tensor(fn, cache.seq_cond_caches)

# for variable lengthed prefixes

def pad_at_dim(t, pad: tuple[int, int], dim = -1, value = 0.):
    if pad == (0, 0):
        return t

    dims_from_right = (- dim - 1) if dim < 0 else (t.ndim - dim - 1)
    zeros = ((0, 0) * dims_from_right)
    return F.pad(t, (*zeros, *pad), value = value)

def align_right(t, lens, pad_id = 0):
    batch, seq_len, device, dtype = *t.shape[:2], t.device, t.dtype

    assert lens.ndim == 1 and lens.shape[0] == batch
    assert lens.amax() <= seq_len

    pad_lens = seq_len - lens
    max_pad_len = pad_lens.amax()

    batch_arange = torch.arange(batch, device = device, dtype = torch.long)[..., None]
    prompt_len_arange = torch.arange(seq_len, device = device, dtype = torch.long)

    t = pad_at_dim(t, (max_pad_len, 0), value = pad_id, dim = 1)
    offset = max_pad_len - pad_lens

    aligned = t[batch_arange, prompt_len_arange + offset[..., None], ...]
    return aligned

# nucleus

def top_p(logits, thres = 0.9):
    sorted_logits, sorted_indices = torch.sort(logits, descending = True)
    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim = -1), dim = -1)

    sorted_indices_to_remove = cum_probs > thres
    sorted_indices_to_remove = F.pad(sorted_indices_to_remove, (1, -1), value = False)

    sorted_logits[sorted_indices_to_remove] = float('-inf')
    return sorted_logits.scatter(-1, sorted_indices, sorted_logits)

# topk

def top_k(logits, frac_num_tokens = 0.1, k = None):
    num_tokens = logits.shape[-1]

    k = default(k, ceil(frac_num_tokens * num_tokens))
    k = min(k, num_tokens)

    val, ind = torch.topk(logits, k)
    probs = torch.full_like(logits, float('-inf'))
    probs.scatter_(-1, ind, val)
    return probs

# top_a

def top_a(logits, min_p_pow = 2.0, min_p_ratio = 0.02):
    probs = logits.softmax(dim = -1)
    max_probs = probs.amax(dim = -1, keepdim = True)
    limit = torch.pow(max_probs, min_p_pow) * min_p_ratio
    return torch.where(probs < limit, float('-inf'), logits)

# min_p
# https://arxiv.org/abs/2407.01082

def min_p(logits, min_p = 0.1):
    probs = logits.softmax(dim = -1)
    max_probs = probs.amax(dim = -1, keepdim = True)
    limit = min_p * max_probs
    return torch.where(probs < limit, float('-inf'), logits)

# filter logits functions dict[str -> Callable]

FILTER_LOGITS_FN = dict(
    top_p = top_p,
    top_k = top_k,
    top_a = top_a,
    min_p = min_p
)

# contrastive decoding function

def contrastive_decode_fn(
    expert_logits,
    amateur_logits,
    alpha = 0.1,
    beta = 0.5
):
    """
    Appendix A Algorithm 2
    https://arxiv.org/abs/2309.09117
    """

    cutoff = math.log(alpha) + expert_logits.amax(dim = -1, keepdim = True)
    diffs = (1 + beta) * expert_logits - beta * amateur_logits
    contrastive_decode_logits = diffs.masked_fill(expert_logits < cutoff, -torch.finfo(expert_logits.dtype).max)
    return contrastive_decode_logits

# new helper functions

def extract_final_hidden(intermediates) -> Tensor | None:
    """
    best effort extraction of the final hidden state of the last position, (batch, dim),
    from the `LayerIntermediates` (or similar) cache object returned by the network

    looked up, in order of preference:
        last_layer_hiddens - post final norm, after memory tokens are excised (x-transformers v2)
        last_hidden        - post final norm (x-transformers v2)
        hiddens            - list of per self-attention layer hiddens, take the last

    returns None if no hidden state could be retrieved
    """
    if not exists(intermediates):
        return None

    for attr in ('last_layer_hiddens', 'last_hidden'):
        hiddens = getattr(intermediates, attr, None)

        if exists(hiddens) and torch.is_tensor(hiddens):
            if hiddens.ndim == 3:
                return hiddens[:, -1]
            if hiddens.ndim == 2:
                return hiddens

    hiddens = getattr(intermediates, 'hiddens', None)

    if exists(hiddens):
        if isinstance(hiddens, (list, tuple)):
            if len(hiddens) == 0:
                return None
            hiddens = hiddens[-1]

        if torch.is_tensor(hiddens):
            if hiddens.ndim == 3:
                return hiddens[:, -1]
            if hiddens.ndim == 2:
                return hiddens

    return None

def calc_token_metrics(
    logits: Tensor,
    target: Tensor,
    ignore_index: int
) -> dict[str, Tensor]:
    """
    token-level accuracy and macro F1 for next-token prediction

    - logits  (batch, seq, num_classes)
    - target  (batch, seq)

    both metrics are computed only over positions where target != ignore_index.
    macro F1 averages the per-class F1 over classes that actually appear in the
    (non-ignored) targets. ignored positions are routed to a dummy class bucket
    (one past the last real class) that never has support, so all shapes remain
    static - this keeps the function torch.compile friendly.

    computed under no_grad - purely diagnostic, never affects gradients
    """
    with torch.no_grad():
        valid = target != ignore_index
        preds = logits.argmax(dim = -1)
        correct = (preds == target) & valid

        # accuracy over non-ignored positions
        # (clamped denominator so an all-ignored batch yields 0 rather than nan)

        accuracy = correct.sum() / valid.sum().clamp(min = 1)

        # confusion counts per class, via scatter - no data-dependent shapes

        num_classes = logits.shape[-1]
        dummy_index = num_classes

        safe_target = torch.where(valid, target, torch.full_like(target, dummy_index))

        correct_flat = correct.flatten().to(torch.float32)
        wrong_flat = (valid & ~correct).flatten().to(torch.float32)

        zeros = torch.zeros(num_classes + 1, device = logits.device, dtype = torch.float32)

        tp = zeros.scatter_add(0, safe_target.flatten(), correct_flat)
        fn = zeros.scatter_add(0, safe_target.flatten(), wrong_flat)
        fp = zeros.scatter_add(0, preds.flatten(), wrong_flat)

        support = tp + fn
        denom = (2. * tp + fp + fn).clamp(min = 1.)

        f1 = 2. * tp / denom

        has_support = support > 0
        macro_f1 = (f1 * has_support).sum() / has_support.sum().clamp(min = 1.)

    return dict(accuracy = accuracy, f1 = macro_f1)

# autoregressive wrapper class

class AutoregressiveWrapper(Module):
    def __init__(
        self,
        net,
        ignore_index = -100,
        pad_value = 0,
        mask_prob = 0.,
        mask_id: int | None = None,
        add_attn_z_loss = False,
        next_embed_loss_weight = 0.1,
        looped_loss_threshold_exit = 0.05,
        looped_loss_slope = 50,
        looped_exit_loss_weight = 1.
    ):
        super().__init__()
        self.pad_value = pad_value
        self.ignore_index = ignore_index

        self.net = net
        self.max_seq_len = net.max_seq_len

        # paper shows masking (MLM) in conjunction with autoregressive decoder-only training leads to big improvements https://arxiv.org/abs/2210.13432

        assert mask_prob < 1.
        self.mask_prob = mask_prob
        self.mask_id = mask_id

        # whether to add router z-loss

        self.add_attn_z_loss = add_attn_z_loss

        # whether to add a continuous loss

        self.add_continuous_pred_head = net.add_continuous_pred_head
        self.next_embed_loss_weight = next_embed_loss_weight

        # looped exit gate training

        self.looped_loss_threshold_exit = looped_loss_threshold_exit
        self.looped_loss_slope = looped_loss_slope
        self.looped_exit_loss_weight = looped_exit_loss_weight

    @torch.no_grad()
    @eval_decorator
    def beam_search(
        self,
        prompts,
        seq_len,
        beams = 4,
        return_beams_and_scores = False,
        eos_token = None,
        temperature = 1.,
        stochastic = False,
        prompt_lens: Tensor | None = None,
        filter_logits_fn: str | Callable = identity,
        restrict_to_max_seq_len = True,
        filter_kwargs: dict = dict(),
        cache_kv = True,
        **kwargs
    ):
        assert not exists(eos_token), 'eos token not supported yet'

        max_seq_len, greedy, device = self.max_seq_len, temperature == 0., prompts.device

        prompts, packed_shape = pack([prompts], '* n')

        batch, orig_seq_len = prompts.shape

        # handle filter logits fn given as string

        if isinstance(filter_logits_fn, str):
            assert filter_logits_fn in FILTER_LOGITS_FN, f"only {join(FILTER_LOGITS_FN.keys())} are available"

            filter_logits_fn = FILTER_LOGITS_FN[filter_logits_fn]

        # handle variable lengthed prompts (prefixes)

        seq_start_pos = None
        if exists(prompt_lens):
            prompts = align_right(prompts, prompt_lens, pad_id = self.pad_value)
            seq_start_pos = orig_seq_len - prompt_lens

        # output from which sampled tokens appended to

        out = prompts

        # kv caches

        cache = None

        should_cache = cache_kv and self.net.can_cache_kv

        # scores for the beams

        scores = torch.zeros((batch,), device = device)

        batch_arange = torch.arange(batch, device = device)

        # sampling up to seq_len

        for i in range(seq_len):
            is_first = i == 0

            x = out

            if restrict_to_max_seq_len:
                max_len_exceeded = out.shape[-1] > max_seq_len

                assert not (cache_kv and max_len_exceeded and not self.net.can_cache_kv_outside_max_seq_len), 'the network cannot use cached key values when decoding outside the max sequence length. most likely because you are using absolute positional embedding. you can switch to rotary embeddings to resolve this issue'

                x = x[:, -max_seq_len:]

                if exists(cache):
                    modify_cached_kv(cache, lambda t: t[..., -(max_seq_len - 1):, :])

            logits, new_cache = self.net(
                x,
                return_intermediates = True,
                cache = cache,
                seq_start_pos = seq_start_pos,
                **kwargs
            )

            if should_cache:
                cache = new_cache

            logits = logits[:, -1]

            # to add to the scores

            log_probs = logits.log_softmax(dim = -1)

            # maybe filter by top_k, top_p (nucleus) for stochastic beam search

            if stochastic and not greedy:
                logits = filter_logits_fn(logits, **filter_kwargs)
                logits = (logits / temperature) + gumbel_noise(logits)

            # (gumbel) topk

            samples = logits.topk(beams, dim = -1).indices

            # get the scores for keeping track of beams

            next_scores = log_probs.gather(-1, samples)

            # expand beam times

            scores = repeat(scores, 'b -> b beams', beams = beams)
            scores = scores + next_scores

            out = repeat(out, 'b ... -> (b beams) ...', beams = beams)
            samples = rearrange(samples, 'b beams -> (b beams) 1')

            if should_cache and is_first:
                modify_cached_kv(cache, lambda t: repeat(t, 'b ... -> (b beams) ...', beams = beams), modify_seq_cond = True)

            if exists(seq_start_pos) and is_first:
                seq_start_pos = repeat(seq_start_pos, 'b -> (b beams)', beams = beams)

            # concat sample

            out = torch.cat((out, samples), dim=-1)

            # sort by score and excise
            # excise out the beams

            scores = rearrange(scores, '(b prev_beams) next_beams -> b (prev_beams next_beams)', b = batch)
            curr_num_beams = scores.shape[-1]

            if curr_num_beams > beams:
                scores, sort_indices = scores.sort(dim = -1, descending = True)

                scores = scores[:, :beams]
                top_beams_indices = sort_indices[:, :beams]

                top_beams_indices = curr_num_beams * batch_arange[:, None] + top_beams_indices

                flattened_beam_indices = rearrange(top_beams_indices, 'b beams -> (b beams)')

                out = out[flattened_beam_indices]

                if should_cache:
                    parent_beam_indices = flattened_beam_indices // beams
                    modify_cached_kv(cache, lambda t: t[parent_beam_indices], modify_seq_cond = True)

            scores = rearrange(scores, 'b beams -> (b beams)')

            if not exists(eos_token):
                continue

            is_eos_tokens = (out == eos_token)

            if is_eos_tokens.any(dim = -1).all():
                break

        if exists(eos_token):
            # mask out everything after the eos tokens
            shifted_is_eos_tokens = F.pad(is_eos_tokens, (1, -1))
            mask = shifted_is_eos_tokens.float().cumsum(dim = -1) >= 1
            out = out.masked_fill(mask, self.pad_value)

        # select out the top beam

        out = rearrange(out, '(b beams) seq -> b beams seq', b = batch)

        out = out[..., orig_seq_len:]

        out, = unpack(out, packed_shape, '* beams n') # prompt may have no batch dimension

        if not return_beams_and_scores:
            return out[..., 0, :]

        scores = rearrange(scores, '(b beams) -> beams b', b = batch)
        out = rearrange(out, 'b beams n -> beams b n')

        return out, scores

    @torch.no_grad()
    @eval_decorator
    def generate(
        self,
        prompts: list[Tensor] | Tensor,
        seq_len,
        eos_token = None,
        temperature = 1.,
        prompt_lens: Tensor | None = None,
        filter_logits_fn: str | Callable = top_k,
        restrict_to_max_seq_len = True,
        amateur_model: Module | Tuple[Module] | None = None,
        filter_kwargs: dict = dict(),
        contrastive_decode_kwargs: dict | Tuple[dict] = dict(
            beta = 0.5,
            alpha = 0.1
        ),
        cache_kv = True,
        return_intermediates = False,
        # --- new opt-in features, all default to a no-op ---
        return_prime = False,
        token_bias: dict[int, float] | Tensor | None = None,
        masked_tokens: list[int] | Tensor | None = None,
        repetition_penalty: float = 1.,
        presence_penalty: float = 0.,
        frequency_penalty: float = 0.,
        verbose = False,
        tqdm = False,
        return_metrics = False,
        **kwargs
    ):
        """
        generation with opt-in extensions. using only the original arguments yields
        behavior identical to the original x-transformers autoregressive wrapper

        original arguments - prompts, seq_len, eos_token, temperature, prompt_lens,
        filter_logits_fn, restrict_to_max_seq_len, amateur_model, filter_kwargs,
        contrastive_decode_kwargs, cache_kv, return_intermediates, **kwargs

        new arguments

        - return_prime: bool - if True, return the prompt tokens (as processed, right
          aligned with padding if prompt_lens was used) followed by the generated
          tokens. default False returns only the generated tokens, as before

        - token_bias: dict {token_id: bias} | Tensor - additive logit biases applied
          every step after the network forward (and contrastive decoding), before
          penalties / filtering / temperature. a dict or a (vocab,) tensor is shared
          across the batch; a (batch, vocab) tensor allows per-sequence biases.
          biasing a token to float('-inf') effectively forbids it

        - masked_tokens: list[int] | Tensor - token ids that are never to be generated
          (logits set to -inf). applied after token_bias, so masking always wins.
          shared across the batch

        - repetition_penalty: float - ctrl paper penalty, default 1. (no penalty).
          for tokens already present in the sequence (prompt included): positive
          logits are divided by the penalty, negative logits multiplied by it.
          values > 1 discourage repetition, values < 1 encourage it. must be > 0
        - presence_penalty: float - openai style, subtracted once from the logits of
          tokens already present in the sequence (prompt included). default 0.
        - frequency_penalty: float - openai style, subtracted (count) times from the
          logits of repeated tokens. default 0.

        - verbose: bool - print per-step generation info to stdout
        - tqdm: bool - show a tqdm progress bar over the sampling steps. falls back
          to verbose logging with a warning if tqdm is not installed

        - return_metrics: bool - collect generation diagnostics (see below)

        ordering of the logit interventions at every step:

            1. network forward (+ contrastive decoding if amateur model given)
            2. token_bias
            3. masked_tokens
            4. penalties (repetition -> presence -> frequency)
            5. filter_logits_fn
            6. temperature + multinomial (or greedy argmax)

        --- METRICS ---

        every metric is stored as a list of 1-d tensors with shape (batch,). after
        the loop they are stacked into (num_steps, batch) tensors (float32). all
        metrics are computed on the *raw* next-token distribution - the logits as
        produced by the network (and contrastive decoding, if used), that is, before
        token biasing, masking, penalties, filtering and temperature scaling

          next_token_prob - P(sampled token) under the *raw* (un-filtered,
                            un-temperature-scaled) distribution. low values signal
                            the model is unsure about what it just emitted

          entropy         - shannon entropy (in nats) of the raw next-token
                            distribution. high entropy means the model is spreading
                            probability mass widely (drift / confusion)

          top_k_gap       - logit(top-1) - logit(top-2) of the raw distribution. a
                            small gap means the runner-up was nearly as likely as the
                            winner

          hidden_cos_sim  - cosine similarity between the current step's final hidden
                            state and the previous step's. a sharp drop indicates the
                            model's internal representation is shifting unexpectedly
                            (drift). the first step is 1 by definition, as there is no
                            previous step. None if the network intermediates do not
                            expose hidden states

        returns

            out                                  (default)
            (out, cache)                         if return_intermediates
            (out, metrics)                      if return_metrics
            (out, metrics, cache)               if both
        """
        max_seq_len, greedy = self.max_seq_len, temperature == 0.

        # handle prompts given as list of variable lengthed token ids

        if isinstance(prompts, list):
            assert len(prompts) > 0, 'prompts cannot be empty list'
            assert not exists(prompt_lens), '`prompt_len` will be auto derived if prompts are passed in as list of Tensors'

            prompt_lens = tensor([t.shape[0] for t in prompts], device = prompts[0].device)

            prompts = pad_sequence(prompts, batch_first = True)

        # pack maybe no batch

        prompts, ps = pack([prompts], '* n')

        b, t, device = *prompts.shape, prompts.device

        # handle filter logits fn given as string

        if isinstance(filter_logits_fn, str):
            assert filter_logits_fn in FILTER_LOGITS_FN, f"only {join(FILTER_LOGITS_FN.keys())} are available"

            filter_logits_fn = FILTER_LOGITS_FN[filter_logits_fn]

        # validate and prepare penalties

        assert repetition_penalty > 0., 'repetition_penalty must be greater than 0'

        use_penalties = (repetition_penalty != 1.) or (presence_penalty != 0.) or (frequency_penalty != 0.)

        # validate and prepare token bias
        # dict is converted lazily to a tensor on the first step, when the vocab size is known

        bias_ids = None
        bias_values = None
        token_bias_tensor = None

        if exists(token_bias):
            if isinstance(token_bias, dict):
                assert len(token_bias) > 0, 'token_bias dict cannot be empty'
                bias_ids = tensor([int(token_id) for token_id in token_bias.keys()], device = device, dtype = torch.long)
                bias_values = tensor([float(value) for value in token_bias.values()], device = device, dtype = torch.float32)
                assert not (bias_ids < 0).any(), 'token ids in token_bias must be non-negative'
            else:
                assert torch.is_tensor(token_bias), 'token_bias must either be a dict of {token_id: bias} or a tensor of shape (vocab,) or (batch, vocab)'
                assert token_bias.ndim in (1, 2), 'token_bias tensor must be of shape (vocab,) or (batch, vocab)'
                if token_bias.ndim == 2:
                    assert token_bias.shape[0] == b, f'per-batch token_bias must have batch size {b}, but was given {token_bias.shape[0]}'
                token_bias_tensor = token_bias.to(device)

        bias_ready = False

        # validate and prepare masked tokens

        mask_ids = None

        if exists(masked_tokens):
            if torch.is_tensor(masked_tokens):
                assert not masked_tokens.dtype.is_floating_point, 'masked_tokens tensor must contain integer token ids'
                mask_ids = masked_tokens.reshape(-1)
            elif isinstance(masked_tokens, (list, tuple, set)):
                mask_ids = tensor([int(token_id) for token_id in masked_tokens], dtype = torch.long)
            else:
                raise TypeError('masked_tokens must be a list / tuple / set or a tensor of token ids')

            if mask_ids.numel() == 0:
                mask_ids = None    # nothing to mask
            else:
                assert not (mask_ids < 0).any(), 'token ids in masked_tokens must be non-negative'
                mask_ids = mask_ids.to(device = device, dtype = torch.long)

        masked_tokens_tensor = None    # bool (vocab,) mask, built lazily on the first step

        mask_ready = False

        # verbosity and optional progress bar

        if tqdm and not exists(_tqdm):
            warnings.warn('tqdm is not installed - falling back to verbose logging. install it with `pip install tqdm` for a progress bar')
            tqdm, verbose = False, True

        if verbose:
            print(f'[autoregressive-wrapper] generating | steps {seq_len} | batch {b} | prompt len {t} | temperature {temperature} | greedy: {greedy} | filter: {getattr(filter_logits_fn, "__name__", "custom")}')

            if use_penalties:
                print(f'[autoregressive-wrapper] penalties | repetition {repetition_penalty} | presence {presence_penalty} | frequency {frequency_penalty}')

            if exists(token_bias):
                print(f'[autoregressive-wrapper] token bias | {"dict of " + str(len(token_bias)) + " entries" if isinstance(token_bias, dict) else "tensor"}')

            if exists(masked_tokens):
                print(f'[autoregressive-wrapper] masked tokens | {masked_tokens.numel() if torch.is_tensor(masked_tokens) else len(masked_tokens)}')

        steps = range(seq_len)

        if tqdm:
            steps = _tqdm(steps, total = seq_len, desc = 'generating', dynamic_ncols = True)

        # metrics containers
        # each metric is collected as a list of 1-d tensors of shape (batch,)
        # and stacked into (num_steps, batch) after the loop

        metrics = None

        if return_metrics:
            metrics = dict(
                next_token_prob = [],
                entropy = [],
                top_k_gap = [],
                hidden_cos_sim = []
            )

        track_hidden_cos_sim = return_metrics
        prev_hidden = None

        start_time = time.time() if verbose else None
        steps_taken = 0
        checked_viability = False

        # handle variable lengthed prompts (prefixes)

        seq_start_pos = None
        if exists(prompt_lens):
            prompts = align_right(prompts, prompt_lens, pad_id = self.pad_value)
            seq_start_pos = t - prompt_lens

        # output from which sampled tokens appended to

        out = prompts

        # kv caches

        cache = None

        # maybe looped

        if self.net.looped:
            kwargs.update(looped_inference = True)

        # if doing contrastive decoding, turn off filter automatically

        if exists(amateur_model):
            amateur_model = cast_tuple(amateur_model)
            contrastive_decode_kwargs = cast_tuple(contrastive_decode_kwargs)

            assert len(amateur_model) == len(contrastive_decode_kwargs)

            amateur_caches = [None] * len(amateur_model)
            filter_logits_fn = identity

            amateur_model = tuple(module.net if isinstance(module, AutoregressiveWrapper) else module for module in amateur_model)

            for module in amateur_model:
                module.eval()

        # sampling up to seq_len

        for i in steps:

            x = out

            if restrict_to_max_seq_len:
                max_len_exceeded = out.shape[-1] > max_seq_len

                assert not (cache_kv and max_len_exceeded and not self.net.can_cache_kv_outside_max_seq_len), 'the network cannot use cached key values when decoding outside the max sequence length. most likely because you are using absolute positional embedding. you can switch to rotary embeddings to resolve this issue'

                x = out[:, -max_seq_len:]

                if exists(cache):
                    for inter in cache.attn_intermediates:
                        if inter.layer_type == 'a':
                            inter.cached_kv = [t[..., -(max_seq_len - 1):, :] for t in inter.cached_kv]

            logits, new_cache = self.net(
                x,
                return_intermediates = True,
                cache = cache,
                seq_start_pos = seq_start_pos,
                **kwargs
            )

            if cache_kv and self.net.can_cache_kv:
                cache = new_cache

            logits = logits[:, -1]

            # handle contrastive decoding, Li et al.
            # https://arxiv.org/abs/2210.15097

            if exists(amateur_model):
                for i_, (amateur, amateur_cache, amateur_contrastive_decode_kwargs) in enumerate(zip(amateur_model, amateur_caches, contrastive_decode_kwargs)):
                    amateur_logits, next_amateur_cache = amateur(
                        x,
                        return_intermediates = True,
                        cache = amateur_cache,
                        seq_start_pos = seq_start_pos,
                        **kwargs
                    )

                    amateur_logits = amateur_logits[:, -1]

                    assert amateur_logits.shape == logits.shape, 'logits dimension are not the same between amateur and expert model'
                    logits = contrastive_decode_fn(logits, amateur_logits, **amateur_contrastive_decode_kwargs)

                    if cache_kv and amateur.can_cache_kv:
                        amateur_caches[i_] = next_amateur_cache

            # snapshot the raw logits and final hidden state for the metrics
            # taken after contrastive decoding, but before any of the interventions
            # below - all subsequent operations are out-of-place, so the snapshot stays intact

            if return_metrics:
                raw_logits = logits

                if track_hidden_cos_sim:
                    hidden = extract_final_hidden(new_cache)

                    if not exists(hidden):
                        warnings.warn('unable to extract the final hidden state from the network intermediates - `hidden_cos_sim` metric will be returned as None')
                        track_hidden_cos_sim = False
                        metrics['hidden_cos_sim'] = None
                    else:
                        if exists(prev_hidden):
                            cos_sim = F.cosine_similarity(hidden.float(), prev_hidden.float(), dim = -1)
                        else:
                            cos_sim = torch.ones(hidden.shape[0], device = hidden.device, dtype = torch.float32)

                        metrics['hidden_cos_sim'].append(cos_sim)
                        prev_hidden = hidden

            # token bias
            # dict or (vocab,) tensor is shared across the batch, (batch, vocab) is per sequence

            if exists(token_bias) and not bias_ready:
                vocab_size = logits.shape[-1]

                if exists(bias_ids):
                    assert bias_ids.amax() < vocab_size, f'token ids in token_bias must be smaller than the vocab size of {vocab_size}'
                    token_bias_tensor = torch.zeros(vocab_size, device = device, dtype = logits.dtype)
                    token_bias_tensor[bias_ids] = bias_values.to(dtype = logits.dtype)
                else:
                    assert token_bias_tensor.shape[-1] == vocab_size, f'token_bias tensor must have vocab size of {vocab_size}'
                    token_bias_tensor = token_bias_tensor.to(dtype = logits.dtype)

                bias_ready = True

            if bias_ready:
                logits = logits + token_bias_tensor

            # masked tokens
            # applied after the bias so that a biased token can never be revived

            if exists(mask_ids) and not mask_ready:
                vocab_size = logits.shape[-1]
                assert mask_ids.amax() < vocab_size, f'token ids in masked_tokens must be smaller than the vocab size of {vocab_size}'

                masked_tokens_tensor = torch.zeros(vocab_size, dtype = torch.bool, device = device)
                masked_tokens_tensor[mask_ids] = True

                mask_ready = True

            if mask_ready:
                logits = logits.masked_fill(masked_tokens_tensor, float('-inf'))

            # on the first step, make sure the bias / masking has not removed every token

            if (bias_ready or mask_ready) and not checked_viability:
                assert not torch.isneginf(logits).all(dim = -1).any(), 'all tokens have been biased / masked out for at least one sequence - at least one token must remain available for sampling'
                checked_viability = True

            # penalties, taken over the full sequence so far (prompt included)
            # repetition penalty (ctrl paper) -> presence penalty (openai) -> frequency penalty (openai)

            if use_penalties:
                counts = torch.zeros((b, logits.shape[-1]), device = logits.device, dtype = logits.dtype)
                counts.scatter_add_(1, out, torch.ones_like(out, dtype = logits.dtype))

                present = counts > 0

                if repetition_penalty != 1.:
                    logits = torch.where(
                        present & (logits > 0),
                        logits / repetition_penalty,
                        torch.where(present, logits * repetition_penalty, logits)
                    )

                if presence_penalty != 0.:
                    logits = logits - presence_penalty * present.to(logits.dtype)

                if frequency_penalty != 0.:
                    logits = logits - frequency_penalty * counts

            # filter by top_k, top_p (nucleus), top_a, or custom

            if greedy:
                sample = logits.argmax(dim = -1, keepdim = True)
            else:
                filtered_logits = filter_logits_fn(logits, **filter_kwargs)
                probs = F.softmax(filtered_logits / temperature, dim=-1)
                sample = torch.multinomial(probs, 1)

            # metrics on the raw (un-filtered, un-temperature-scaled) distribution

            if return_metrics:
                raw_logits32 = raw_logits.float()

                raw_probs = raw_logits32.softmax(dim = -1)

                next_token_prob = raw_probs.gather(-1, sample).squeeze(-1)
                entropy = torch.logsumexp(raw_logits32, dim = -1) - (raw_probs * raw_logits32).sum(dim = -1)

                top2 = raw_logits32.topk(min(2, raw_logits32.shape[-1]), dim = -1).values

                if top2.shape[-1] == 2:
                    top_k_gap = top2[:, 0] - top2[:, 1]
                else:
                    top_k_gap = torch.zeros_like(next_token_prob)

                metrics['next_token_prob'].append(next_token_prob)
                metrics['entropy'].append(entropy)
                metrics['top_k_gap'].append(top_k_gap)

            # verbose logging

            if verbose:
                shown = sample.flatten()[:8].tolist()

                msg = f'[autoregressive-wrapper] step {i + 1} / {seq_len} | sampled {shown}' + (' ...' if b > 8 else '')

                if return_metrics:
                    msg += f' | mean next-token prob {next_token_prob.mean():.3f} | mean entropy {entropy.mean():.3f} | mean top-k gap {top_k_gap.mean():.3f}'

                print(msg)

            # concat sample

            out = torch.cat((out, sample), dim=-1)
            steps_taken += 1

            if not exists(eos_token):
                continue

            is_eos_tokens = (out == eos_token)

            if is_eos_tokens.any(dim = -1).all():
                break

        if exists(eos_token):
            # mask out everything after the eos tokens
            shifted_is_eos_tokens = F.pad(is_eos_tokens, (1, -1))
            mask = shifted_is_eos_tokens.float().cumsum(dim = -1) >= 1
            out = out.masked_fill(mask, self.pad_value)

        # account for prompt

        if not return_prime:
            out = out[:, t:]

        out, = unpack(out, ps, '* n')

        # finalize metrics into (num_steps, batch) tensors

        if return_metrics:
            finalized_metrics = {}

            for metric_name, values in metrics.items():
                if values is None:
                    finalized_metrics[metric_name] = None
                elif len(values) == 0:
                    finalized_metrics[metric_name] = torch.empty((0, b), device = device, dtype = torch.float32)
                else:
                    finalized_metrics[metric_name] = stack(values)

            metrics = finalized_metrics

        # final verbose summary

        if verbose:
            elapsed = time.time() - start_time
            tokens_per_sec = (steps_taken * b / elapsed) if (steps_taken > 0 and elapsed > 0) else 0.
            print(f'[autoregressive-wrapper] finished | {steps_taken} step(s) | {elapsed:.2f}s | {tokens_per_sec:.1f} tokens/s')

        # returns

        if return_metrics and return_intermediates:
            return out, metrics, cache

        if return_metrics:
            return out, metrics

        if return_intermediates:
            return out, cache

        return out

    def forward(
        self,
        x,
        return_outputs = False,
        prepend_embeds = None,
        lens = None,
        return_metrics = False,
        **kwargs
    ):
        """
        training forward - cross entropy loss (identical to the original when
        return_metrics is not set)

        new argument

        - return_metrics: bool - additionally return token-level accuracy and macro
          F1 (over classes present in the non-ignored targets), computed under
          no_grad on the final logits. for looped transformers, the metrics are
          computed on the final loop's logits

        returns

            loss                                     (default)
            (loss, (logits, cache))                  if return_outputs
            (loss, metrics)                          if return_metrics
            (loss, metrics, (logits, cache))         if both
        """
        seq, ignore_index, add_attn_z_loss, add_next_embed_loss = x.shape[1], self.ignore_index, self.add_attn_z_loss, self.add_continuous_pred_head

        # if lens for sequences passed in, set padding to `ignore_index`

        if exists(lens):
            mask = lens_to_mask(lens, seq)
            x = x.masked_fill(~mask, ignore_index)

        # split for next token prediction

        inp, target = x, x[:, 1:]
        inp = torch.where(inp == ignore_index, self.pad_value, inp)

        if self.training and self.mask_prob > 0.:
            rand = torch.randn(inp.shape, device = x.device)
            rand[:, 0] = -torch.finfo(rand.dtype).max # first token should not be masked out
            num_mask = min(int(seq * self.mask_prob), seq - 1)
            indices = rand.topk(num_mask, dim = -1).indices
            mask = ~torch.zeros_like(inp).scatter(1, indices, 1.).bool()
            kwargs.update(self_attn_kv_mask = mask)

            if exists(self.mask_id):
                inp = inp.masked_fill(~mask, self.mask_id)

        out, cache = self.net(
            inp,
            return_intermediates = True,
            return_attn_z_loss = add_attn_z_loss,
            return_next_embed_pred = add_next_embed_loss,
            prepend_embeds = prepend_embeds,
            looped_pred_all_logits = True,
            **kwargs
        )

        # destruct differently if doing continuous pred

        if add_next_embed_loss:
            logits, (next_embed_pred, init_embeds) = out
        else:
            logits = out

        # if there are prepended embeds, excise it out

        if exists(prepend_embeds):
            prepend_len = prepend_embeds.shape[1]
            logits = logits[:, prepend_len:]

        # take all tokens but the last

        logits = logits[:, :-1]

        # optional token-level accuracy and macro F1 metrics
        # computed on the aligned logits and targets, does not touch gradients

        if return_metrics:
            metrics = calc_token_metrics(logits = logits, target = target, ignore_index = ignore_index)

        # loss function

        loss_fn = cross_entropy if not self.net.output_is_log_prob else F.nll_loss

        # losses - if looped

        if self.net.looped:
            exit_logits = stack(cache.exit_logits, dim = 1)
            pred_logits = stack(cache.all_pred_logits, dim = 1)

            exit_logits = exit_logits[..., :-1, :]
            pred_logits = pred_logits[..., :-1, :]

            exit_logits = rearrange(exit_logits, '... 1 -> ...')

            targets = repeat(target, 'b n -> b l n', l = exit_logits.shape[1])
            expanded_targets, packed_shape = pack([targets], '*')

            # losses across loops

            losses = loss_fn(
                rearrange(pred_logits, '... l -> (...) l'),
                expanded_targets,
                ignore_index = ignore_index,
                reduction = 'none'
            )

            losses, = unpack(losses, packed_shape, '*')

            # the exit loss

            with torch.no_grad():
                loss_change_per_loop = losses[:, 1:] - losses[:, :-1]

                exit_target = torch.sigmoid(self.looped_loss_slope * (loss_change_per_loop + self.looped_loss_threshold_exit))

            exit_loss = F.binary_cross_entropy_with_logits(
                exit_logits[:, :-1],
                exit_target.detach(),
                reduction = 'none'
            )

            exit_loss_mask = (targets[:, 1:] != ignore_index)

            exit_loss = exit_loss[exit_loss_mask].mean()

            # exit probs for weighting the loss

            with torch.no_grad():
                step_exit_logprobs = F.logsigmoid(exit_logits)
                continue_logprobs = F.logsigmoid(-exit_logits)

                cum_continue_logprobs = pad_at_dim(continue_logprobs, (1, -1), value = 0., dim = 1).cumsum(dim = 1)
                step_exit_logprobs = pad_at_dim(step_exit_logprobs[:, :-1], (0, 1), value = 0., dim = 1) # last step always exit

                exit_probs = (step_exit_logprobs + cum_continue_logprobs).exp()

            # weighted losses

            ignore_mask = targets != ignore_index

            losses = losses * exit_probs.detach()

            loss = masked_mean(losses, ignore_mask)

            # total loss

            loss = (
                loss +
                exit_loss * self.looped_exit_loss_weight
            )

        else:
            # regular cross entropy loss

            loss = loss_fn(
                rearrange(logits, 'b n c -> b c n'),
                target,
                ignore_index = ignore_index
            )

        if add_attn_z_loss:
            loss = loss + cache.attn_z_loss

        if add_next_embed_loss:
            mask = target != ignore_index
            embed_pred = next_embed_pred[:, :-1]
            cont_targets = init_embeds[:, 1:].detach()

            cont_loss = F.l1_loss(embed_pred, cont_targets, reduction = 'none')
            cont_loss = cont_loss[mask].mean()

            loss = loss + cont_loss * self.next_embed_loss_weight

        # returns

        if return_metrics and return_outputs:
            return loss, metrics, (logits, cache)

        if return_metrics:
            return loss, metrics

        if not return_outputs:
            return loss

        return loss, (logits, cache)
