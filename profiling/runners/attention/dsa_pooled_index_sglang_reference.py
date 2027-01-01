"""PyTorch meaning of SGLang's pooled-key indexer kernels (``dsa_pooled_index_sglang``).

Written from the operation: explicit softmax, Sylvester Hadamard matrix, FP32 throughout
except where the operation rounds to BF16 or FP8.
"""

from __future__ import annotations

from typing import Any

from profiling.runners.sglang_call import rms_normalize

_PAGE = 64
_DIM = 128
_FP8_MAX = 448.0


def dequantized_keys(torch: Any, cache: Any, slots: Any) -> Any:
    """FP32 keys at ``slots [n]`` of a cache ``[pages, 64 * 132]``: the keys, then their scales."""
    page, row = slots // _PAGE, slots % _PAGE
    keys = cache[page][:, : _PAGE * _DIM].view(-1, _PAGE, _DIM)
    scales = cache[page][:, _PAGE * _DIM :].contiguous().view(torch.float32)
    at = torch.arange(len(slots), device=slots.device)
    return keys[at, row].contiguous().view(torch.float8_e4m3fn).float() * scales[at, row, None]


def pooled_logits(torch: Any, q: Any, w: Any, cache: Any, pages: Any, keys: int) -> Any:
    """Scores of one row, ``q [H, 128]`` and ``w [H]``, over its first ``keys`` pooled keys."""
    scores = []
    for first in range(0, keys, 16384):
        tokens = torch.arange(first, min(first + 16384, keys), device=q.device) * 4
        slots = pages[tokens // _PAGE].long() * _PAGE + tokens % _PAGE
        dots = q.float() @ dequantized_keys(torch, cache, slots).T
        scores.append((dots.clamp_min(0) * w[:, None]).sum(0))
    return torch.cat(scores)


def rotate_and_quantize(torch: Any, x: Any, positions: Any, inv_freq: Any) -> tuple[Any, Any]:
    """``x [n, 128]`` FP32: RoPE on the last 64 elements, Hadamard, FP8 with one power of two.

    Returns the FP8 values as FP32 and the scales ``[n]``. The rotated pairs come out
    de-interleaved: all even elements, then all odd ones."""
    from profiling.runners.attention.dsa_pooled_index_cache_update_reference import hadamard_matrix

    even, odd = x[:, 64::2], x[:, 65::2]
    angle = positions.float()[:, None] * inv_freq
    turned = [even * angle.cos() - odd * angle.sin(), odd * angle.cos() + even * angle.sin()]
    x = torch.cat([x[:, :64], torch.cat(turned, dim=1).bfloat16().float()], dim=1)
    x = x @ hadamard_matrix(_DIM, device=x.device)
    largest = x.abs().amax(dim=1).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(largest / _FP8_MAX)))
    values = (x / scale[:, None]).clamp(-_FP8_MAX, _FP8_MAX)
    return values.to(torch.float8_e4m3fn).float(), scale


def pool_keys(
    torch: Any,
    raw: Any,
    first: Any,
    *,
    wv_t: Any,
    wg_t: Any,
    ape: Any,
    key_norm: Any,
    inv_freq: Any,
    eps: float,
) -> Any:
    """One FP32 key per group of ``raw [G, 4, 128]``, whose first tokens are at ``first [G]``."""
    raw = raw.float()
    share = torch.softmax(raw @ wg_t + ape, dim=1)
    pooled = rms_normalize(torch, ((raw @ wv_t) * share).sum(1), key_norm, eps)
    values, scale = rotate_and_quantize(torch, pooled.bfloat16().float(), first, inv_freq)
    return values * scale[:, None]


__all__ = [
    "dequantized_keys",
    "pool_keys",
    "pooled_logits",
    "rms_normalize",
    "rotate_and_quantize",
]
