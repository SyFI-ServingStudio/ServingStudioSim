"""Torch reference of the FP8 paged sparse MLA that FlashInfer runs on SM12x.

FlashInfer's kernels do not compute the plain attention formula. They use the
FP8 matrix unit for the non-rotary part of each key, so they round two more
tensors to FP8 E4M3 than the cache already holds
(``flashinfer/attention/sparse_mla_sm120``):

- the attention weights, always: per 64 keys, query head and 64-wide group of
  the value, ``weight * value_scale`` is divided by its largest entry / 448 and
  rounded (``kernels/fp8_decode/decode.cuh``, "Stage 3 NoPE FP8";
  ``kernels/fp8_prefill/prefill_mg.cuh``, "XV nope MMA");
- the query, in the split-K decode kernel only: per 64-wide group, with a
  power-of-two scale (``compute/q_stage.cuh:quantize_q_to_smem``). The prefill
  kernels SGLang reaches read it as BF16 (``QkComputeMode::BF16``).

A reference without these steps differs from the decode kernel by about 3% and
from the prefill kernel by about 2% on random inputs. With them, what is left is
the BF16 rounding of partial sums.
"""

from __future__ import annotations

from typing import Any

NOPE_DIM = 448
ROPE_DIM = 64
GROUP = 64  # elements that share one scale, in the query and in the cache
CHUNK_KEYS = 64  # keys whose rounded weights share one scale
ROW_BYTES = 584  # 448 fp8 + 64 bf16 + 7 scales + 1 pad
_DATA_BYTES = NOPE_DIM + 2 * ROPE_DIM
_SCALE_BYTES = 8
_FP8_MAX = 448.0


def round_fp8(torch: Any, x: Any) -> Any:
    return x.clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).to(torch.float32)


def read_cache_rows(torch: Any, cache: Any, slots: Any, page_size: int) -> tuple[Any, Any, Any]:
    """``(codes [..., 448], scales [..., 7], rope [..., 64])`` of the V4-layout
    rows at ``slots``; ``cache`` is ``[pages, page_bytes]`` uint8. The value of a
    non-rotary element is ``code * scale``."""

    page, row = slots.long() // page_size, slots.long() % page_size

    def take(start: Any, count: int) -> Any:
        offsets = start.unsqueeze(-1) + torch.arange(count, device=slots.device)
        return cache[page.unsqueeze(-1), offsets].contiguous()

    codes = take(row * _DATA_BYTES, NOPE_DIM).view(torch.float8_e4m3fn).float()
    rope = take(row * _DATA_BYTES + NOPE_DIM, 2 * ROPE_DIM).view(torch.bfloat16).float()
    exponents = take(page_size * _DATA_BYTES + row * _SCALE_BYTES, NOPE_DIM // GROUP)
    return codes, torch.exp2(exponents.float() - 127.0), rope


def cache_values(torch: Any, cache: Any, slots: Any, page_size: int) -> tuple[Any, Any]:
    """``(values [..., 448], rope [..., 64])`` of the same rows, dequantized."""

    codes, scales, rope = read_cache_rows(torch, cache, slots, page_size)
    groups = codes.unflatten(-1, (NOPE_DIM // GROUP, GROUP))
    return (groups * scales.unsqueeze(-1)).flatten(-2), rope


def round_query(torch: Any, q_nope: Any) -> Any:
    """The decode kernel's FP8 query, dequantized."""

    groups = q_nope.float().unflatten(-1, (NOPE_DIM // GROUP, GROUP))
    scale = groups.abs().amax(-1, keepdim=True).clamp(min=1e-4) / _FP8_MAX
    scale = torch.exp2(torch.ceil(torch.log2(scale)))
    return (round_fp8(torch, groups / scale) * scale).flatten(-2)


def attention(
    torch: Any,
    q: Any,
    codes: Any,
    scales: Any,
    rope: Any,
    valid: Any,
    sink: Any,
    softmax_scale: float,
    *,
    fp8_query: bool,
    fp8_weights: bool = True,
) -> Any:
    """``q [rows, heads, 512]`` over ``[rows, keys, ...]`` cache rows; ``valid
    [rows, keys]``; ``sink [heads]`` is one more logit whose value is zero.
    Returns BF16 ``[rows, heads, 512]``."""

    if codes.shape[1] % CHUNK_KEYS:
        raise ValueError(f"the key count must be a multiple of {CHUNK_KEYS}")
    q_nope, q_rope = q[..., :NOPE_DIM].float(), q[..., NOPE_DIM:].float()
    if fp8_query:
        q_nope = round_query(torch, q_nope)
    group_codes = codes.unflatten(-1, (NOPE_DIM // GROUP, GROUP))  # [r, k, g, 64]
    values = group_codes * scales.unsqueeze(-1)
    scores = torch.einsum("rhd,rkd->rhk", q_nope, values.flatten(-2))
    scores += torch.einsum("rhd,rkd->rhk", q_rope, rope)
    scores = (scores * softmax_scale).masked_fill(~valid.unsqueeze(1), float("-inf"))
    logits = torch.cat([scores, sink.float().view(1, -1, 1).expand(len(q), -1, 1)], dim=-1)
    weights = logits.softmax(-1)[..., :-1]

    # The weight of a key times the scale of each of its value groups.
    folded = weights.unsqueeze(-1) * scales.unsqueeze(1)  # [r, h, k, g]
    if fp8_weights:
        chunks = folded.unflatten(2, (-1, CHUNK_KEYS))
        step = chunks.amax(3, keepdim=True).clamp(min=1e-30) / _FP8_MAX
        folded = (round_fp8(torch, chunks / step) * step).flatten(2, 3)
    nope = torch.einsum("rhkg,rkgd->rhgd", folded, group_codes).flatten(-2)
    out_rope = torch.einsum("rhk,rkd->rhd", weights, rope)
    return torch.cat([nope, out_rope], dim=-1).to(torch.bfloat16)


__all__ = ["attention", "cache_values", "read_cache_rows", "round_query"]
