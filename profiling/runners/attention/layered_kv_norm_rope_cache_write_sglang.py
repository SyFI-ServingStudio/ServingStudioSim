"""SGLang's norm, RoPE and FP8 store of a latent KV (``layered_kv_norm_rope_cache_write``,
backend ``sglang_jit``).

``fused_k_norm_rope_flashmla`` (``kernels/ops/attention/dsv4/norm_rope.py``), called for every
layer's sliding window by ``set_swa_key_buffer_radix_fused_norm_rope``
(``srt/mem_cache/deepseek_v4_memory_pool.py``). MLA keeps one latent for K and V: 448 FP8
elements with a scale per 64, then 64 rotated BF16 ones.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.attention.paged_sparse_mla_reference import cache_values, round_query
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import (
    expect_close,
    generator,
    positive_ints,
    profile_call,
    rms_normalize,
    rope_table,
    rotate_tail,
)

_BACKEND = "layered_kv_norm_rope_cache_write:sglang_jit"
HEAD_DIM = 512
ROPE_DIM = 64
_EPS = 1e-6


def profile_layered_kv_norm_rope_cache_write_sglang_jit(
    num_tokens: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    input_dtype: DType | str,
    kv_dtype: DType | str,
    rope_dim: int | None = None,
) -> ComputeMetrics:
    positive_ints(_BACKEND, num_tokens=num_tokens, page_size=page_size)
    shape = (num_layers, num_kv_heads, head_dim, rope_dim)
    if shape != (1, 1, HEAD_DIM, ROPE_DIM):
        raise ProfilerNotImplemented(
            f"{_BACKEND} writes one 512-wide latent with RoPE 64, not {shape}"
        )
    if page_size & (page_size - 1):
        raise ValueError(f"{_BACKEND}: page_size must be a power of two, got {page_size}")
    dtypes = (DType.from_value(input_dtype), DType.from_value(kv_dtype))
    if dtypes != (DType.BF16, DType.FP8_E4M3):
        raise ProfilerNotImplemented(f"{_BACKEND} writes fp8_e4m3 from bf16, not {dtypes}")

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.attention.dsv4.norm_rope import fused_k_norm_rope_flashmla

        g = generator(torch)
        kv = torch.randn(num_tokens, HEAD_DIM, device="cuda", generator=g).bfloat16()
        weight = (torch.rand(HEAD_DIM, device="cuda", generator=g) + 0.5).bfloat16()
        positions = torch.arange(num_tokens, device="cuda")
        slots = (page_size + positions).to(torch.int32)
        freqs = rope_table(torch, num_tokens, ROPE_DIM)
        layout = KVLayout.V4
        pages = 1 + -(-num_tokens // page_size)
        cache = torch.zeros(pages, layout.page_bytes(page_size), dtype=torch.uint8, device="cuda")

        def call() -> None:
            fused_k_norm_rope_flashmla(
                kv, weight, _EPS, freqs, positions, slots, cache, page_size, layout=layout
            )

        call()
        # The V4 store quantizes the fp32 norm; only the V4.1 layouts round it to bf16 first.
        want = rotate_tail(torch, rms_normalize(torch, kv, weight, _EPS), freqs)
        values, tail = cache_values(torch, cache, slots, page_size)
        expect_close(_BACKEND, "the FP8 part", values, round_query(torch, want[:, :-ROPE_DIM]))
        expect_close(_BACKEND, "the RoPE part", tail, want[:, -ROPE_DIM:])
        return call, num_tokens * (2 * HEAD_DIM + layout.bytes_per_token)

    return profile_call(_BACKEND, prepare)


__all__ = ["profile_layered_kv_norm_rope_cache_write_sglang_jit"]
