"""SGLang's norm, RoPE, FP4 packing and store of index keys (``dsa_index_cache_append``,
backend ``sglang_norm_rope_fp4_store``).

``index_k_norm_rope_pack_store`` (``kernels/ops/attention/dsv4/fp4_indexer_rope.py``), called by
``_low_ratio_compress_fused`` with one row per token. A compressed page keeps
``256 / ratio`` keys, so ``block_size`` says the ratio. At ratio 2 the engine passes slot -1 for
the first row of each pair, whose key does not exist yet; that row runs and stores nothing.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import (
    generator,
    positive_ints,
    profile_call,
    rms_normalize,
    rope_table,
)

_BACKEND = "dsa_index_cache_append:sglang_norm_rope_fp4_store"
INDEX_DIM = 128
ROPE_DIM = 64
PAGE_TOKENS = 256
_EPS = 1e-6
# (elements per scale, input, cache, scales, page layout) of the one row the store writes.
_FORMAT = (32, DType.BF16, DType.MXFP4_E2M1, "ue8m0", "page_planar_fp4_ue8m0_scale")


def profile_dsa_index_cache_append_sglang_norm_rope_fp4_store(
    num_tokens: int,
    index_dim: int,
    block_size: int,
    quant_block_size: int,
    input_dtype: DType | str,
    cache_dtype: DType | str,
    scale_format: str,
    cache_format: str,
) -> ComputeMetrics:
    positive_ints(_BACKEND, num_tokens=num_tokens, block_size=block_size)
    given = (
        quant_block_size,
        DType.from_value(input_dtype),
        DType.from_value(cache_dtype),
        scale_format,
        cache_format,
    )
    if index_dim != INDEX_DIM or given != _FORMAT:
        raise ProfilerNotImplemented(f"{_BACKEND} has no cache row for {index_dim} and {given}")
    if block_size not in (PAGE_TOKENS, PAGE_TOKENS // 2):
        raise ProfilerNotImplemented(
            f"{_BACKEND}: pages of {block_size} keys are neither ratio 1 nor 2"
        )
    ratio = PAGE_TOKENS // block_size

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import index_k_norm_rope_pack_store
        from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import rope_tail_fake_quant_fp4
        from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import store_fp4_index_k_cache

        g = generator(torch)
        keys = torch.randn(num_tokens, INDEX_DIM, device="cuda", generator=g).bfloat16()
        weight = (torch.rand(INDEX_DIM, device="cuda", generator=g) + 0.5).bfloat16()
        positions = torch.arange(num_tokens, device="cuda")
        table = rope_table(torch, num_tokens, ROPE_DIM)
        freqs = torch.view_as_real(table).flatten(-2).contiguous()
        stores = positions % ratio == ratio - 1
        # Slot 0 is the engine's dummy, so the first page stays free.
        slots = torch.where(stores, block_size + positions // ratio, -1)
        pages = 1 + -(-num_tokens // PAGE_TOKENS)
        row_bytes = INDEX_DIM // 2 + INDEX_DIM // 32
        cache = torch.zeros(pages, block_size * row_bytes, dtype=torch.uint8, device="cuda")

        def call() -> None:
            index_k_norm_rope_pack_store(
                keys, weight, _EPS, freqs, positions, slots, cache, ratio=ratio
            )

        call()
        # The engine's own unfused steps: a torch norm, its rounding RoPE, its store.
        want = torch.zeros_like(cache)
        if bool(stores.any()):
            normed = rms_normalize(torch, keys[stores], weight, _EPS).bfloat16()
            turned = rope_tail_fake_quant_fp4(
                normed, table, ROPE_DIM, positions=positions[stores] - (ratio - 1)
            )
            store_fp4_index_k_cache(turned, want, slots[stores], page_size=block_size, rne=True)
        # Fused and separate norms may round the last bit of a value apart.
        different = int((cache != want).sum())
        if different > 1e-3 * int(stores.sum()) * row_bytes:
            raise KernelLaunchFailed(
                f"{_BACKEND}: {different} cache bytes differ from the separate steps"
            )
        return call, num_tokens * 2 * INDEX_DIM + int(stores.sum()) * row_bytes

    return profile_call(_BACKEND, prepare)


__all__ = ["profile_dsa_index_cache_append_sglang_norm_rope_fp4_store"]
