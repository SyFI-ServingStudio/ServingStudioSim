"""SGLang's compress, normalize, rotate and store at ratios 1 and 2 (``kv_compress_store``).

``_low_ratio_compress_fused`` (``srt/layers/attention/deepseek_v4_backend.py``) calls, from
``kernels/ops/attention/dsv4/low_ratio_compress.py``:

- ratio 1, every phase: ``c1_decode_norm_rope_store``. The BF16 projection is the latent, so
  there is no pool and no saved state;
- ratio 2, ``sglang_decode``: ``c2_decode_norm_rope_store`` with ``draft_len`` rows per request.
  A row at an odd position pools with the row before it; an even one is saved to the ring;
- ratio 2, ``sglang_prefill``: ``c2_prefill_norm_rope_store``, which pools the whole chunk and
  then saves each request's last rows to the ring in a second launch.

The stored row is rounded to 4-bit values first and then to the cache's FP8, as the engine does.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.attention.paged_sparse_mla_reference import cache_values, round_query
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import (
    expect_close,
    generator,
    profile_call,
    rms_normalize,
    rope_table,
    rotate_tail,
)

HEAD_DIM = 512
ROPE_DIM = 64
#: Rows of a request's ring of saved pairs: ``get_compress_state_ring_size(2, drafts)`` for 7 to
#: 14 draft tokens (``srt/mem_cache/deepseek_v4_memory_pool.py``). The prefill call saves as many.
PAIR_RING = 16
_STORAGE = ("fp8_ds_mla", "block_segregated_data_then_scales", "ue8m0")


def _rows_per_request(backend: str, positions: tuple[int, ...], requests: tuple[int, ...]) -> int:
    """Rows of each request: consecutive positions from 0, whole requests one after another."""
    if not positions or len(positions) != len(requests):
        raise ValueError(
            f"{backend}: row_positions and row_request_ids must be equal and non-empty"
        )
    each = max(positions) + 1
    layout = [(row // each, row % each) for row in range(len(positions))]
    if len(positions) % each or layout != list(zip(requests, positions, strict=True)):
        raise ValueError(f"{backend}: every request must have the same rows, from position 0 on")
    return each


def _profile(backend: str, prefill: bool, args: dict[str, Any]) -> ComputeMetrics:
    ratio = args["compress_ratio"]
    if ratio not in (1, 2):
        raise ProfilerNotImplemented(f"{backend} stores at compress_ratio 1 or 2, not {ratio}")
    head = (args["num_kv_heads"], args["head_dim"], args["rope_head_dim"])
    storage = (args["cache_dtype"], args["cache_layout"], args["scale_format"])
    if head != (1, HEAD_DIM, ROPE_DIM) or storage != _STORAGE:
        raise ProfilerNotImplemented(f"{backend} has no cache row for {head} and {storage}")
    state_dtype = DType.BF16 if ratio == 1 else DType.FP32
    dtypes = (DType.from_value(args["state_dtype"]), DType.from_value(args["norm_dtype"]))
    if dtypes != (state_dtype, DType.BF16):
        raise ProfilerNotImplemented(
            f"{backend} takes {state_dtype} rows and a bf16 norm at ratio {ratio}, not {dtypes}"
        )
    block, eps = args["logical_block_size"], float(args["rms_eps"])
    if type(block) is not int or block < ratio or block & (block - 1):
        raise ValueError(f"{backend}: logical_block_size must be a power of two, got {block!r}")
    each = _rows_per_request(backend, tuple(args["row_positions"]), tuple(args["row_request_ids"]))
    if ratio == 2 and not prefill and each >= PAIR_RING:
        raise ValueError(f"{backend}: {each} rows of a request do not fit a ring of {PAIR_RING}")
    rows = len(args["row_positions"])
    num_requests = rows // each

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
            c1_decode_norm_rope_store,
            c2_decode_norm_rope_store,
            c2_prefill_norm_rope_store,
        )
        from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv

        g = generator(torch)
        width = HEAD_DIM * ratio  # at ratio 2 a row is its values, then their scores
        projected = torch.randn(rows, width, device="cuda", generator=g).to(state_dtype.torch())
        weight = (torch.rand(HEAD_DIM, device="cuda", generator=g) + 0.5).bfloat16()
        request = torch.arange(num_requests, device="cuda").repeat_interleave(each)
        positions = torch.arange(each, device="cuda").repeat(num_requests)
        # Slot 0 marks a padded row, so the first page stays free.
        pages = -(-each // block)
        slots = (1 + request * pages) * block + positions
        table = rope_table(torch, each, ROPE_DIM)
        freqs = torch.view_as_real(table).flatten(-2).contiguous()
        page_size, layout = block // ratio, KVLayout.V4
        cache = torch.zeros(
            1 + num_requests * pages, layout.page_bytes(page_size), dtype=torch.uint8, device="cuda"
        )
        if ratio == 1:

            def call() -> Any:
                return c1_decode_norm_rope_store(
                    projected, weight, positions, slots, eps, freqs, cache,
                    page_size=page_size, layout=layout,
                )  # fmt: skip
        else:
            state = torch.zeros((num_requests + 1) * PAIR_RING, width, device="cuda")
            shared = (projected, state, weight, positions, request, slots, eps, freqs, cache)
            starts = torch.arange(num_requests, device="cuda", dtype=torch.int32) * each
            lengths = torch.full_like(starts, each)

            def call() -> Any:
                if prefill:
                    return c2_prefill_norm_rope_store(
                        *shared, starts, lengths,
                        page_size=page_size, ring_size=PAIR_RING, layout=layout,
                    )  # fmt: skip
                return c2_decode_norm_rope_store(
                    *shared,
                    page_size=page_size, ring_size=PAIR_RING, draft_len=each, layout=layout,
                )  # fmt: skip

        latent = call()
        stored = torch.arange(rows, device="cuda")[positions % ratio == ratio - 1]
        if ratio == 2:
            _check_saved_pairs(backend, torch, state, projected, request, positions, prefill, each)
        if len(stored):
            pooled = projected[stored].float()
            if ratio == 2:
                pair = torch.stack([projected[stored - 1], projected[stored]]).unflatten(
                    -1, (2, -1)
                )
                pooled = (pair[:, :, 0] * pair[:, :, 1].softmax(0)).sum(0).bfloat16()
            want = rms_normalize(torch, pooled, weight, eps).bfloat16()
            expect_close(backend, "the latent", latent[stored], want)
            turned = rotate_tail(torch, want, table[positions[stored] - (ratio - 1)]).bfloat16()
            rounded = fake_quant_compressed_kv(turned)
            values, tail = cache_values(torch, cache, slots[stored] // ratio, page_size)
            nope = round_query(torch, rounded[:, :-ROPE_DIM])
            # A value on a rounding boundary may fall to either side.
            expect_close(backend, "the FP8 part of the cache", values, nope, 3e-2)
            expect_close(backend, "the RoPE part of the cache", tail, rounded[:, -ROPE_DIM:], 3e-2)
        row_bytes = layout.bytes_per_token
        read = rows * width * state_dtype.size_bytes()
        return call, read + len(stored) * (row_bytes + 2 * HEAD_DIM)

    return profile_call(backend, prepare)


def _check_saved_pairs(
    backend: str,
    torch: Any,
    state: Any,
    projected: Any,
    request: Any,
    positions: Any,
    prefill: bool,
    each: int,
) -> None:
    """What waits for a later step: a decode call saves its even rows, a prefill its last ones."""
    saved = positions >= each - PAIR_RING if prefill else positions % 2 == 0
    slots = request[saved] * PAIR_RING + positions[saved] % PAIR_RING
    if not torch.equal(state[slots], projected[saved]):
        raise KernelLaunchFailed(f"{backend}: the ring does not hold the rows of the next step")


def profile_kv_compress_store_sglang_decode(**args: Any) -> ComputeMetrics:
    return _profile("kv_compress_store:sglang_decode", False, args)


def profile_kv_compress_store_sglang_prefill(**args: Any) -> ComputeMetrics:
    return _profile("kv_compress_store:sglang_prefill", True, args)


__all__ = [
    "PAIR_RING",
    "profile_kv_compress_store_sglang_decode",
    "profile_kv_compress_store_sglang_prefill",
]
