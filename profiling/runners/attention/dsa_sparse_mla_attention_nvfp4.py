"""Profile decode sparse MLA over an NVFP4 KV cache (``nvfp4_ds_mla``), FP8 queries.

vLLM's nightly (c314ea5e) has two kernels for it, one backend each:

- ``flashinfer_prims_ts_nvfp4``: one key bank, FlashInfer's prims_ts plan for the
  smallest planned row capacity that holds the queries (:func:`plan_capacity`). It
  launches the attention and, where the plan splits a query over CTAs, a reduction.
  Without the LSE, which the engine also asks for when it merges two banks.
- ``vllm_sparse_decode_nvfp4``: two key banks under one softmax
  (``models/glm_loop/nvidia/ops/sparse_decode.py``), the later-cycle visits of a
  looped model. ``selected_k`` is both banks' width; the second bank is the
  ``WINDOW`` last slots. Each bank has a cache of its own, as in the engine. A valid
  count is the context a query sees, and each bank fills up to its own width
  (:func:`bank_shapes`): 512 tokens are 512 slots of the first bank and 128 of the second.
  The slots are the last ones of the cache for every query, so the window does not slide
  along the rows of a verify step as it does in the engine.

The cache row format is `dsa_sparse_mla_prefill_nvfp4`'s.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention.distinct_rows import distinct_rows
from profiling.runners.attention.dsa_sparse_mla_attention import (
    _LATENT_DIM,
    _SCORE_DIM,
    _decode_valid_counts,
    _logical_flops,
    _selected_rows,
    _validate_args,
)
from profiling.runners.attention.dsa_sparse_mla_prefill_nvfp4 import (
    _ROW_BYTES,
    _TEMPLATE_ROWS,
    CACHE_LAYOUT,
    template,
)
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

PRIMS_TS = "flashinfer_prims_ts_nvfp4"
SPARSE_DECODE = "vllm_sparse_decode_nvfp4"
WINDOW = 128
_BLOCK_SIZE = 64
_FILL_ROWS = 1 << 22
_CHECK_MAX_DIFF = 1e-3


def bank_shapes(
    backend: str, selected_k: int, valid_counts: Sequence[int]
) -> list[tuple[int, tuple[int, ...]]]:
    """Width and valid counts of each key bank."""
    widths = [selected_k - WINDOW, WINDOW] if backend == SPARSE_DECODE else [selected_k]
    return [(width, tuple(min(count, width) for count in valid_counts)) for width in widths]


@lru_cache(maxsize=64)
def _cache_rows(
    backend: str,
    num_queries: int,
    valid_counts: str,
    num_cache_tokens: int,
    selected_k: int,
    distribution: str,
) -> int:
    """Distinct cache rows the queries read, summed over the banks."""
    import torch

    counts = _decode_valid_counts(
        valid_counts,
        num_queries=num_queries,
        selected_k=selected_k,
        num_cache_tokens=num_cache_tokens,
    )
    return sum(
        distinct_rows(
            torch,
            _selected_rows(
                torch,
                valid_counts=valid,
                num_cache_tokens=num_cache_tokens,
                selected_k=width,
                distribution=distribution,
                device="cpu",
            ),
        )
        for width, valid in bank_shapes(backend, selected_k, counts)
    )


def moved_bytes(
    *,
    backend: str,
    num_queries: int,
    num_cache_tokens: int,
    num_heads: int,
    selected_k: int,
    valid_counts: str,
    index_distribution: str,
    **_: Any,
) -> int:
    """Query, indices, each selected cache row once, and the BF16 output."""
    rows = _cache_rows(
        backend, num_queries, valid_counts, num_cache_tokens, selected_k, index_distribution
    )
    return (
        num_queries * num_heads * (_SCORE_DIM + 2 * _LATENT_DIM)
        + 4 * num_queries * selected_k
        + rows * _ROW_BYTES
    )


def plan_capacity(queries: int) -> int:
    """The row capacity vLLM plans ``queries`` for (``_prims_ts_row_buckets``): its default
    CUDA graph sizes (1, 2, 4, multiples of 8 to 256, then of 16) and the powers of two."""
    if queries <= 8:
        return 1 << (queries - 1).bit_length()
    step = 8 if queries <= 256 else 16
    return -(-queries // step) * step


def _prims_ts(torch: Any, q: Any, cache: Any, indices: Any, counts: Any, scale: float) -> Callable:
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        _PRIMS_TS_FORMATS,
        _PrimsTSPlans,
    )

    queries, heads, _ = q.shape
    capacity = plan_capacity(queries)
    plan, offsets = _PrimsTSPlans().get(
        q.device,
        (capacity,),
        heads,
        _PRIMS_TS_FORMATS["nvfp4_ds_mla"],
        indices.shape[1],
        False,
    )[capacity]
    offsets = offsets.clamp(max=queries)
    out = q.new_empty((queries, heads, _LATENT_DIM), dtype=torch.bfloat16)

    def launch() -> Any:
        plan.run(
            q,
            cache,
            indices,
            counts,
            qo_indptr=offsets,
            softmax_scale=scale,
            output_scale=1.0,
            out=out,
            lse=None,
            validate=False,
        )
        return out

    return launch


def _sparse_decode(
    torch: Any, q: Any, caches: Sequence[Any], indices: Sequence[Any], scale: float
) -> Callable:
    from vllm.models.glm_loop.nvidia.ops.sparse_decode import sparse_decode

    queries, heads, _ = q.shape
    blocks = caches[0].shape[0] // _BLOCK_SIZE
    # The kernel maps token ids through the block table itself.
    mapping = (
        torch.zeros(queries, dtype=torch.int32, device=q.device),
        torch.arange(blocks, dtype=torch.int32, device=q.device).view(1, -1),
        _BLOCK_SIZE,
        _BLOCK_SIZE,
    )
    banks = [(cache, rows, mapping) for cache, rows in zip(caches, indices, strict=True)]
    out = q.new_empty((queries, heads, _LATENT_DIM), dtype=torch.bfloat16)
    lse = torch.empty((queries, heads), dtype=torch.float32, device=q.device)

    def launch() -> Any:
        sparse_decode(q, banks, scale, out, lse)
        return out

    return launch


def _profile(backend: str, args: dict[str, Any]) -> ComputeMetrics:
    name = f"dsa_sparse_mla_attention:{backend}"
    shape = _validate_args(
        **args,
        expected_q_dtype=DType.FP8_E4M3,
        expected_cache_dtype=DType.NVFP4_E2M1,
        expected_cache_layout=CACHE_LAYOUT,
    )
    heads, selected_k, scale = args["num_heads"], args["selected_k"], float(args["softmax_scale"])
    if backend == SPARSE_DECODE and (heads % 16 or selected_k <= WINDOW):
        raise ProfilerNotImplemented(
            f"{name} needs heads in multiples of 16 and selected_k over {WINDOW}"
        )
    try:
        import torch
        import vllm.v1.attention.ops.nvfp4_kv_gather  # noqa: F401
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{name} requires vllm_nightly_env") from exc
    try:
        device = torch.device("cuda")
        stored, decoded = template(torch, device)
        rows = -(-shape.num_cache_tokens // _BLOCK_SIZE) * _BLOCK_SIZE
        cache = torch.empty((rows, _ROW_BYTES), dtype=torch.uint8, device=device)
        for start in range(0, rows, _FILL_ROWS):
            stop = min(start + _FILL_ROWS, rows)
            cache[start:stop] = stored[torch.arange(start, stop, device=device) % _TEMPLATE_ROWS]
        banks = bank_shapes(backend, selected_k, shape.valid_counts)
        caches = [cache] + [cache.clone() for _ in banks[1:]]
        indices = [
            _selected_rows(
                torch,
                valid_counts=valid,
                num_cache_tokens=shape.num_cache_tokens,
                selected_k=width,
                distribution=shape.index_distribution,
                device=device,
            )
            for width, valid in banks
        ]
        counts = torch.tensor(shape.valid_counts, dtype=torch.int32, device=device)
        gen = torch.Generator(device=device).manual_seed(1)
        q = torch.randn((shape.num_queries, heads, _SCORE_DIM), device=device, generator=gen).to(
            torch.float8_e4m3fn
        )
        launch = (
            _prims_ts(torch, q, cache, indices[0], counts, scale)
            if backend == PRIMS_TS
            else _sparse_decode(torch, q, caches, indices, scale)
        )
        out = launch()
        torch.cuda.synchronize()
        for row in sorted({0, shape.num_queries // 2, shape.num_queries - 1}):
            if not shape.valid_counts[row]:
                continue
            slots = torch.cat(
                [rows[row, : valid[row]] for rows, (_, valid) in zip(indices, banks, strict=True)]
            )
            keys = decoded[slots.long() % _TEMPLATE_ROWS].float()
            prob = torch.softmax(q[row].float() @ keys.t() * scale, dim=-1)
            want, got = (prob @ keys[:, :_LATENT_DIM]).double(), out[row].double()
            diff = float(1 - 2 * (got * want).sum() / (got * got + want * want).sum())
            if not diff <= _CHECK_MAX_DIFF:
                raise KernelLaunchFailed(f"{name} query {row} differs from Torch: {diff}")
        time_ms = Timer.cupti(launch)
        energy_j = Energy.perf(launch, warmup=5, per_iter_time_ms=time_ms)
    except (KernelLaunchFailed, ProfilerNotImplemented):
        raise
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{name} ran out of GPU memory") from exc
    except Exception as exc:
        raise KernelLaunchFailed(f"{name} failed: {exc}") from exc
    seconds = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        energy_j=float(energy_j),
        tflops=sum(_logical_flops(num_heads=heads, valid_counts=valid) for _, valid in banks)
        / seconds
        / 1e12,
        memory_bandwidth_gbps=moved_bytes(backend=backend, **args) / seconds / 1e9,
    )


def profile_dsa_sparse_mla_attention_flashinfer_prims_ts_nvfp4(**args: Any) -> ComputeMetrics:
    return _profile(PRIMS_TS, args)


def profile_dsa_sparse_mla_attention_vllm_sparse_decode_nvfp4(**args: Any) -> ComputeMetrics:
    return _profile(SPARSE_DECODE, args)
