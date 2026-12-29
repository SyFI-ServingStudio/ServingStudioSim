"""Profilers for paged-decode DSA MQA logits.

The Torch backend times the complete semantic composite. The production-aligned
backend times only DeepGEMM's fused main kernel; metadata construction and JIT
setup stay outside timing. Accounting follows the production schedule's
block-rounded context and describes logical traffic, not physical TMA/cache
transactions or Torch intermediates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention._ragged_contexts import RAGGED_SHAPE, ragged_context_lens
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_Q_DTYPE = DType.FP8_E4M3
_CACHE_DTYPE = DType.FP8_E4M3
_SCALE_DTYPE = DType.FP32
_WEIGHT_DTYPE = DType.FP32
_OUTPUT_DTYPE = DType.FP32
_CONTEXT_MODE = "uniform"
# Requests of different lengths.
_RAGGED_CONTEXT_MODE = re.compile(rf"ragged_({RAGGED_SHAPE})")
_PAGE_MAPPING = "unique_scattered"
_CACHE_FORMAT = "page_planar_fp8_fp32_scale"
# Request-contiguous, 576-byte-aligned pages: see dsa_paged_mqa_logits_decode_contiguous.
_CONTIGUOUS_CACHE_FORMAT = "fp8_e4m3_ue8m0"
# DeepGEMM's FP8 paged MQA-logits launch bounds per arch major, from
# csrc/apis/attention.hpp (q heads, block_kv) and csrc/jit_kernels/impls/
# sm{90,100,120}_*mqa_logits.hpp (head_dim, next_n) at the vLLM-pinned 8b1392b.
# Other arch majors have no kernel.
_DEEPGEMM_ARCH_BOUNDS = {
    9: {
        "num_heads": frozenset({32, 64}),
        "head_dim": frozenset({32, 64, 128}),
        "block_size": frozenset({32, 64}),
        "next_n": frozenset({1, 2, 4}),
    },
    10: {
        "num_heads": frozenset({8, 16, 32, 64}),
        "head_dim": frozenset({32, 64, 128}),
        "block_size": frozenset({32, 64, 128}),
        "next_n": None,
    },
    12: {
        "num_heads": frozenset({16, 32, 64}),
        "head_dim": frozenset({128}),
        "block_size": frozenset({64}),
        "next_n": None,
    },
}
# DeepGEMM names the main kernel `sm90_fp8_paged_mqa_logits` on SM90 and
# `sm100_paged_mqa_logits` on SM100.
_DEEPGEMM_KERNEL_NAME = "paged_mqa_logits"
_CHECK_TOLERANCE = 1e-3


@dataclass(frozen=True)
class _DsaPagedMqaLogitsDecodeOperands:
    q: Any
    cache: Any
    weights: Any
    context_lens: Any
    block_table: Any
    key_view: Any
    scale_view: Any
    logical_pages: int
    padded_context: int


def _validate_args(
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    num_heads: int,
    head_dim: int,
    block_size: int,
    q_dtype: DType | str,
    cache_dtype: DType | str,
    scale_dtype: DType | str,
    weight_dtype: DType | str,
    output_dtype: DType | str,
    context_mode: str,
    page_mapping: str,
    cache_format: str,
    clean_logits: bool,
) -> tuple[
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    DType,
    DType,
    DType,
    DType,
    DType,
    str,
    str,
    str,
    bool,
]:
    batch_size = int(batch_size)
    context_len = int(context_len)
    next_n = int(next_n)
    max_model_len = int(max_model_len)
    num_heads = int(num_heads)
    head_dim = int(head_dim)
    block_size = int(block_size)
    q_dtype = DType.from_value(q_dtype)
    cache_dtype = DType.from_value(cache_dtype)
    scale_dtype = DType.from_value(scale_dtype)
    weight_dtype = DType.from_value(weight_dtype)
    output_dtype = DType.from_value(output_dtype)
    context_mode = str(context_mode)
    page_mapping = str(page_mapping)
    cache_format = str(cache_format)

    if batch_size <= 0 or context_len <= 0 or max_model_len <= 0:
        raise ValueError(
            "batch_size, context_len, and max_model_len must be > 0, got "
            f"{batch_size}, {context_len}, and {max_model_len}"
        )
    if context_len > max_model_len:
        raise ValueError(
            f"context_len must be <= max_model_len, got {context_len} and {max_model_len}"
        )
    if next_n <= 0:
        raise ValueError(f"dsa_paged_mqa_logits_decode requires next_n > 0, got {next_n}")
    # The operands, Torch composite and accounting are parametric in these;
    # DeepGEMM's per-arch launch bounds are checked against the device.
    if num_heads <= 0 or head_dim <= 0 or block_size <= 0:
        raise ValueError(
            "dsa_paged_mqa_logits_decode requires num_heads, head_dim, and block_size > 0, "
            f"got ({num_heads}, {head_dim}, {block_size})"
        )
    if q_dtype is not _Q_DTYPE or cache_dtype is not _CACHE_DTYPE:
        raise ValueError(
            "dsa_paged_mqa_logits_decode requires "
            "q_dtype=cache_dtype=fp8_e4m3, "
            f"got {q_dtype.value} and {cache_dtype.value}"
        )
    if (
        scale_dtype is not _SCALE_DTYPE
        or weight_dtype is not _WEIGHT_DTYPE
        or output_dtype is not _OUTPUT_DTYPE
    ):
        raise ValueError(
            "dsa_paged_mqa_logits_decode requires "
            "scale_dtype=weight_dtype=output_dtype=fp32, got "
            f"{scale_dtype.value}, {weight_dtype.value}, and {output_dtype.value}"
        )
    if context_mode != _CONTEXT_MODE and not _RAGGED_CONTEXT_MODE.fullmatch(context_mode):
        raise ValueError(
            f"dsa_paged_mqa_logits_decode requires context_mode='{_CONTEXT_MODE}' or "
            f"ragged_{{power,exp,one_long}}_fill<1-99>, got {context_mode!r}"
        )
    if page_mapping != _PAGE_MAPPING:
        raise ValueError(
            f"dsa_paged_mqa_logits_decode requires page_mapping='{_PAGE_MAPPING}', "
            f"got {page_mapping!r}"
        )
    if cache_format != _CACHE_FORMAT:
        raise ValueError(
            f"dsa_paged_mqa_logits_decode requires cache_format='{_CACHE_FORMAT}', "
            f"got {cache_format!r}"
        )
    if not isinstance(clean_logits, bool):
        raise TypeError("clean_logits must be a bool")
    if clean_logits:
        raise ValueError("dsa_paged_mqa_logits_decode requires clean_logits=false")

    return (
        batch_size,
        context_len,
        next_n,
        max_model_len,
        num_heads,
        head_dim,
        block_size,
        q_dtype,
        cache_dtype,
        scale_dtype,
        weight_dtype,
        output_dtype,
        context_mode,
        page_mapping,
        cache_format,
        clean_logits,
    )


def _check_deepgemm_launch_bounds(
    torch: Any,
    *,
    num_heads: int,
    head_dim: int,
    block_size: int,
    next_n: int,
) -> int:
    """Check DeepGEMM's per-arch launch bounds and return the device SM count.

    vLLM's indexer builds the schedule for the device's own SM count
    (``num_compute_units``), so the runner passes the same value.
    """
    device = torch.cuda.current_device()
    arch_major = int(torch.cuda.get_device_capability(device)[0])
    # The worker has checked the backend's sm_targets, one per key here.
    bounds = _DEEPGEMM_ARCH_BOUNDS[arch_major]
    for name, value in (
        ("num_heads", num_heads),
        ("head_dim", head_dim),
        ("block_size", block_size),
        ("next_n", next_n),
    ):
        allowed = bounds[name]
        if allowed is not None and value not in allowed:
            raise ProfilerNotImplemented(
                f"DeepGEMM paged MQA logits on SM{arch_major}x needs {name} in "
                f"{sorted(allowed)}, got {value}"
            )
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


def _load_deepgemm_backend() -> tuple[Any, Any]:
    """Load the pinned DeepGEMM measurement provider in the worker process."""
    try:
        import torch
        from vllm.utils import deep_gemm
    except (ImportError, OSError) as exc:
        raise ProfilerNotImplemented(
            "the instrumented vLLM/DeepGEMM environment is required for "
            "dsa_paged_mqa_logits_decode:deepgemm_fp8"
        ) from exc

    support_api = getattr(deep_gemm, "is_deep_gemm_supported", None)
    if not callable(support_api):
        raise ProfilerNotImplemented("vllm.utils.deep_gemm.is_deep_gemm_supported is unavailable")
    try:
        supported = support_api()
    except (RuntimeError, OSError) as exc:
        raise ProfilerNotImplemented(
            "DeepGEMM support could not be initialized for dsa_paged_mqa_logits_decode:deepgemm_fp8"
        ) from exc
    if not supported:
        raise ProfilerNotImplemented(
            "DeepGEMM is unavailable or unsupported for dsa_paged_mqa_logits_decode:deepgemm_fp8"
        )
    if not callable(getattr(deep_gemm, "get_paged_mqa_logits_metadata", None)):
        raise ProfilerNotImplemented(
            "vllm.utils.deep_gemm.get_paged_mqa_logits_metadata is unavailable"
        )
    if _paged_mqa_logits_entry_point(deep_gemm) is None:
        raise ProfilerNotImplemented(
            "vllm.utils.deep_gemm exposes neither fp8_paged_mqa_logits nor fp8_fp4_paged_mqa_logits"
        )
    return torch, deep_gemm


def _paged_mqa_logits_entry_point(deep_gemm: Any) -> Any:
    """The fork renamed `fp8_paged_mqa_logits` to `fp8_fp4_paged_mqa_logits`
    when it unified the FP8 and MXFP4 dispatch behind a tuple-typed `q`. Both
    names reach the same paged DeepGEMM kernel on the FP8 path."""
    for name in ("fp8_paged_mqa_logits", "fp8_fp4_paged_mqa_logits"):
        entry_point = getattr(deep_gemm, name, None)
        if callable(entry_point):
            return entry_point
    return None


# Operand values. Keys and scales are drawn per token, queries and head weights
# per row, from one seeded generator: a live indexer's logits are continuous,
# with no repeated values. A page template copied into every page repeats each
# logit once per page, so every row's top-k boundary is a tie of thousands of
# equal values, which sends value-dependent consumers of these logits (the
# decode top-k kernels) down their tie paths. The logits kernel's own time does
# not depend on the values.
_OPERAND_SEED = 0
# fp32 per-token key scales: powers of two in [2^-2, 2^1], as a UE8M0 block
# scale would give.
_KEY_SCALE_EXPONENTS = (-2, 2)
_HEAD_WEIGHT_STD = 0.25
# Pages filled per step: 4096 pages of 64 x 128 keys is a 128 MiB fp32 source.
_FILL_PAGES = 4096


def _random_fp8(torch: Any, shape: tuple[int, ...], *, generator: Any, device: str) -> Any:
    return torch.randn(shape, generator=generator, device=device).to(torch.float8_e4m3fn)


def _fill_random_pages(torch: Any, key_view: Any, scale_view: Any, *, generator: Any) -> None:
    """Fill every cache page with its own random E4M3 keys and fp32 scales, in place."""
    num_pages = key_view.shape[0]
    device = key_view.device
    low, high = _KEY_SCALE_EXPONENTS
    for start in range(0, num_pages, _FILL_PAGES):
        pages = min(_FILL_PAGES, num_pages - start)
        key_shape = (pages, *key_view.shape[1:])
        key_view[start : start + pages].copy_(
            _random_fp8(torch, key_shape, generator=generator, device=device)
        )
        scale_shape = (pages, *scale_view.shape[1:])
        exponents = torch.randint(low, high, scale_shape, generator=generator, device=device)
        scale_view[start : start + pages].copy_(torch.exp2(exponents.to(torch.float32)))


def _page_views(
    torch: Any,
    cache: Any,
    *,
    block_size: int,
    head_dim: int,
) -> tuple[Any, Any]:
    """Expose page-planar E4M3 keys and raw-FP32 scales as cache aliases."""
    num_pages = cache.shape[0]
    page_key_bytes = block_size * head_dim
    pages = cache.reshape(num_pages, block_size * (head_dim + 4))
    key_view = (
        pages[:, :page_key_bytes].reshape(num_pages, block_size, head_dim).view(torch.float8_e4m3fn)
    )
    scale_bytes = pages[:, page_key_bytes:].reshape(num_pages, block_size, 4)
    scale_view = scale_bytes.view(torch.float32).squeeze(-1)
    return key_view, scale_view


def _request_context_lens(batch_size: int, context_len: int, context_mode: str) -> tuple[int, ...]:
    """Each request's key count; the longest holds ``context_len``."""
    ragged = _RAGGED_CONTEXT_MODE.fullmatch(context_mode)
    if ragged is None:
        return (context_len,) * batch_size
    return ragged_context_lens(batch_size, context_len, ragged.group(1))


def _build_operands(
    torch: Any,
    *,
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    num_heads: int,
    head_dim: int,
    block_size: int,
    device: str,
    context_mode: str = _CONTEXT_MODE,
) -> _DsaPagedMqaLogitsDecodeOperands:
    """Construct exact GLM operands over seeded random values and unique scattered pages.

    A request owns the pages of its own keys; the block-table columns past them
    stay 0 and are never read.
    """
    del max_model_len
    request_lens = _request_context_lens(batch_size, context_len, context_mode)
    request_pages = [(length + block_size - 1) // block_size for length in request_lens]
    logical_pages = max(request_pages)
    padded_context = logical_pages * block_size
    referenced_page_count = sum(request_pages)
    num_pages = max(256, 2 * referenced_page_count + 1)

    generator = torch.Generator(device=device).manual_seed(_OPERAND_SEED)
    q = _random_fp8(
        torch,
        (batch_size, next_n, num_heads, head_dim),
        generator=generator,
        device=device,
    )
    weights = _HEAD_WEIGHT_STD * torch.randn(
        (batch_size * next_n, num_heads),
        generator=generator,
        device=device,
    )
    context_lens = (
        torch.tensor(request_lens, dtype=torch.int32, device=device)
        .unsqueeze(1)
        .expand(batch_size, next_n)
        .contiguous()
    )
    physical_pages = (
        2
        * torch.arange(
            referenced_page_count,
            dtype=torch.int32,
            device=device,
        )
        + 1
    )
    owned = torch.arange(logical_pages, device=device) < torch.tensor(
        request_pages, device=device
    ).unsqueeze(1)
    block_table = torch.zeros((batch_size, logical_pages), dtype=torch.int32, device=device)
    block_table[owned] = physical_pages

    cache = torch.empty(
        (num_pages, block_size, 1, head_dim + 4),
        dtype=torch.uint8,
        device=device,
    )
    key_view, scale_view = _page_views(
        torch,
        cache,
        block_size=block_size,
        head_dim=head_dim,
    )
    # Page counts reach O(10^6) at the largest grid points: fill in place, a
    # bounded slab of pages at a time, with no page-sized source.
    _fill_random_pages(torch, key_view, scale_view, generator=generator)

    return _DsaPagedMqaLogitsDecodeOperands(
        q=q,
        cache=cache,
        weights=weights,
        context_lens=context_lens,
        block_table=block_table,
        key_view=key_view,
        scale_view=scale_view,
        logical_pages=logical_pages,
        padded_context=padded_context,
    )


def _torch_composite(
    operands: _DsaPagedMqaLogitsDecodeOperands,
    *,
    context_len: int,
    max_model_len: int,
) -> Any:
    """Compute the complete vectorized paged-decode semantic composite."""
    batch_size, next_n, num_heads, head_dim = operands.q.shape
    physical_pages = operands.block_table[:, : operands.logical_pages].long()
    keys = operands.key_view[physical_pages].reshape(batch_size, operands.padded_context, head_dim)
    scales = operands.scale_view[physical_pages].reshape(batch_size, operands.padded_context)
    row_keys = (
        keys.unsqueeze(1)
        .expand(batch_size, next_n, operands.padded_context, head_dim)
        .reshape(batch_size * next_n, operands.padded_context, head_dim)
    )
    row_scales = (
        scales.unsqueeze(1)
        .expand(batch_size, next_n, operands.padded_context)
        .reshape(batch_size * next_n, operands.padded_context)
    )
    queries = operands.q.reshape(batch_size * next_n, num_heads, head_dim)
    dots = torch_einsum(queries.float(), row_keys.float())
    reduced = (dots.relu() * operands.weights.unsqueeze(-1)).sum(dim=1) * row_scales
    output = reduced.new_full((batch_size * next_n, max_model_len), float("nan"))
    output[:, :context_len] = reduced[:, :context_len]
    return output


def torch_einsum(queries: Any, keys: Any) -> Any:
    """Keep the contraction isolated for tests without importing Torch globally."""
    return queries @ keys.transpose(-1, -2)


def _scheduled_work(
    *,
    batch_size: int,
    context_len: int,
    next_n: int,
    num_heads: int,
    head_dim: int,
    block_size: int,
    context_mode: str = _CONTEXT_MODE,
) -> tuple[int, int, int]:
    """Return ``(pages of all requests, C, nominal_flops)`` for the padded schedule."""
    if min(batch_size, context_len, next_n, num_heads, head_dim, block_size) <= 0:
        raise ValueError("scheduled-work dimensions must be > 0")
    total_pages = sum(
        (length + block_size - 1) // block_size
        for length in _request_context_lens(batch_size, context_len, context_mode)
    )
    scheduled_cells = next_n * total_pages * block_size
    nominal_flops = 2 * scheduled_cells * num_heads * head_dim
    return total_pages, scheduled_cells, nominal_flops


# Query-head rows scored per pass over a request's keys. DeepGEMM's SM100 paged
# MQA logits tiles BLOCK_Q query tokens x num_heads heads as the MMA N side of a
# 128-row key tile and loads the keys once per such Q block (scheduler
# RequestInfo.num_q_blocks); B200 rows at H32 are flat for next_n 1-4 and step
# up at 5-8, and at H64 step up at 3-4 and again at 8, i.e. 128 rows per pass.
_QUERY_ROWS_PER_KEY_PASS = 128


def _key_passes(next_n: int, num_heads: int) -> int:
    """Passes the kernel makes over each request's keys."""
    return -(-(next_n * num_heads) // _QUERY_ROWS_PER_KEY_PASS)


def _logical_scheduled_bytes(
    *,
    batch_size: int,
    context_len: int,
    next_n: int,
    num_heads: int,
    head_dim: int,
    block_size: int,
    context_mode: str = _CONTEXT_MODE,
) -> int:
    """Return the DRAM bytes the scheduled kernel reads and writes.

    The count covers Q, weights, block-rounded cache keys/scales, block/context
    metadata, and ``4 * C`` output bytes. Each request's keys and scales are
    counted once per pass over them, not once per query row: one pass scores
    ``_QUERY_ROWS_PER_KEY_PASS`` query-head rows (``next_n * num_heads``), so a
    request with more rows reads its keys ``_key_passes`` times. The second pass
    is a real re-read; counting the keys per row instead would charge 26 TB/s
    on B200 and hide every gap below the measured time. ``max_model_len``
    deliberately is not an argument: it controls the returned allocation shape,
    not scheduled cache work in the production kernel model.
    """
    total_pages, scheduled_cells, _nominal_flops = _scheduled_work(
        batch_size=batch_size,
        context_len=context_len,
        next_n=next_n,
        num_heads=num_heads,
        head_dim=head_dim,
        block_size=block_size,
        context_mode=context_mode,
    )
    scheduled_keys = total_pages * block_size
    return (
        batch_size * next_n * num_heads * head_dim
        + 4 * batch_size * next_n * num_heads
        + (head_dim + 4) * scheduled_keys * _key_passes(next_n, num_heads)
        + 4 * total_pages
        + 4 * batch_size * next_n
        + 4 * scheduled_cells
    )


def moved_bytes(*, backend: str, **args: Any) -> int:
    """The bytes a stored row's call moves, from its args alone; the cache
    layout names the runner that builds it."""
    if args["cache_format"] == _CONTIGUOUS_CACHE_FORMAT:
        from profiling.runners.attention import dsa_paged_mqa_logits_decode_contiguous as contiguous

        return contiguous.moved_bytes(**args)
    if args["cache_format"] != _CACHE_FORMAT:
        from profiling.runners.attention import dsa_paged_mqa_logits_decode_deepinfer as fp4

        return fp4.moved_bytes(**args)
    return _logical_scheduled_bytes(
        batch_size=args["batch_size"],
        context_len=args["context_len"],
        next_n=args["next_n"],
        num_heads=args["num_heads"],
        head_dim=args["head_dim"],
        block_size=args["block_size"],
        context_mode=args["context_mode"],
    )


def _prepare_varlen_mx_call(
    deep_gemm: Any,
    entry_point: Any,
    operands: _DsaPagedMqaLogitsDecodeOperands,
    *,
    block_size: int,
    num_sms: int,
    max_model_len: int,
) -> tuple[Any, Any, Any] | None:
    """The SM100 varlen form of forks whose entry point takes `indices`.

    Those forks require MX-scaled inputs and the varlen layout on SM100, as
    vLLM's indexer calls them: every (request, draft) row is its own request
    of one query (q [B * next_n, 1, H, D], one context length and block-table
    row per row, `indices` naming the owning request), unit UE8M0 query scales
    with the query scale folded into the fp32 weights, and each cached key's
    power-of-two scale stored as four equal UE8M0 bytes. The cache is rewritten
    to that format in place; the returned kernel carries `check_operands`,
    whose fp32 scales decode the rewritten bytes for the Torch check. A caller
    with its own query passes ``kernel((q, q_scale), weights)``.
    """
    import inspect
    from dataclasses import replace

    import torch

    if "indices" not in inspect.signature(entry_point).parameters:
        return None
    use_mx = getattr(deep_gemm, "mqa_logits_use_mx_scales", None)
    if not (callable(use_mx) and use_mx()):
        return None
    from profiling.runners.attention.dsa_mqa_logits_prefill import ue8m0_x4

    batch_size, next_n, num_heads, head_dim = operands.q.shape
    rows = batch_size * next_n
    q = operands.q.reshape(rows, 1, num_heads, head_dim)
    q_scale, weights = deep_gemm.mqa_logits_mx_inputs(q, None, operands.weights, torch.float32)
    # DeepGEMM asserts 2-D context lengths: (rows, 1) in the varlen form.
    context_lens = operands.context_lens.reshape(rows, 1).contiguous()
    block_table = operands.block_table.repeat_interleave(next_n, dim=0).contiguous()
    indices = torch.arange(batch_size, dtype=torch.int32, device=q.device).repeat_interleave(next_n)
    schedule_metadata = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens, block_size=block_size, num_sms=num_sms, indices=indices
    )
    scale_words = operands.scale_view.view(torch.int32)
    exponents = (scale_words >> 23) & 0xFF
    decoded = torch.exp2((exponents - 127).to(torch.float32))
    scale_words.copy_(ue8m0_x4(torch, decoded))

    def kernel(query: Any = (q, q_scale), weights: Any = weights) -> Any:
        return entry_point(
            query,
            operands.cache,
            weights,
            context_lens,
            block_table,
            schedule_metadata,
            max_model_len,
            logits_dtype=torch.float32,
            indices=indices,
        )

    kernel.check_operands = replace(operands, scale_view=decoded)  # type: ignore[attr-defined]
    return context_lens, schedule_metadata, kernel


def _prepare_deepgemm_call(
    deep_gemm: Any,
    operands: _DsaPagedMqaLogitsDecodeOperands,
    *,
    block_size: int,
    num_sms: int,
    max_model_len: int,
) -> tuple[Any, Any, Any]:
    """Adapt pinned contexts and build metadata before returning the timed call."""
    entry_point = _paged_mqa_logits_entry_point(deep_gemm)
    varlen = _prepare_varlen_mx_call(
        deep_gemm,
        entry_point,
        operands,
        block_size=block_size,
        num_sms=num_sms,
        max_model_len=max_model_len,
    )
    if varlen is not None:
        return varlen
    # The unified entry point takes `q = (values, scales_or_None)`; the FP8 path
    # passes None because the per-token scale is folded into `weights`.
    unified = getattr(entry_point, "__name__", "") == "fp8_fp4_paged_mqa_logits"
    query = (operands.q, None) if unified else operands.q
    # The unified DeepGEMM API asserts `context_lens.dim() == 2`
    # (csrc/apis/attention.hpp), and vLLM's indexer unsqueezes to (B, 1) before
    # calling both this and the metadata builder. The older entry point took the
    # flat (B,) view. Feed each the layout it was built for.
    runnable_context_lens = (
        operands.context_lens.contiguous() if unified else operands.context_lens[:, 0].contiguous()
    )
    schedule_metadata = deep_gemm.get_paged_mqa_logits_metadata(
        runnable_context_lens,
        block_size=block_size,
        num_sms=num_sms,
    )

    def kernel() -> Any:
        return entry_point(
            query,
            operands.cache,
            operands.weights,
            runnable_context_lens,
            operands.block_table,
            schedule_metadata,
            max_model_len,
        )

    return runnable_context_lens, schedule_metadata, kernel


def profile_dsa_paged_mqa_logits_decode_torch(
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    num_heads: int,
    head_dim: int,
    block_size: int,
    q_dtype: DType | str,
    cache_dtype: DType | str,
    scale_dtype: DType | str,
    weight_dtype: DType | str,
    output_dtype: DType | str,
    context_mode: str,
    page_mapping: str,
    cache_format: str,
    clean_logits: bool,
) -> ComputeMetrics:
    """Profile the complete Torch paged-decode DSA-logits composite."""
    (
        batch_size,
        context_len,
        next_n,
        max_model_len,
        num_heads,
        head_dim,
        block_size,
        _q_dtype,
        _cache_dtype,
        _scale_dtype,
        _weight_dtype,
        _output_dtype,
        _context_mode,
        _page_mapping,
        _cache_format,
        _clean_logits,
    ) = _validate_args(
        batch_size,
        context_len,
        next_n,
        max_model_len,
        num_heads,
        head_dim,
        block_size,
        q_dtype,
        cache_dtype,
        scale_dtype,
        weight_dtype,
        output_dtype,
        context_mode,
        page_mapping,
        cache_format,
        clean_logits,
    )
    if context_mode != _CONTEXT_MODE:
        raise ProfilerNotImplemented("the torch composite measures uniform contexts only")
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "torch is required for the torch dsa_paged_mqa_logits_decode backend"
        ) from exc

    try:
        operands = _build_operands(
            torch,
            batch_size=batch_size,
            context_len=context_len,
            next_n=next_n,
            max_model_len=max_model_len,
            num_heads=num_heads,
            head_dim=head_dim,
            block_size=block_size,
            device="cuda",
        )

        def kernel() -> Any:
            return _torch_composite(
                operands,
                context_len=context_len,
                max_model_len=max_model_len,
            )

        time_ms = Timer.cuda_event(kernel, warmup=5)
        energy_j = Energy.perf(
            kernel,
            warmup=5,
            per_iter_time_ms=time_ms,
        )
        _logical_pages, _scheduled_cells, nominal_flops = _scheduled_work(
            batch_size=batch_size,
            context_len=context_len,
            next_n=next_n,
            num_heads=num_heads,
            head_dim=head_dim,
            block_size=block_size,
        )
        logical_bytes = _logical_scheduled_bytes(
            batch_size=batch_size,
            context_len=context_len,
            next_n=next_n,
            num_heads=num_heads,
            head_dim=head_dim,
            block_size=block_size,
        )
        elapsed_seconds = time_ms / 1000.0
        tflops = nominal_flops / elapsed_seconds / 1e12 if elapsed_seconds > 0 else 0.0
        bandwidth_gbps = logical_bytes / elapsed_seconds / 1e9 if elapsed_seconds > 0 else 0.0
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=float(tflops),
            memory_bandwidth_gbps=float(bandwidth_gbps),
            energy_j=float(energy_j),
        )
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc


def _check_first_request(
    torch: Any,
    operands: _DsaPagedMqaLogitsDecodeOperands,
    output: Any,
    *,
    context_len: int,
    max_model_len: int,
) -> None:
    """Compare request 0's logits rows with the Torch composite on the valid columns.

    ``context_len`` is request 0's own key count.
    """
    next_n = operands.q.shape[1]
    block_size = operands.key_view.shape[1]
    pages = (context_len + block_size - 1) // block_size
    first = replace(
        operands,
        q=operands.q[:1],
        weights=operands.weights[:next_n],
        context_lens=operands.context_lens[:1],
        block_table=operands.block_table[:1, :pages],
        logical_pages=pages,
        padded_context=pages * block_size,
    )
    expected = _torch_composite(first, context_len=context_len, max_model_len=max_model_len)
    expected = expected[:, :context_len]
    actual = output[:next_n, :context_len].float()
    # The head weights have both signs, so a logit can be far smaller than the
    # terms it sums; the rounding error follows the terms.
    term_sizes = _torch_composite(
        replace(first, weights=first.weights.abs()),
        context_len=context_len,
        max_model_len=max_model_len,
    )[:, :context_len]
    error = (actual - expected).abs() / term_sizes.clamp_min(1e-30)
    if not bool((error <= _CHECK_TOLERANCE).all()):
        raise KernelLaunchFailed(
            "dsa_paged_mqa_logits_decode:deepgemm_fp8 disagrees with the Torch composite: "
            f"max error {error.max().item():.1e} of the summed terms"
        )


def _profile_dsa_paged_mqa_logits_decode_deepgemm_fp8(
    load_backend: Any,
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    num_heads: int,
    head_dim: int,
    block_size: int,
    q_dtype: DType | str,
    cache_dtype: DType | str,
    scale_dtype: DType | str,
    weight_dtype: DType | str,
    output_dtype: DType | str,
    context_mode: str,
    page_mapping: str,
    cache_format: str,
    clean_logits: bool,
) -> ComputeMetrics:
    """Shared profiling implementation for the fused DeepGEMM decode callable."""
    (
        batch_size,
        context_len,
        next_n,
        max_model_len,
        num_heads,
        head_dim,
        block_size,
        _q_dtype,
        _cache_dtype,
        _scale_dtype,
        _weight_dtype,
        _output_dtype,
        context_mode,
        _page_mapping,
        _cache_format,
        _clean_logits,
    ) = _validate_args(
        batch_size,
        context_len,
        next_n,
        max_model_len,
        num_heads,
        head_dim,
        block_size,
        q_dtype,
        cache_dtype,
        scale_dtype,
        weight_dtype,
        output_dtype,
        context_mode,
        page_mapping,
        cache_format,
        clean_logits,
    )
    torch, deep_gemm = load_backend()
    num_sms = _check_deepgemm_launch_bounds(
        torch, num_heads=num_heads, head_dim=head_dim, block_size=block_size, next_n=next_n
    )

    try:
        operands = _build_operands(
            torch,
            batch_size=batch_size,
            context_len=context_len,
            next_n=next_n,
            max_model_len=max_model_len,
            num_heads=num_heads,
            head_dim=head_dim,
            block_size=block_size,
            device="cuda",
            context_mode=context_mode,
        )
        _runnable_context_lens, _schedule_metadata, kernel = _prepare_deepgemm_call(
            deep_gemm,
            operands,
            block_size=block_size,
            num_sms=num_sms,
            max_model_len=max_model_len,
        )

        # Compile, initialize, and check the exact shape before formal CUPTI timing.
        _check_first_request(
            torch,
            getattr(kernel, "check_operands", operands),
            kernel(),
            context_len=_request_context_lens(batch_size, context_len, context_mode)[0],
            max_model_len=max_model_len,
        )
        torch.cuda.synchronize()
        time_ms = Timer.cupti(
            kernel,
            kernel_name=_DEEPGEMM_KERNEL_NAME,
        )
        energy_j = Energy.perf(
            kernel,
            warmup=5,
            per_iter_time_ms=time_ms,
        )
        _logical_pages, _scheduled_cells, nominal_flops = _scheduled_work(
            batch_size=batch_size,
            context_len=context_len,
            next_n=next_n,
            num_heads=num_heads,
            head_dim=head_dim,
            block_size=block_size,
            context_mode=context_mode,
        )
        # This models the block-rounded DeepGEMM schedule. Metadata construction,
        # JIT work, physical TMA/cache transactions, and intermediates are excluded.
        logical_bytes = _logical_scheduled_bytes(
            batch_size=batch_size,
            context_len=context_len,
            next_n=next_n,
            num_heads=num_heads,
            head_dim=head_dim,
            block_size=block_size,
            context_mode=context_mode,
        )
        elapsed_seconds = time_ms / 1000.0
        tflops = nominal_flops / elapsed_seconds / 1e12 if elapsed_seconds > 0 else 0.0
        bandwidth_gbps = logical_bytes / elapsed_seconds / 1e9 if elapsed_seconds > 0 else 0.0
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=float(tflops),
            memory_bandwidth_gbps=float(bandwidth_gbps),
            energy_j=float(energy_j),
        )
    except (RuntimeError, OSError) as exc:
        raise KernelLaunchFailed(str(exc)) from exc


def profile_dsa_paged_mqa_logits_decode_deepgemm_fp8(**kwargs: Any) -> ComputeMetrics:
    """Profile the fused DeepGEMM FP8 decode callable.

    Both cache layouts reach the same DeepGEMM paged MQA-logits call; each keeps
    the operand builder and timing boundary its rows were measured with.
    """
    if kwargs.get("cache_format") == _CONTIGUOUS_CACHE_FORMAT:
        from profiling.runners.attention.dsa_paged_mqa_logits_decode_contiguous import (
            profile_contiguous_deepgemm_fp8,
        )

        return profile_contiguous_deepgemm_fp8(**kwargs)
    return _profile_dsa_paged_mqa_logits_decode_deepgemm_fp8(
        _load_deepgemm_backend,
        **kwargs,
    )
