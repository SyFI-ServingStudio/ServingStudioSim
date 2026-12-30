"""Torch profiling runner for GLM-5.2 prefill DSA top-k selection.

The timed callable is the complete vectorized semantic composite. It models
the per-row writes performed by production ``top_k_per_row_prefill``, including
``-1`` slots for short spans. The indexer's separate outer
``topk_indices_buffer[...] = -1`` launch initializes graph-padding rows and is
not part of this kind.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from profiling.db.args import DType
from profiling.profilers.copies import COUNT_COPIES
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention._dsa_causal_tail import (
    causal_ends,
    check_causal_tail,
    reject_queries_per_key,
)
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_NUM_SEQUENCES = 1
# `top_k_per_row_prefill` takes top_k at runtime (vLLM csrc/libtorch_stable/
# sampler.cu:850-875, dynamic shared memory of top_k ints), and so does the
# Torch composite. SGLang's fast_topk_transform_fused is compiled for 2048 only
# (sgl_kernel/top_k.py asserts topk == 2048; csrc/elementwise/topk.cu TopK).
_SGLANG_TOP_K = frozenset({2048})
_LOGITS_DTYPE = DType.FP32
_INDEX_DTYPE = "int32"
_SPAN_MODE = "single_causal_tail"
_VLLM_KERNEL_NAME = "topKPerRowPrefill"
# DeepSelect (vLLM's `vllm._deepselect_C`, `torch.ops.deep_select.topk`) takes
# k <= 4096 and rows shorter than 2**23 (vllm/model_executor/layers/
# indexer_topk.py, `is_deep_select_supported`).
_DEEP_SELECT_MAX_TOP_K = 4096
_DEEP_SELECT_MAX_ROW = 1 << 23
# Columns vLLM pads a prefill logits row to (`qsa_prefill_logits_width`).
_GVR2_ROW_ALIGN = 64
_SGLANG_KERNEL_NAME = "topk_transform_prefill_kernel"
# Fixed seed of the synthetic scores, so every backend and every re-run of a
# shape selects over the same values.
_LOGITS_SEED = 0
# Standard deviation of the synthetic scores. SGLang's select bins FP16 scores
# four to an octave and rescans the row for five passes when the bin holding the
# cutoff has 4,096 keys or more, so its time depends on where the cutoff falls
# between two bin edges. The scale is the one, to two digits, that keeps the
# fullest cutoff bin smallest over rows up to 1,048,576 keys (0.74, 3,300 keys;
# 3,570 at 0.75). No served scores back it: it is the case without a rescan. The
# other backends' cutoff bins are narrower and fit their buffers at any scale.
_LOGITS_STD = 0.74


@dataclass(frozen=True)
class _DsaTopkPrefillOperands:
    logits_backing: Any
    logits: Any
    row_starts: Any
    row_ends: Any
    out: Any
    valid_mask: Any
    natural_output: Any
    long_row_indices: Any


def _validate_args(
    num_queries: int,
    num_keys: int,
    num_sequences: int,
    top_k: int,
    logits_row_stride: int,
    logits_dtype: DType | str,
    index_dtype: str,
    span_mode: str,
    allowed_top_k: frozenset[int] | None = None,
    queries_per_key: int | None = None,
) -> tuple[int, int, int, int, int, DType, str, str]:
    num_queries = int(num_queries)
    num_keys = int(num_keys)
    num_sequences = int(num_sequences)
    top_k = int(top_k)
    logits_row_stride = int(logits_row_stride)
    logits_dtype = DType.from_value(logits_dtype)
    index_dtype = str(index_dtype)
    span_mode = str(span_mode)

    check_causal_tail(num_queries, num_keys, queries_per_key)
    if num_sequences != _NUM_SEQUENCES:
        raise ValueError(f"dsa_topk_prefill requires num_sequences=1, got {num_sequences}")
    if top_k <= 0:
        raise ValueError(f"dsa_topk_prefill requires top_k > 0, got {top_k}")
    if allowed_top_k is not None and top_k not in allowed_top_k:
        raise ValueError(f"dsa_topk_prefill requires top_k in {sorted(allowed_top_k)}, got {top_k}")
    if logits_row_stride <= 0 or logits_row_stride < num_keys:
        raise ValueError(
            "logits_row_stride must be positive and >= num_keys, "
            f"got {logits_row_stride} for num_keys={num_keys}"
        )
    if logits_dtype is not _LOGITS_DTYPE:
        raise ValueError(f"dsa_topk_prefill requires logits_dtype=fp32, got {logits_dtype.value}")
    if index_dtype != _INDEX_DTYPE:
        raise ValueError(f"dsa_topk_prefill requires index_dtype='int32', got {index_dtype!r}")
    if span_mode != _SPAN_MODE:
        raise ValueError(f"dsa_topk_prefill requires span_mode='{_SPAN_MODE}', got {span_mode!r}")
    return (
        num_queries,
        num_keys,
        num_sequences,
        top_k,
        logits_row_stride,
        logits_dtype,
        index_dtype,
        span_mode,
    )


def _validate_vllm_args(
    num_queries: int,
    num_keys: int,
    num_sequences: int,
    top_k: int,
    logits_row_stride: int,
    logits_dtype: DType | str,
    index_dtype: str,
    span_mode: str,
    queries_per_key: int | None = None,
) -> tuple[int, int, int, int, int, DType, str, str]:
    """Validate the production backend's argument identity.

    There is deliberately no `num_queries` ceiling: `top_k_per_row_prefill`
    launches one block per row and falls back to a second radix pass beyond
    12,288 rows, so any row count is a shape the production kernel handles. What
    a caller must not do is ask for an operand that will not fit — that bound
    belongs to the sweep grid's `infeasible_mask`, which sizes the padded logits
    block, not to per-spec validation here.
    """
    validated = _validate_args(
        num_queries,
        num_keys,
        num_sequences,
        top_k,
        logits_row_stride,
        logits_dtype,
        index_dtype,
        span_mode,
        queries_per_key=queries_per_key,
    )
    return validated


def _resolve_vllm_prefill_op(torch: Any) -> Any:
    namespace = getattr(torch.ops, "_C", None)
    if namespace is None:
        raise ProfilerNotImplemented("torch.ops._C is unavailable in the vLLM environment")
    try:
        op = namespace.top_k_per_row_prefill
    except AttributeError as exc:
        raise ProfilerNotImplemented("torch.ops._C.top_k_per_row_prefill is unavailable") from exc
    if not callable(op):
        raise ProfilerNotImplemented("torch.ops._C.top_k_per_row_prefill is not callable")
    return op


def _load_vllm_cuda_backend() -> tuple[Any, Any]:
    """Load Torch and vLLM's extension only inside the selected worker."""
    try:
        import torch
        from vllm import _custom_ops as custom_ops
    except (ImportError, OSError, RuntimeError) as exc:
        raise ProfilerNotImplemented(
            "the instrumented vLLM CUDA environment is required for dsa_topk_prefill:vllm_cuda"
        ) from exc

    del custom_ops  # Importing the extension registers the torch.ops._C schema.
    return torch, _resolve_vllm_prefill_op(torch)


def _build_operands(
    torch: Any,
    *,
    num_queries: int,
    num_keys: int,
    top_k: int,
    logits_row_stride: int,
    device: str,
    queries_per_key: int = 1,
) -> _DsaTopkPrefillOperands:
    """Build padded row-major logits and fixed causal-tail metadata."""
    logits_backing = torch.empty(
        (num_queries, logits_row_stride),
        dtype=torch.float32,
        device=device,
    )
    # Unsorted, seeded normal scores, generated in place (no second
    # padded allocation). A sorted template (one linspace row copied to every
    # row) is the radix select's adversarial case: vLLM's top_k_per_row_prefill
    # read 10.67 ms on it against 6.42 ms on DeepGEMM MQA logits of random FP8
    # q/k at 16384 x 245760 (B200), while DeepSelect looked faster than it is.
    # A row of MQA logits is a weighted sum over 32 heads, close to Gaussian,
    # and both backends time within a few percent on the two distributions.
    generator = torch.Generator(device=device)
    generator.manual_seed(_LOGITS_SEED)
    logits_backing.normal_(std=_LOGITS_STD, generator=generator)
    logits = logits_backing[:, :num_keys]

    row_starts = torch.zeros(num_queries, dtype=torch.int32, device=device)
    row_ends = torch.tensor(
        causal_ends(num_queries, num_keys, queries_per_key), dtype=torch.int32, device=device
    )
    out = torch.empty((num_queries, top_k), dtype=torch.int32, device=device)

    key_positions = torch.arange(num_keys, dtype=torch.int32, device=device)
    valid_mask = (key_positions.unsqueeze(0) >= row_starts.unsqueeze(1)) & (
        key_positions.unsqueeze(0) < row_ends.unsqueeze(1)
    )
    span_lengths = row_ends - row_starts
    natural_indices = torch.arange(top_k, dtype=torch.int32, device=device)
    natural_output = torch.where(
        natural_indices.unsqueeze(0) < span_lengths.unsqueeze(1),
        natural_indices.unsqueeze(0),
        torch.full((), -1, dtype=torch.int32, device=device),
    )
    long_row_indices = torch.nonzero(span_lengths > top_k, as_tuple=False).flatten()
    return _DsaTopkPrefillOperands(
        logits_backing=logits_backing,
        logits=logits,
        row_starts=row_starts,
        row_ends=row_ends,
        out=out,
        valid_mask=valid_mask,
        natural_output=natural_output,
        long_row_indices=long_row_indices,
    )


def _torch_composite(operands: _DsaTopkPrefillOperands) -> Any:
    """Write all output slots using a vectorized, loop-free Torch composite."""
    operands.out.copy_(operands.natural_output)
    if operands.long_row_indices.numel() == 0:
        return operands.out

    long_logits = operands.logits.index_select(0, operands.long_row_indices)
    long_mask = operands.valid_mask.index_select(0, operands.long_row_indices)
    scores = long_logits.masked_fill(~long_mask, float("-inf"))
    selected = _topk_indices(scores, operands.out.shape[1], operands.out.dtype)
    operands.out.index_copy_(0, operands.long_row_indices, selected)
    return operands.out


def _topk_indices(scores: Any, top_k: int, index_dtype: Any) -> Any:
    """Return selected indices through the tensor's Torch namespace."""
    # Keeping the operation on the tensor permits CPU helper tests without a
    # module-level Torch import, preserving registry/RunnerRef laziness.
    return scores.topk(top_k, dim=1, largest=True, sorted=True).indices.to(dtype=index_dtype)


def _load_deep_select_backend() -> tuple[Any, Any, tuple[int, int]]:
    """Load Torch and register DeepSelect's ops inside the selected worker."""
    try:
        import torch
        import vllm._deepselect_C  # noqa: F401  registers torch.ops.deep_select
    except (ImportError, OSError, RuntimeError) as exc:
        raise ProfilerNotImplemented(
            "dsa_topk_prefill:deep_select requires vLLM's DeepSelect extension (vllm._deepselect_C)"
        ) from exc
    namespace = getattr(torch.ops, "deep_select", None)
    op = getattr(namespace, "topk", None) if namespace is not None else None
    if not callable(op):
        raise ProfilerNotImplemented("torch.ops.deep_select.topk is unavailable")
    input_align, output_align = torch.ops.deep_select.get_alignment_requirement()
    return torch, op, (int(input_align), int(output_align))


def _deep_select_output(
    torch: Any, *, num_queries: int, top_k: int, output_align: int, device: str
) -> Any:
    """`[num_queries, top_k]` int32 whose row stride meets DeepSelect's alignment."""
    lanes = max(1, output_align // 4)
    stride = -(-top_k // lanes) * lanes
    return torch.empty((num_queries, stride), dtype=torch.int32, device=device)[:, :top_k]


def _launch_deep_select(op: Any, operands: _DsaTopkPrefillOperands, *, top_k: int) -> None:
    """vLLM's `deep_select_topk`: right bounds only, -1 past a short row's span."""
    op(
        operands.logits,
        top_k,
        None,  # begin: unsupported, so every row must start at key 0
        operands.row_ends,
        False,  # sorted_value
        False,  # sorted_index
        None,  # output_value
        operands.out,
        None,  # output_idx_offset
        -1,  # index fill past the span
        float("-inf"),  # value fill past the span
        False,  # return_value
        False,  # abort_when_nan_found
    )


def _check_selection(torch: Any, operands: _DsaTopkPrefillOperands, *, top_k: int) -> None:
    """Compare a few rows against torch.topk by selected-value multiset.

    Production kernels neither order the selected indices nor break equal-value
    ties, so the check compares sorted values, plus the natural indices and the
    -1 tail of a row no longer than `top_k`.
    """
    num_queries = operands.out.shape[0]
    for row in sorted({0, num_queries // 2, num_queries - 1}):
        span = int(operands.row_ends[row]) - int(operands.row_starts[row])
        got = operands.out[row].to(torch.int64)
        if span <= top_k:
            expected = operands.natural_output[row].to(torch.int64)
            if not torch.equal(torch.sort(got).values, torch.sort(expected).values):
                raise KernelLaunchFailed(f"row {row} (span {span}) selected {got.tolist()[:8]}")
            continue
        if bool((got < 0).any()) or bool((got >= span).any()):
            raise KernelLaunchFailed(f"row {row} selected an index outside [0, {span})")
        values = operands.logits[row, :span]
        expected = torch.topk(values, top_k).values
        if not torch.equal(torch.sort(values[got]).values, torch.sort(expected).values):
            raise KernelLaunchFailed(f"row {row} (span {span}) is not the exact top-{top_k}")


def profile_dsa_topk_prefill_deep_select(
    num_queries: int,
    num_keys: int,
    num_sequences: int,
    top_k: int,
    logits_row_stride: int,
    logits_dtype: DType | str,
    index_dtype: str,
    span_mode: str,
    queries_per_key: int | None = None,
) -> ComputeMetrics:
    """Profile DeepSelect's exact FP32 top-k over the causal-tail score rows.

    vLLM ships DeepSelect for the decode indexer; on the prefill path it is a
    drop-in for `top_k_per_row_prefill` wherever every row starts at key 0
    (`begin` is unsupported), which a single-sequence causal tail satisfies.
    """
    (
        num_queries,
        num_keys,
        _num_sequences,
        top_k,
        logits_row_stride,
        _logits_dtype,
        _index_dtype,
        _span_mode,
    ) = _validate_args(
        num_queries,
        num_keys,
        num_sequences,
        top_k,
        logits_row_stride,
        logits_dtype,
        index_dtype,
        span_mode,
        queries_per_key=queries_per_key,
    )
    if top_k > _DEEP_SELECT_MAX_TOP_K:
        raise ValueError(f"deep_select requires top_k <= {_DEEP_SELECT_MAX_TOP_K}, got {top_k}")
    if num_keys >= _DEEP_SELECT_MAX_ROW:
        raise ValueError(f"deep_select requires num_keys < {_DEEP_SELECT_MAX_ROW}, got {num_keys}")
    torch, deep_select_topk, (input_align, output_align) = _load_deep_select_backend()
    if (logits_row_stride * 4) % input_align:
        raise ValueError(
            f"deep_select needs a {input_align}-byte logits row stride, got "
            f"{logits_row_stride} fp32 elements"
        )
    try:
        operands = _build_operands(
            torch,
            num_queries=num_queries,
            num_keys=num_keys,
            top_k=top_k,
            logits_row_stride=logits_row_stride,
            device="cuda",
            queries_per_key=queries_per_key or 1,
        )
        operands = replace(
            operands,
            out=_deep_select_output(
                torch,
                num_queries=num_queries,
                top_k=top_k,
                output_align=output_align,
                device="cuda",
            ),
        )

        def kernel() -> None:
            _launch_deep_select(deep_select_topk, operands, top_k=top_k)

        kernel()
        torch.cuda.synchronize()
        _check_selection(torch, operands, top_k=top_k)
        # One logical call; count every launch it makes.
        time_ms = Timer.cupti(kernel, kernel_name=None)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError("dsa_topk_prefill:deep_select ran out of CUDA memory") from exc
    except (RuntimeError, OSError) as exc:
        raise KernelLaunchFailed(str(exc)) from exc

    logical_bytes = _logical_bytes(
        num_queries=num_queries,
        num_keys=num_keys,
        top_k=top_k,
        queries_per_key=queries_per_key or 1,
    )
    bandwidth_gbps = logical_bytes / (time_ms / 1000.0) / 1e9 if time_ms > 0 else 0.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(bandwidth_gbps),
        energy_j=float(energy_j),
    )


def profile_dsa_topk_prefill_flashinfer_gvr2(
    num_queries: int,
    num_keys: int,
    num_sequences: int,
    top_k: int,
    logits_row_stride: int,
    logits_dtype: DType | str,
    index_dtype: str,
    span_mode: str,
    queries_per_key: int | None = None,
) -> ComputeMetrics:
    """Profile FlashInfer's gvr2 top-k over the causal-tail score rows.

    vLLM v0.36.0's QSA prefill indexer passes a window start per row, all zero, and
    the logits width as the longest window; the width is the keys rounded up to
    64 (``ops/qsa_indexer.py`` ``qsa_prefill_logits_width``), and the kernel is
    compiled for its power-of-two bucket.
    """
    (
        num_queries,
        num_keys,
        _num_sequences,
        top_k,
        logits_row_stride,
        _logits_dtype,
        _index_dtype,
        _span_mode,
    ) = _validate_args(
        num_queries,
        num_keys,
        num_sequences,
        top_k,
        logits_row_stride,
        logits_dtype,
        index_dtype,
        span_mode,
        queries_per_key=queries_per_key,
    )
    width = -(-num_keys // _GVR2_ROW_ALIGN) * _GVR2_ROW_ALIGN
    if logits_row_stride < width:
        raise ValueError(f"flashinfer_gvr2 needs a logits row stride of at least {width}")
    try:
        import torch
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import run_varlen
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "dsa_topk_prefill:flashinfer_gvr2 requires FlashInfer's gvr2 top-k"
        ) from exc
    try:
        operands = _build_operands(
            torch,
            num_queries=num_queries,
            num_keys=num_keys,
            top_k=top_k,
            logits_row_stride=logits_row_stride,
            device="cuda",
            queries_per_key=queries_per_key or 1,
        )
        logits = operands.logits_backing[:, :width]

        def kernel() -> None:
            run_varlen(
                logits,
                None,
                operands.row_ends,
                operands.out,
                next_n=1,
                compress_ratio=1,
                max_seq_len=width,
                top_k=top_k,
                row_starts=operands.row_starts,
            )

        kernel()
        torch.cuda.synchronize()
        _check_selection(torch, operands, top_k=top_k)
        # One logical call; count every launch it makes.
        time_ms = Timer.cupti(kernel, kernel_name=None)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError("dsa_topk_prefill:flashinfer_gvr2 ran out of CUDA memory") from exc
    except (RuntimeError, OSError) as exc:
        raise KernelLaunchFailed(str(exc)) from exc

    logical_bytes = _logical_bytes(
        num_queries=num_queries,
        num_keys=num_keys,
        top_k=top_k,
        queries_per_key=queries_per_key or 1,
    )
    bandwidth_gbps = logical_bytes / (time_ms / 1000.0) / 1e9 if time_ms > 0 else 0.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(bandwidth_gbps),
        energy_j=float(energy_j),
    )


def _load_sglang_cuda_backend() -> tuple[Any, Any]:
    try:
        import torch
        from sgl_kernel import fast_topk_transform_fused
    except (ImportError, OSError, RuntimeError) as exc:
        raise ProfilerNotImplemented(
            "dsa_topk_prefill:sglang_cuda requires the SGLang environment"
        ) from exc
    if not callable(fast_topk_transform_fused):
        raise ProfilerNotImplemented("sgl_kernel.fast_topk_transform_fused is not callable")
    return torch, fast_topk_transform_fused


@dataclass(frozen=True)
class _SglangPagedExtras:
    lengths: Any
    src_page_table: Any
    cu_seqlens_q: Any


def _build_sglang_paged_extras(
    torch: Any,
    operands: _DsaTopkPrefillOperands,
    *,
    num_queries: int,
    num_keys: int,
    device: str,
) -> _SglangPagedExtras:
    lengths = operands.row_ends - operands.row_starts
    src_page_table = torch.arange(num_keys, dtype=torch.int32, device=device).unsqueeze(0)
    cu_seqlens_q = torch.tensor([0, num_queries], dtype=torch.int32, device=device)
    return _SglangPagedExtras(
        lengths=lengths.contiguous(),
        src_page_table=src_page_table,
        cu_seqlens_q=cu_seqlens_q,
    )


def _launch_sglang_topk(
    callable_: Any,
    operands: _DsaTopkPrefillOperands,
    extras: _SglangPagedExtras,
    *,
    top_k: int,
) -> Any:
    """Forward the exact public SGLang wrapper arguments used by serving."""
    return callable_(
        score=operands.logits,
        lengths=extras.lengths,
        page_table_size_1=extras.src_page_table,
        cu_seqlens_q=extras.cu_seqlens_q,
        topk=top_k,
        row_starts=operands.row_starts,
    )


def _logical_bytes(
    *,
    num_queries: int,
    num_keys: int,
    top_k: int,
    queries_per_key: int = 1,
) -> int:
    """Return semantic logical traffic, excluding padding and intermediates."""
    if min(num_queries, num_keys, top_k) <= 0:
        raise ValueError("logical-byte dimensions must be > 0")
    check_causal_tail(num_queries, num_keys, queries_per_key)
    sum_valid_span_lengths = sum(causal_ends(num_queries, num_keys, queries_per_key))
    return 4 * sum_valid_span_lengths + 8 * num_queries + 4 * num_queries * top_k


def profile_dsa_topk_prefill_torch(
    num_queries: int,
    num_keys: int,
    num_sequences: int,
    top_k: int,
    logits_row_stride: int,
    logits_dtype: DType | str,
    index_dtype: str,
    span_mode: str,
    queries_per_key: int | None = None,
) -> ComputeMetrics:
    """Profile the complete Torch prefill DSA top-k semantic composite."""
    (
        num_queries,
        num_keys,
        _num_sequences,
        top_k,
        logits_row_stride,
        _logits_dtype,
        _index_dtype,
        _span_mode,
    ) = _validate_args(
        num_queries,
        num_keys,
        num_sequences,
        top_k,
        logits_row_stride,
        logits_dtype,
        index_dtype,
        span_mode,
        queries_per_key=queries_per_key,
    )
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "torch is required for the torch dsa_topk_prefill backend"
        ) from exc

    try:
        operands = _build_operands(
            torch,
            num_queries=num_queries,
            num_keys=num_keys,
            top_k=top_k,
            logits_row_stride=logits_row_stride,
            device="cuda",
            queries_per_key=queries_per_key or 1,
        )

        def kernel() -> Any:
            return _torch_composite(operands)

        # Rows no longer than top_k are only copied.
        time_ms = Timer.cupti(kernel, warmup=5, copies=COUNT_COPIES)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
        # Logical traffic counts valid FP32 logits, two int32 span values per
        # row, and all int32 output writes. It excludes padded columns, Torch
        # intermediates, and physical memory transactions.
        logical_bytes = _logical_bytes(
            num_queries=num_queries,
            num_keys=num_keys,
            top_k=top_k,
            queries_per_key=queries_per_key or 1,
        )
        bandwidth_gbps = logical_bytes / (time_ms / 1000.0) / 1e9 if time_ms > 0 else 0.0
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=0.0,
            memory_bandwidth_gbps=float(bandwidth_gbps),
            energy_j=float(energy_j),
        )
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc


def profile_dsa_topk_prefill_vllm_cuda(
    num_queries: int,
    num_keys: int,
    num_sequences: int,
    top_k: int,
    logits_row_stride: int,
    logits_dtype: DType | str,
    index_dtype: str,
    span_mode: str,
    queries_per_key: int | None = None,
) -> ComputeMetrics:
    """Profile vLLM's one-launch production prefill DSA top-k kernel."""
    (
        num_queries,
        num_keys,
        _num_sequences,
        top_k,
        logits_row_stride,
        _logits_dtype,
        _index_dtype,
        _span_mode,
    ) = _validate_vllm_args(
        num_queries,
        num_keys,
        num_sequences,
        top_k,
        logits_row_stride,
        logits_dtype,
        index_dtype,
        span_mode,
        queries_per_key=queries_per_key,
    )
    torch, top_k_per_row_prefill = _load_vllm_cuda_backend()

    try:
        operands = _build_operands(
            torch,
            num_queries=num_queries,
            num_keys=num_keys,
            top_k=top_k,
            logits_row_stride=logits_row_stride,
            device="cuda",
            queries_per_key=queries_per_key or 1,
        )

        def kernel() -> None:
            top_k_per_row_prefill(
                operands.logits,
                operands.row_starts,
                operands.row_ends,
                operands.out,
                num_queries,
                operands.logits.stride(0),
                operands.logits.stride(1),
                top_k,
            )

        # Compile/initialize the exact shape before the formal kernel-only
        # capture. The callable itself contains only the custom-op invocation.
        kernel()
        torch.cuda.synchronize()
        time_ms = Timer.cupti(kernel, kernel_name=_VLLM_KERNEL_NAME)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)

        # Same semantic accounting as the Torch backend: valid FP32 logits,
        # two int32 span values per row, and all int32 output slots. Padded
        # columns, the excluded outer fill, and physical transactions are not
        # logical traffic for this launch.
        logical_bytes = _logical_bytes(
            num_queries=num_queries,
            num_keys=num_keys,
            top_k=top_k,
            queries_per_key=queries_per_key or 1,
        )
        bandwidth_gbps = logical_bytes / (time_ms / 1000.0) / 1e9 if time_ms > 0 else 0.0
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=0.0,
            memory_bandwidth_gbps=float(bandwidth_gbps),
            energy_j=float(energy_j),
        )
    except (RuntimeError, OSError) as exc:
        raise KernelLaunchFailed(str(exc)) from exc


def profile_dsa_topk_prefill_sglang_cuda(
    num_queries: int,
    num_keys: int,
    num_sequences: int,
    top_k: int,
    logits_row_stride: int,
    logits_dtype: DType | str,
    index_dtype: str,
    span_mode: str,
    queries_per_key: int | None = None,
) -> ComputeMetrics:
    """Profile SGLang's fused prefill top-k and page-table transform."""
    reject_queries_per_key("dsa_topk_prefill:sglang_cuda", queries_per_key)
    (
        num_queries,
        num_keys,
        _num_sequences,
        top_k,
        logits_row_stride,
        _logits_dtype,
        _index_dtype,
        _span_mode,
    ) = _validate_args(
        num_queries,
        num_keys,
        num_sequences,
        top_k,
        logits_row_stride,
        logits_dtype,
        index_dtype,
        span_mode,
        _SGLANG_TOP_K,
    )
    torch, fast_topk_transform_fused = _load_sglang_cuda_backend()
    try:
        operands = _build_operands(
            torch,
            num_queries=num_queries,
            num_keys=num_keys,
            top_k=top_k,
            logits_row_stride=logits_row_stride,
            device="cuda",
        )
        extras = _build_sglang_paged_extras(
            torch,
            operands,
            num_queries=num_queries,
            num_keys=num_keys,
            device="cuda",
        )

        def kernel() -> Any:
            return _launch_sglang_topk(
                fast_topk_transform_fused,
                operands,
                extras,
                top_k=top_k,
            )

        kernel()
        torch.cuda.synchronize()
        time_ms = Timer.cupti(kernel, kernel_name=_SGLANG_KERNEL_NAME)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError("dsa_topk_prefill:sglang_cuda ran out of CUDA memory") from exc
    except (RuntimeError, OSError) as exc:
        raise KernelLaunchFailed(str(exc)) from exc

    logical_bytes = (
        _logical_bytes(
            num_queries=num_queries,
            num_keys=num_keys,
            top_k=top_k,
        )
        + 4 * num_queries * top_k
    )
    bandwidth_gbps = logical_bytes / (time_ms / 1000.0) / 1e9 if time_ms > 0 else 0.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(bandwidth_gbps),
        energy_j=float(energy_j),
    )
