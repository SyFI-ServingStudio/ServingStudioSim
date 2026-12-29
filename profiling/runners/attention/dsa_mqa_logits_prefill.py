"""Torch profiling runner for GLM-5.2's prefill DSA MQA logits.

The timed callable is a semantic Torch composite, not the production
DeepGEMM kernel. Scheduled-work accounting follows the latter's two-query and
256-key tiles while excluding Torch intermediates and physical transactions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention._dsa_causal_tail import causal_ends, check_causal_tail
from profiling.runners.attention.dsa_compressed_mqa_logits_prefill_deepgemm import (
    check_deepgemm_mqa_logits_shape,
    require_deepgemm_mqa_logits_heads,
)
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_NUM_SEQUENCES = 1
_Q_DTYPE = DType.FP8_E4M3
_K_DTYPE = DType.FP8_E4M3
_K_SCALE_DTYPE = DType.FP32
_WEIGHT_DTYPE = DType.FP32
_OUTPUT_DTYPE = DType.FP32
_DEEPGEMM_LABEL = "dsa_mqa_logits_prefill deepgemm_fp8"
_SPAN_MODE = "single_causal_tail"
_QUERY_TILE = 2
_KEY_TILE = 256
# The CUPTI name filter. DeepGEMM names the kernel per arch: sm90_fp8_mqa_logits
# on Hopper, sm100_mqa_logits on Blackwell (the fp8/fp4 kernel vLLM's
# fp8_fp4_mqa_logits launches). This call launches no other *_mqa_logits kernel.
_DEEPGEMM_KERNEL_NAME = "_mqa_logits"
_FP8_E4M3_MAX = 448.0
_OPERAND_SEED = 0


# The BF16 indexer's keys have no scale.
BF16_BYTES = {"element_bytes": 2, "key_scale_bytes": 0}


@dataclass(frozen=True)
class _DsaMqaLogitsPrefillOperands:
    q: Any
    k: Any
    k_scale: Any
    weights: Any
    k_start: Any
    k_end: Any
    valid_mask: Any


def _validate_args(
    num_queries: int,
    num_keys: int,
    num_sequences: int,
    num_heads: int,
    head_dim: int,
    q_dtype: DType | str,
    k_dtype: DType | str,
    k_scale_dtype: DType | str,
    weight_dtype: DType | str,
    output_dtype: DType | str,
    span_mode: str,
    clean_logits: bool,
    queries_per_key: int | None = None,
    *,
    backend: str = "torch",
) -> tuple[int, int, int, int, int, DType, DType, DType, DType, DType, str, bool]:
    num_queries = int(num_queries)
    num_keys = int(num_keys)
    num_sequences = int(num_sequences)
    num_heads = int(num_heads)
    head_dim = int(head_dim)
    q_dtype = DType.from_value(q_dtype)
    k_dtype = DType.from_value(k_dtype)
    k_scale_dtype = DType.from_value(k_scale_dtype)
    weight_dtype = DType.from_value(weight_dtype)
    output_dtype = DType.from_value(output_dtype)
    span_mode = str(span_mode)

    check_causal_tail(num_queries, num_keys, queries_per_key)
    if num_sequences != _NUM_SEQUENCES:
        raise ValueError(f"dsa_mqa_logits_prefill requires num_sequences=1, got {num_sequences}")
    if num_heads <= 0 or head_dim <= 0:
        raise ValueError(f"num_heads and head_dim must be > 0, got ({num_heads}, {head_dim})")
    if backend == "deepgemm_fp8":
        # The per-arch head check happens on the device.
        check_deepgemm_mqa_logits_shape(_DEEPGEMM_LABEL, num_heads, head_dim)
    if q_dtype is not _Q_DTYPE or k_dtype is not _K_DTYPE:
        raise ValueError(
            "dsa_mqa_logits_prefill requires "
            "q_dtype=k_dtype=fp8_e4m3, "
            f"got {q_dtype.value} and {k_dtype.value}"
        )
    if (
        k_scale_dtype is not _K_SCALE_DTYPE
        or weight_dtype is not _WEIGHT_DTYPE
        or output_dtype is not _OUTPUT_DTYPE
    ):
        raise ValueError(
            "dsa_mqa_logits_prefill requires "
            "k_scale_dtype=weight_dtype=output_dtype=fp32, got "
            f"{k_scale_dtype.value}, {weight_dtype.value}, and "
            f"{output_dtype.value}"
        )
    if span_mode != _SPAN_MODE:
        raise ValueError(
            f"dsa_mqa_logits_prefill requires span_mode='{_SPAN_MODE}', got {span_mode!r}"
        )
    if not isinstance(clean_logits, bool):
        raise TypeError("clean_logits must be a bool")
    if clean_logits:
        raise ValueError("dsa_mqa_logits_prefill requires clean_logits=false")

    return (
        num_queries,
        num_keys,
        num_sequences,
        num_heads,
        head_dim,
        q_dtype,
        k_dtype,
        k_scale_dtype,
        weight_dtype,
        output_dtype,
        span_mode,
        clean_logits,
    )


def _load_deepgemm_backend() -> tuple[Any, Any]:
    """Load the pinned DeepGEMM measurement provider in the worker process."""
    try:
        import torch
        from vllm.utils import deep_gemm
    except (ImportError, OSError) as exc:
        raise ProfilerNotImplemented(
            "the instrumented vLLM/DeepGEMM environment is required for "
            "dsa_mqa_logits_prefill:deepgemm_fp8"
        ) from exc

    try:
        supported = deep_gemm.is_deep_gemm_supported()
    except (RuntimeError, OSError) as exc:
        raise ProfilerNotImplemented(
            "DeepGEMM support could not be initialized for dsa_mqa_logits_prefill:deepgemm_fp8"
        ) from exc
    if not supported:
        raise ProfilerNotImplemented(
            "DeepGEMM is unavailable or unsupported for dsa_mqa_logits_prefill:deepgemm_fp8"
        )
    if _mqa_logits_entry_point(deep_gemm) is None:
        raise ProfilerNotImplemented(
            "vllm.utils.deep_gemm exposes neither fp8_mqa_logits nor fp8_fp4_mqa_logits"
        )
    return torch, deep_gemm


def _mqa_logits_entry_point(deep_gemm: Any) -> Any:
    """The fork renamed `fp8_mqa_logits` to `fp8_fp4_mqa_logits` when it unified
    the FP8 and MXFP4 dispatch behind a tuple-typed `q`. Both names reach the
    same architecture-specific `fp8_mqa_logits` kernel on the FP8 path, so
    accept either and let the caller adapt the argument shape."""
    for name in ("fp8_mqa_logits", "fp8_fp4_mqa_logits"):
        entry_point = getattr(deep_gemm, name, None)
        if callable(entry_point):
            return entry_point
    return None


def _fp8_quantized(torch: Any, values: Any) -> tuple[Any, Any]:
    """FP8-quantize the last dimension with a power-of-two scale per row.

    This is vLLM's indexer quantization (`indexer_k_quant_and_cache` with
    ue8m0 scales, and the query's per-token-head scale in
    `fused_indexer_q_rope_quant`): scale = 2^ceil(log2(amax / 448)).
    """
    amax = values.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / _FP8_E4M3_MAX)))
    return (values / scale).to(torch.float8_e4m3fn), scale.squeeze(-1)


def _build_operands(
    torch: Any,
    *,
    num_queries: int,
    num_keys: int,
    num_heads: int,
    head_dim: int,
    device: str,
    queries_per_key: int = 1,
) -> _DsaMqaLogitsPrefillOperands:
    """Build exact contiguous GLM tensors and causal-tail span metadata.

    Seeded standard-normal q, k and head weights, quantized as vLLM's indexer
    quantizes them; the query scale is folded into the weights as
    `fused_indexer_q_rope_quant` does. The FP8 codes span the whole E4M3 range,
    as in serving.
    """
    generator = torch.Generator(device=device).manual_seed(_OPERAND_SEED)

    def standard_normal(shape: tuple[int, ...]) -> Any:
        return torch.randn(shape, generator=generator, dtype=torch.float32, device=device)

    q, q_scale = _fp8_quantized(torch, standard_normal((num_queries, num_heads, head_dim)))
    k, k_scale = _fp8_quantized(torch, standard_normal((num_keys, head_dim)))
    weights = standard_normal((num_queries, num_heads)) * q_scale * (num_heads * head_dim) ** -0.5
    k_start = torch.zeros(num_queries, dtype=torch.int32, device=device)
    k_end = torch.tensor(
        causal_ends(num_queries, num_keys, queries_per_key), dtype=torch.int32, device=device
    )
    key_positions = torch.arange(num_keys, dtype=torch.int32, device=device)
    valid_mask = (key_positions.unsqueeze(0) >= k_start.unsqueeze(1)) & (
        key_positions.unsqueeze(0) < k_end.unsqueeze(1)
    )
    return _DsaMqaLogitsPrefillOperands(
        q=q,
        k=k,
        k_scale=k_scale,
        weights=weights,
        k_start=k_start,
        k_end=k_end,
        valid_mask=valid_mask,
    )


def _prepare_deepgemm_call(deep_gemm: Any, operands: _DsaMqaLogitsPrefillOperands) -> Any:
    """Adapt legacy/unified query forms and return the exact timed callable.

    A caller with its own query passes ``kernel(query, weights)`` in the same form.
    """
    import inspect

    import torch

    entry_point = _mqa_logits_entry_point(deep_gemm)
    unified = getattr(entry_point, "__name__", "") == "fp8_fp4_mqa_logits"
    params = inspect.signature(entry_point).parameters
    weights, k_scale, q_scale = operands.weights, operands.k_scale, None
    use_mx = getattr(deep_gemm, "mqa_logits_use_mx_scales", None)
    if unified and callable(use_mx) and use_mx():
        # SM100 forks take MX-scaled inputs only: the FP8 query keeps its scale
        # folded into the weights with unit UE8M0 scales, and each key's
        # power-of-two scale is four equal UE8M0 bytes (`mqa_logits_mx_inputs`).
        q_scale, weights = deep_gemm.mqa_logits_mx_inputs(
            operands.q, None, operands.weights, torch.float32
        )
        k_scale = ue8m0_x4(torch, operands.k_scale)
    query = (operands.q, q_scale) if unified else operands.q
    spans: list[Any] = [operands.k_start, operands.k_end]
    if "max_seqlen_k" in params:
        spans.append(int((operands.k_end - operands.k_start).max()))
    takes_kwargs = any(param.kind is param.VAR_KEYWORD for param in params.values())
    kwargs = {"clean_logits": False} if "clean_logits" in params or takes_kwargs else {}

    def kernel(query: Any = query, weights: Any = weights) -> Any:
        return entry_point(query, (operands.k, k_scale), weights, *spans, **kwargs)

    return kernel


def ue8m0_x4(torch: Any, scale: Any) -> Any:
    """Power-of-two fp32 scales as int32 words of four equal UE8M0 bytes."""
    exponent = (scale.float().contiguous().view(torch.int32) >> 23) & 0xFF
    packed = exponent.to(torch.int64) * 0x01010101
    return torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)


def _torch_composite(
    operands: _DsaMqaLogitsPrefillOperands,
) -> Any:
    """Compute the complete FP32 Torch semantic composite."""
    dot_products = operands.q.float() @ operands.k.float().T
    reduced = (dot_products.relu() * operands.weights.unsqueeze(-1)).sum(
        dim=1
    ) * operands.k_scale.unsqueeze(0)
    return reduced.masked_fill(~operands.valid_mask, float("nan"))


def _scheduled_work(
    *,
    num_queries: int,
    num_keys: int,
    num_heads: int,
    head_dim: int,
    queries_per_key: int = 1,
) -> tuple[int, int, int]:
    """Return ``(sum_w, C, nominal_flops)`` for DeepGEMM's scheduled tiles.

    Queries are paired in source two-query tiles. Each tile schedules the
    zero-based union through its greatest real causal-tail end, rounded to a
    256-key tile. An odd final tile still occupies a two-query source tile.
    """
    if min(num_queries, num_keys, num_heads, head_dim) <= 0:
        raise ValueError("scheduled-work dimensions must be > 0")
    check_causal_tail(num_queries, num_keys, queries_per_key)

    ends = causal_ends(num_queries, num_keys, queries_per_key)
    sum_w = 0
    for first_query in range(0, num_queries, _QUERY_TILE):
        final_query = min(first_query + _QUERY_TILE - 1, num_queries - 1)
        union_width = ends[final_query]
        rounded_width = ((union_width + _KEY_TILE - 1) // _KEY_TILE) * _KEY_TILE
        sum_w += rounded_width
    scheduled_cells = _QUERY_TILE * sum_w
    nominal_flops = 2 * scheduled_cells * num_heads * head_dim
    return sum_w, scheduled_cells, nominal_flops


def _logical_scheduled_bytes(
    *,
    num_queries: int,
    num_keys: int,
    num_heads: int,
    head_dim: int,
    queries_per_key: int = 1,
    element_bytes: int = 1,
    key_scale_bytes: int = 4,
) -> int:
    """Return the call's compulsory HBM traffic, excluding Torch/TMA intermediates.

    Queries, head weights and spans are read once and the scheduled logits
    written once. Keys and their scales are read once too: every two-query tile
    re-reads its key window (``head_dim * W`` bytes in all), but the one
    sequence's keys (num_keys · head_dim FP8 bytes, 31 MB at 245,760 keys) sit in
    L2 across tiles. Counting the re-reads put the B200 rows at ~17 TB/s, above
    HBM, which made a compute-bound kernel look bandwidth-bound.
    """
    _sum_w, scheduled_cells, _nominal_flops = _scheduled_work(
        num_queries=num_queries,
        num_keys=num_keys,
        num_heads=num_heads,
        head_dim=head_dim,
        queries_per_key=queries_per_key,
    )
    return (
        element_bytes * num_queries * num_heads * head_dim
        + element_bytes * head_dim * num_keys
        + key_scale_bytes * num_keys
        + 4 * num_queries * num_heads
        + 8 * num_queries
        + 4 * scheduled_cells
    )


def moved_bytes(
    *,
    backend: str,
    num_queries: int,
    num_keys: int,
    num_heads: int,
    head_dim: int,
    q_dtype: DType | str,
    queries_per_key: int | None = None,
    **_: Any,
) -> int:
    """The bytes a stored row's call moves, from its args alone."""
    return _logical_scheduled_bytes(
        num_queries=num_queries,
        num_keys=num_keys,
        num_heads=num_heads,
        head_dim=head_dim,
        queries_per_key=queries_per_key or 1,
        **(BF16_BYTES if DType.from_value(q_dtype) is DType.BF16 else {}),
    )


def profile_dsa_mqa_logits_prefill_torch(
    num_queries: int,
    num_keys: int,
    num_sequences: int,
    num_heads: int,
    head_dim: int,
    q_dtype: DType | str,
    k_dtype: DType | str,
    k_scale_dtype: DType | str,
    weight_dtype: DType | str,
    output_dtype: DType | str,
    span_mode: str,
    clean_logits: bool,
    queries_per_key: int | None = None,
) -> ComputeMetrics:
    """Profile the complete Torch prefill DSA-logits semantic composite."""
    (
        num_queries,
        num_keys,
        _num_sequences,
        num_heads,
        head_dim,
        _q_dtype,
        _k_dtype,
        _k_scale_dtype,
        _weight_dtype,
        _output_dtype,
        _span_mode,
        _clean_logits,
    ) = _validate_args(
        num_queries,
        num_keys,
        num_sequences,
        num_heads,
        head_dim,
        q_dtype,
        k_dtype,
        k_scale_dtype,
        weight_dtype,
        output_dtype,
        span_mode,
        clean_logits,
        queries_per_key,
    )
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "torch is required for the torch dsa_mqa_logits_prefill backend"
        ) from exc

    try:
        operands = _build_operands(
            torch,
            num_queries=num_queries,
            num_keys=num_keys,
            num_heads=num_heads,
            head_dim=head_dim,
            device="cuda",
            queries_per_key=queries_per_key or 1,
        )

        def kernel() -> Any:
            return _torch_composite(operands)

        time_ms = Timer.cuda_event(kernel, warmup=5)
        energy_j = Energy.perf(
            kernel,
            warmup=5,
            per_iter_time_ms=time_ms,
        )
        _sum_w, _scheduled_cells, nominal_flops = _scheduled_work(
            num_queries=num_queries,
            num_keys=num_keys,
            num_heads=num_heads,
            head_dim=head_dim,
            queries_per_key=queries_per_key or 1,
        )
        logical_bytes = _logical_scheduled_bytes(
            num_queries=num_queries,
            num_keys=num_keys,
            num_heads=num_heads,
            head_dim=head_dim,
            queries_per_key=queries_per_key or 1,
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


def _profile_dsa_mqa_logits_prefill_deepgemm_fp8(
    load_backend: Any,
    num_queries: int,
    num_keys: int,
    num_sequences: int,
    num_heads: int,
    head_dim: int,
    q_dtype: DType | str,
    k_dtype: DType | str,
    k_scale_dtype: DType | str,
    weight_dtype: DType | str,
    output_dtype: DType | str,
    span_mode: str,
    clean_logits: bool,
    queries_per_key: int | None = None,
) -> ComputeMetrics:
    """Shared profiling implementation for the fused DeepGEMM prefill callable."""
    (
        num_queries,
        num_keys,
        _num_sequences,
        num_heads,
        head_dim,
        _q_dtype,
        _k_dtype,
        _k_scale_dtype,
        _weight_dtype,
        _output_dtype,
        _span_mode,
        _clean_logits,
    ) = _validate_args(
        num_queries,
        num_keys,
        num_sequences,
        num_heads,
        head_dim,
        q_dtype,
        k_dtype,
        k_scale_dtype,
        weight_dtype,
        output_dtype,
        span_mode,
        clean_logits,
        queries_per_key,
        backend="deepgemm_fp8",
    )
    torch, deep_gemm = load_backend()
    require_deepgemm_mqa_logits_heads(torch, _DEEPGEMM_LABEL, num_heads)

    try:
        operands = _build_operands(
            torch,
            num_queries=num_queries,
            num_keys=num_keys,
            num_heads=num_heads,
            head_dim=head_dim,
            device="cuda",
            queries_per_key=queries_per_key or 1,
        )

        kernel = _prepare_deepgemm_call(deep_gemm, operands)

        # Compile and initialize the exact shape before formal CUPTI timing.
        kernel()
        torch.cuda.synchronize()
        time_ms = Timer.cupti(kernel, kernel_name=_DEEPGEMM_KERNEL_NAME)
        energy_j = Energy.perf(
            kernel,
            warmup=5,
            per_iter_time_ms=time_ms,
        )

        _sum_w, _scheduled_cells, nominal_flops = _scheduled_work(
            num_queries=num_queries,
            num_keys=num_keys,
            num_heads=num_heads,
            head_dim=head_dim,
            queries_per_key=queries_per_key or 1,
        )
        # This models DeepGEMM's two-query/256-key logical schedule, not
        # physical TMA transactions or intermediate/cache traffic.
        logical_bytes = _logical_scheduled_bytes(
            num_queries=num_queries,
            num_keys=num_keys,
            num_heads=num_heads,
            head_dim=head_dim,
            queries_per_key=queries_per_key or 1,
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


def profile_dsa_mqa_logits_prefill_deepgemm_fp8(**kwargs: Any) -> ComputeMetrics:
    """Profile the fused DeepGEMM FP8 prefill callable."""
    return _profile_dsa_mqa_logits_prefill_deepgemm_fp8(
        _load_deepgemm_backend,
        **kwargs,
    )
