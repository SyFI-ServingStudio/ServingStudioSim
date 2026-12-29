"""Profile vLLM's fused Triton sandwich gated residual RMSNorm (backend ``vllm_triton``).

Invokes the production ``torch.ops.vllm.ergo_residual_norm`` custom op (which
launches ``_residual_norm_kernel`` with one Triton program per row and
``num_warps=16``) with pre-allocated outputs outside the timed closure, verified
against an independent PyTorch fp32 reference before timing.
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "sandwich_gated_residual_rms_norm:vllm_triton"
_EPS = 1e-12
_SUPPORTED_DTYPES = frozenset({DType.BF16})
_SUPPORTED_RESIDUAL_DTYPES = frozenset({DType.FP32})


def _validate_args(
    m: int,
    hidden: int,
    dtype: DType | str,
    residual_dtype: DType | str,
    has_shared: bool,
) -> tuple[int, int, DType, DType, bool]:
    for name, value in (("m", m), ("hidden", hidden)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if type(has_shared) is not bool:
        raise ValueError(f"has_shared must be a bool, got {has_shared!r}")
    dtype = DType.from_value(dtype)
    residual_dtype = DType.from_value(residual_dtype)
    if dtype not in _SUPPORTED_DTYPES:
        raise ProfilerNotImplemented(
            f"{_BACKEND} supports only dtype=bf16, got {dtype.value}"
        )
    if residual_dtype not in _SUPPORTED_RESIDUAL_DTYPES:
        raise ProfilerNotImplemented(
            f"{_BACKEND} supports only residual_dtype=fp32, got {residual_dtype.value}"
        )
    return m, hidden, dtype, residual_dtype, has_shared


def logical_bytes(
    m: int,
    hidden: int,
    dtype: DType,
    residual_dtype: DType,
    has_shared: bool,
) -> int:
    """Logical tensor traffic: branch (+ optional shared), residual read/write,
    next_input write, and fp32 per-channel weights/coefficients."""
    act_planes = 3 if has_shared else 2
    vec_count = 5 if has_shared else 4
    act_bytes = m * hidden * act_planes * dtype.size_bytes()
    res_bytes = m * hidden * 2 * residual_dtype.size_bytes()
    vec_bytes = vec_count * hidden * 4
    return int(act_bytes + res_bytes + vec_bytes)


def logical_flops(m: int, hidden: int, has_shared: bool) -> int:
    """Nominal semantic FLOPs for optional shared RMSNorm+add, post-RMSNorm,
    gated residual update, and next pre-RMSNorm."""
    per_elem = 16 if has_shared else 11
    per_row = 9 if has_shared else 6
    return m * (per_elem * hidden + per_row)


def profile_sandwich_gated_residual_rms_norm_vllm_triton(
    m: int,
    hidden: int,
    dtype: DType | str,
    residual_dtype: DType | str,
    has_shared: bool,
) -> ComputeMetrics:
    """Profile vLLM's single-launch Triton sandwich gated residual RMSNorm."""
    m, hidden, dtype, residual_dtype, has_shared = _validate_args(
        m, hidden, dtype, residual_dtype, has_shared
    )
    try:
        import torch

        # Importing the module registers torch.ops.vllm.ergo_residual_norm.
        import vllm.models.ergo.nvidia.ops.norm as _vllm_ops  # noqa: F401
    except ImportError as exc:
        raise ProfilerNotImplemented(
            f"{_BACKEND} requires the vLLM runtime environment with _residual_norm_kernel"
        ) from exc

    from profiling.runners.norm.sandwich_gated_residual_rms_norm_reference import (
        check_sandwich_gated_residual_rms_norm,
        sandwich_gated_residual_rms_norm_reference,
    )

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(47)
        act_dtype = dtype.torch()
        res_dtype = residual_dtype.torch()

        branch = torch.randn((m, hidden), dtype=act_dtype, device=device, generator=generator)
        residual = torch.randn((m, hidden), dtype=res_dtype, device=device, generator=generator)
        if has_shared:
            shared = torch.randn(
                (m, hidden), dtype=act_dtype, device=device, generator=generator
            )
            shared_scale = 1.0 + 0.1 * torch.randn(
                (hidden,), dtype=torch.float32, device=device, generator=generator
            )
        else:
            shared = None
            shared_scale = None

        post_weight = 1.0 + 0.1 * torch.randn(
            (hidden,), dtype=torch.float32, device=device, generator=generator
        )
        next_weight = 1.0 + 0.1 * torch.randn(
            (hidden,), dtype=torch.float32, device=device, generator=generator
        )
        gate_scale = torch.randn(
            (hidden,), dtype=torch.float32, device=device, generator=generator
        )
        branch_coef = torch.sigmoid(gate_scale)
        residual_coef = torch.sqrt(torch.clamp(1.0 - branch_coef * branch_coef, min=0.0))

        residual_out = torch.empty_like(residual)
        next_input = torch.empty_like(branch)

        def launch() -> None:
            torch.ops.vllm.ergo_residual_norm(
                branch,
                shared,
                shared_scale,
                post_weight,
                branch_coef,
                residual_coef,
                residual,
                next_weight,
                _EPS,
                residual_out,
                next_input,
            )

        residual_out.fill_(float("nan"))
        next_input.fill_(float("nan"))
        launch()
        torch.cuda.synchronize()

        expected_res, expected_next = sandwich_gated_residual_rms_norm_reference(
            torch,
            branch,
            residual,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            _EPS,
            shared=shared,
            shared_scale=shared_scale,
        )
        check_sandwich_gated_residual_rms_norm(
            torch,
            residual_out,
            next_input,
            expected_res,
            expected_next,
        )
        del expected_res, expected_next

        # One Triton launch per call; Timer.cupti flushes L2 between iterations.
        time_ms = Timer.cupti(launch, warmup=3, kernel_name=None)
        energy_j = Energy.perf(launch, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except ProfilerNotImplemented:
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    seconds = time_ms / 1000.0
    bytes_moved = logical_bytes(m, hidden, dtype, residual_dtype, has_shared)
    flops = logical_flops(m, hidden, has_shared)
    bandwidth_gbps = (bytes_moved / seconds) / 1e9 if seconds > 0.0 else 0.0
    tflops = (flops / seconds) / 1e12 if seconds > 0.0 else 0.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=float(tflops),
        memory_bandwidth_gbps=float(bandwidth_gbps),
        energy_j=float(energy_j),
    )


__all__ = [
    "logical_bytes",
    "logical_flops",
    "profile_sandwich_gated_residual_rms_norm_vllm_triton",
]
