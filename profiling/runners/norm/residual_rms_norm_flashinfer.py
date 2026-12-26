"""FlashInfer runner for residual-add RMSNorm.

The timed callable is ``flashinfer.norm.fused_add_rmsnorm`` on its default path,
which on SM100+ is the CuTe-DSL kernel (``FLASHINFER_USE_CUDA_NORM`` unset; the
runner refuses to time the CUDA fallback under this backend name). In place, like
vLLM's: the normalized rows overwrite the input and the sum the residual. Every
launch of the call is counted.
"""

from __future__ import annotations

import os

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_EPS = 1e-6
_SUPPORTED_DTYPES = frozenset({DType.BF16, DType.FP16})


def profile_residual_rms_norm_flashinfer(m: int, hidden: int, dtype: DType | str) -> ComputeMetrics:
    m, hidden, dtype = int(m), int(hidden), DType.from_value(dtype)
    if m <= 0 or hidden <= 0:
        raise ValueError(f"m and hidden must be > 0, got m={m}, hidden={hidden}")
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"flashinfer residual_rms_norm supports bf16 and fp16, got {dtype.value}")
    if os.environ.get("FLASHINFER_USE_CUDA_NORM", "0") not in ("", "0"):
        raise ProfilerNotImplemented(
            "residual_rms_norm:flashinfer times the CuTe-DSL path; unset FLASHINFER_USE_CUDA_NORM"
        )
    try:
        import flashinfer.norm as fn
        import torch

        from profiling.runners.norm.residual_rms_norm_reference import residual_rms_norm_reference
    except ImportError as exc:
        raise ProfilerNotImplemented("torch + flashinfer are required for residual_rms_norm:flashinfer") from exc

    try:
        torch_dtype = dtype.torch()
        gen = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(m, hidden, dtype=torch_dtype, device="cuda", generator=gen)
        residual = torch.randn(m, hidden, dtype=torch_dtype, device="cuda", generator=gen)
        weight = 1.0 + 0.1 * torch.randn(hidden, dtype=torch_dtype, device="cuda", generator=gen)

        y_ref, s_ref = residual_rms_norm_reference(x, residual, weight, _EPS)
        xc, rc = x.clone(), residual.clone()
        fn.fused_add_rmsnorm(xc, rc, weight, _EPS, enable_pdl=False)
        torch.testing.assert_close(rc.float(), s_ref.float(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(xc.float(), y_ref.float(), rtol=2e-2, atol=2e-2)

        # In place on zeros (weight ones) for the timed calls: repeated launches
        # cannot overflow, and the launch and memory access are unchanged.
        xz, rz = torch.zeros_like(x), torch.zeros_like(residual)
        ones = torch.ones_like(weight)

        def kernel() -> None:
            fn.fused_add_rmsnorm(xz, rz, ones, _EPS, enable_pdl=False)

        time_ms = Timer.cupti(kernel)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
        bytes_accessed = int((4 * m * hidden + hidden) * dtype.size_bytes())
        seconds = time_ms / 1000.0
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=float((5 * m * hidden + 2 * m) / seconds / 1e12) if time_ms > 0 else 0.0,
            memory_bandwidth_gbps=float(bytes_accessed / seconds / 1e9) if time_ms > 0 else 0.0,
            energy_j=float(energy_j),
        )
    except AssertionError as exc:
        raise KernelLaunchFailed(f"flashinfer fused_add_rmsnorm mismatches the reference: {exc}") from exc
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc
