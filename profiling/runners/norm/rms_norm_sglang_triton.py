"""SGLang's Triton RMSNorm of contiguous bf16 rows, in place (``rms_norm``, backend ``sglang_triton``).

The call is ``sglang.kernels.ops.layernorm.fused_rmsnorm.fused_rmsnorm(rows, weight, eps, inplace=True)``
with an fp32 weight and no residual: how ``srt/models/ergo.py`` (``_rms_norm_rows_``) normalizes
the q and k heads. One launch, ``fused_rmsnorm_kernel``, one Triton program per row.
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_EPS = 1e-12  # the checkpoint's rms_norm_eps where SGLang launches this kernel
_KERNEL_NAME = "fused_rmsnorm_kernel"


def profile_rms_norm_sglang_triton(m: int, hidden: int, dtype: DType | str) -> ComputeMetrics:
    m, hidden, dtype = int(m), int(hidden), DType.from_value(dtype)
    if m <= 0 or hidden <= 0:
        raise ValueError(f"m and hidden must be > 0, got m={m}, hidden={hidden}")
    if dtype is not DType.BF16:
        raise ValueError(f"sglang_triton rms_norm supports only bf16, got {dtype.value}")
    try:
        import torch
        from sglang.kernels.ops.layernorm.fused_rmsnorm import fused_rmsnorm
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "the rms_norm sglang_triton backend needs SGLang with kernels.ops.layernorm.fused_rmsnorm"
        ) from exc

    try:
        generator = torch.Generator(device="cuda").manual_seed(17)
        rows = torch.randn((m, hidden), dtype=dtype.torch(), device="cuda", generator=generator)
        weight = 1 + 0.1 * torch.randn(hidden, device="cuda", generator=generator)
        head = rows[: min(m, 4096)].float()
        expected = head / torch.sqrt(head.square().mean(-1, keepdim=True) + _EPS) * weight

        def kernel() -> None:
            fused_rmsnorm(rows, weight, _EPS, inplace=True)

        kernel()
        torch.testing.assert_close(
            rows[: len(head)].float(), expected.to(rows.dtype).float(), rtol=1e-2, atol=1e-6
        )

        time_ms = Timer.cupti(kernel, warmup=5, kernel_name=_KERNEL_NAME)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc

    # As vllm_cuda counts them, with this kernel's fp32 weight.
    nbytes = 2 * m * hidden * dtype.size_bytes() + 4 * hidden
    flops = 4 * m * hidden + 2 * m
    return ComputeMetrics(
        time_ms=time_ms,
        tflops=flops / (time_ms * 1e9),
        memory_bandwidth_gbps=nbytes / (time_ms * 1e6),
        energy_j=energy_j,
    )
