"""Profile vLLM's two-width RMSNorm launch, ``fused_pre_fc_norms_split``.

Inputs are seeded bf16 rows; both outputs are checked against the reference
before timing. CUPTI counts every launch of the call.
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.norm.gemma_rms_norm_reference import gemma_rms_norm_reference

_BACKEND = "paired_rms_norm:vllm_triton"
# eps is a runtime scalar of the launch; its value does not change the time.
_EPS = 1e-6
_BF16 = 2


def profile_paired_rms_norm_vllm_triton(
    num_tokens: int, first_hidden_size: int, second_hidden_size: int, hidden_dtype: DType | str
) -> ComputeMetrics:
    widths = (first_hidden_size, second_hidden_size)
    if any(type(value) is not int or value <= 0 for value in (num_tokens, *widths)):
        raise ValueError(f"{_BACKEND} needs positive integers, got {(num_tokens, *widths)}")
    if DType.from_value(hidden_dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{_BACKEND} requires hidden_dtype=bf16, got {hidden_dtype}")
    try:
        import torch
        from vllm.kernels.triton.fused_pre_fc_norms import fused_pre_fc_norms_split
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires vLLM v0.36.0 or later") from exc

    try:
        generator = torch.Generator(device="cuda").manual_seed(0)

        def randn(*shape: int) -> torch.Tensor:
            return torch.randn(shape, device="cuda", generator=generator).to(torch.bfloat16)

        inputs = [randn(num_tokens, width) for width in widths]
        weights = [0.1 * randn(width) for width in widths]

        def launch() -> tuple[torch.Tensor, torch.Tensor]:
            return fused_pre_fc_norms_split(*inputs, *weights, _EPS)

        for actual, x, weight in zip(launch(), inputs, weights, strict=True):
            expected = gemma_rms_norm_reference(torch, x, weight, _EPS)
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        time_ms = Timer.cupti(launch, warmup=3)
        energy_j = Energy.perf(launch, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except AssertionError:
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc
    seconds = time_ms / 1000.0
    logical_bytes = _BF16 * (2 * num_tokens + 1) * sum(widths)
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(logical_bytes / seconds / 1e9) if seconds > 0 else 0.0,
        energy_j=float(energy_j),
    )


__all__ = ["profile_paired_rms_norm_vllm_triton"]
