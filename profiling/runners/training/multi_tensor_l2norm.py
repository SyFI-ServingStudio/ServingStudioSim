"""Profile the per-rank gradient norm as ``clip_grad_norm_(foreach=True)`` runs it:
``torch._foreach_norm``."""

from __future__ import annotations

from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "multi_tensor_l2norm:torch_foreach"
_BYTES_PER_ELEMENT = 4


def validate_args(num_elements: int) -> None:
    if type(num_elements) is not int or num_elements <= 0:
        raise ValueError(f"num_elements must be a positive integer, got {num_elements!r}")


def profile_multi_tensor_l2norm_torch_foreach(num_elements: int) -> ComputeMetrics:
    validate_args(num_elements)
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires Torch") from exc

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(59)
        gradient = torch.randn(
            num_elements, dtype=torch.float32, device=device, generator=generator
        )

        def kernel():
            return torch._foreach_norm([gradient], 2)

        # Independent check: a float64 sum of squares, chunked to bound the temporary.
        (norm,) = kernel()
        torch.cuda.synchronize()
        squared_sum = 0.0
        chunk = 1 << 26
        for start in range(0, num_elements, chunk):
            squared_sum += float(gradient[start : start + chunk].double().square().sum().cpu())
        torch.testing.assert_close(float(norm.cpu()), squared_sum**0.5, atol=0.0, rtol=1e-4)

        time_ms = Timer.cupti(kernel, warmup=5, kernel_name=None)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, AssertionError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    seconds = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(
            _BYTES_PER_ELEMENT * num_elements / seconds / 1e9 if seconds else 0.0
        ),
        energy_j=float(energy_j),
    )


__all__ = ["profile_multi_tensor_l2norm_torch_foreach"]
