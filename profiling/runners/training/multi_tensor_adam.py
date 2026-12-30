"""Profile one AdamW step as ``torch.optim.AdamW(fused=True)`` runs it: ``torch._fused_adamw_``.

The optimizer increments the step counters (``torch._foreach_add_``) before the fused
kernel; that one-element launch is not part of this kind.
"""

from __future__ import annotations

from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "multi_tensor_adam:torch_fused"
# TorchTitan's default AdamW hyperparameters (torchtitan/config/job_config.py Optimizer).
_LEARNING_RATE = 8e-4
_BETA1 = 0.9
_BETA2 = 0.95
_WEIGHT_DECAY = 0.1
_EPSILON = 1e-8
# Read gradient, parameter and both moments; write parameter and both moments; all fp32.
_BYTES_PER_ELEMENT = 7 * 4
_CHECK_ELEMENTS = 4096


def validate_args(num_elements: int) -> None:
    if type(num_elements) is not int or num_elements <= 0:
        raise ValueError(f"num_elements must be a positive integer, got {num_elements!r}")


def expected_first_step(parameter, gradient, exp_avg, exp_avg_sq):
    """AdamW at step 1, in fp32 on the CPU: the independent oracle."""
    exp_avg = _BETA1 * exp_avg + (1 - _BETA1) * gradient
    exp_avg_sq = _BETA2 * exp_avg_sq + (1 - _BETA2) * gradient * gradient
    corrected_avg = exp_avg / (1 - _BETA1)
    corrected_sq = exp_avg_sq / (1 - _BETA2)
    parameter = parameter * (1 - _LEARNING_RATE * _WEIGHT_DECAY)
    return parameter - _LEARNING_RATE * corrected_avg / (corrected_sq.sqrt() + _EPSILON)


def profile_multi_tensor_adam_torch_fused(num_elements: int) -> ComputeMetrics:
    validate_args(num_elements)
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires Torch") from exc

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(53)
        parameter = torch.randn(
            num_elements, dtype=torch.float32, device=device, generator=generator
        )
        gradient = torch.randn(
            num_elements, dtype=torch.float32, device=device, generator=generator
        )
        exp_avg = torch.zeros(num_elements, dtype=torch.float32, device=device)
        exp_avg_sq = torch.zeros(num_elements, dtype=torch.float32, device=device)
        state_step = torch.ones((), dtype=torch.float32, device=device)

        def kernel():
            torch._fused_adamw_(
                [parameter],
                [gradient],
                [exp_avg],
                [exp_avg_sq],
                [],
                [state_step],
                lr=_LEARNING_RATE,
                beta1=_BETA1,
                beta2=_BETA2,
                weight_decay=_WEIGHT_DECAY,
                eps=_EPSILON,
                amsgrad=False,
                maximize=False,
            )

        checked = min(num_elements, _CHECK_ELEMENTS)
        expected = expected_first_step(
            parameter[:checked].cpu(),
            gradient[:checked].cpu(),
            exp_avg[:checked].cpu(),
            exp_avg_sq[:checked].cpu(),
        )
        kernel()
        torch.cuda.synchronize()
        torch.testing.assert_close(parameter[:checked].cpu(), expected, atol=1e-6, rtol=1e-5)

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


__all__ = ["profile_multi_tensor_adam_torch_fused"]
