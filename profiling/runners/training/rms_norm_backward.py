"""Profile RMSNorm backward as PyTorch's autograd runs it on CUDA:
``aten._fused_rms_norm_backward``.

``torch.nn.functional.rms_norm`` on a CUDA tensor dispatches to ``aten._fused_rms_norm``,
which saves rstd; its backward is ``aten._fused_rms_norm_backward`` with both the input and
the weight gradient requested. The runner runs the forward once (outside timing) for rstd.
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "rms_norm_backward:torch"
_DTYPES = frozenset({DType.BF16, DType.FP16, DType.FP32})
_EPSILON = 1e-6
_CHECK_ROWS = 64


def validate_args(m: int, hidden: int, dtype: DType | str) -> DType:
    for name, value in (("m", m), ("hidden", hidden)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    element_type = DType.from_value(dtype)
    if element_type not in _DTYPES:
        raise ProfilerNotImplemented(
            f"{_BACKEND} supports bf16, fp16 and fp32, got {element_type.value}"
        )
    return element_type


def logical_bytes(m: int, hidden: int, element_type: DType) -> int:
    # Read dy, x, w and rstd; write dx and dw.
    return (3 * m * hidden + 2 * hidden) * int(element_type.size_bytes()) + 4 * m


def reference_backward(layer_input, weight, output_grad):
    """fp32 CPU autograd of the textbook RMSNorm: the independent oracle."""
    import torch

    layer_input = layer_input.float().requires_grad_(True)
    weight = weight.float().requires_grad_(True)
    rstd = torch.rsqrt(layer_input.square().mean(dim=-1, keepdim=True) + _EPSILON)
    (layer_input * rstd * weight).backward(output_grad.float())
    return layer_input.grad, weight.grad


def profile_rms_norm_backward_torch(m: int, hidden: int, dtype: DType | str) -> ComputeMetrics:
    element_type = validate_args(m, hidden, dtype)
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires Torch") from exc

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(61)
        torch_dtype = element_type.torch()
        layer_input = torch.randn(
            (m, hidden), dtype=torch_dtype, device=device, generator=generator
        )
        weight = 1.0 + 0.1 * torch.randn(
            hidden, dtype=torch_dtype, device=device, generator=generator
        )
        output_grad = torch.randn(
            (m, hidden), dtype=torch_dtype, device=device, generator=generator
        )
        _, rstd = torch.ops.aten._fused_rms_norm(layer_input, [hidden], weight, _EPSILON)

        def kernel():
            return torch.ops.aten._fused_rms_norm_backward(
                output_grad, layer_input, [hidden], rstd, weight, [True, True]
            )

        input_grad, weight_grad = kernel()
        torch.cuda.synchronize()
        rows = min(m, _CHECK_ROWS)
        expected_input_grad, _ = reference_backward(
            layer_input[:rows].cpu(), weight.cpu(), output_grad[:rows].cpu()
        )
        tolerance = 0.02 if element_type is not DType.FP32 else 1e-4
        torch.testing.assert_close(
            input_grad[:rows].cpu().float(), expected_input_grad, atol=tolerance, rtol=tolerance
        )
        if m <= _CHECK_ROWS:
            _, expected_weight_grad = reference_backward(
                layer_input.cpu(), weight.cpu(), output_grad.cpu()
            )
            torch.testing.assert_close(
                weight_grad.cpu().float(),
                expected_weight_grad,
                atol=tolerance * m**0.5,
                rtol=tolerance,
            )
        del input_grad, weight_grad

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
            logical_bytes(m, hidden, element_type) / seconds / 1e9 if seconds else 0.0
        ),
        energy_j=float(energy_j),
    )


__all__ = ["profile_rms_norm_backward_torch"]
