"""Profile the linear-layer input gradient as cuBLAS runs it: ``torch.mm(output_grad, weight)``.

Transformer Engine's ``Linear`` backward (``general_gemm(weight, grad_output, layout="NN")``)
and PyTorch's ``nn.Linear`` backward (``grad_output.mm(weight)``) both issue one cuBLAS NN
GEMM over the row-major ``[n, k]`` weight. The runner times that call.
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "gemm_dgrad:torch_cublas"
_DTYPES = frozenset({DType.BF16, DType.FP16})
# The correctness check compares this many leading rows and columns against a CPU product.
_CHECK_ROWS = 64
_CHECK_COLUMNS = 64


def validate_args(m: int, n: int, k: int, dtype: DType | str) -> DType:
    for name, value in (("m", m), ("n", n), ("k", k)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    element_type = DType.from_value(dtype)
    if element_type not in _DTYPES:
        raise ProfilerNotImplemented(f"{_BACKEND} supports bf16 and fp16, got {element_type.value}")
    return element_type


def logical_bytes(m: int, n: int, k: int, element_type: DType) -> int:
    return (m * n + n * k + m * k) * int(element_type.size_bytes())


def profile_gemm_dgrad_torch_cublas(m: int, n: int, k: int, dtype: DType | str) -> ComputeMetrics:
    element_type = validate_args(m, n, k, dtype)
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires Torch") from exc

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(41)
        torch_dtype = element_type.torch()
        output_grad = torch.randn((m, n), dtype=torch_dtype, device=device, generator=generator)
        weight = torch.randn((n, k), dtype=torch_dtype, device=device, generator=generator)

        def kernel():
            return torch.mm(output_grad, weight)

        # Independent check on a block: CPU fp32 product of the same rows and columns.
        input_grad = kernel()
        torch.cuda.synchronize()
        rows, columns = min(m, _CHECK_ROWS), min(k, _CHECK_COLUMNS)
        expected = output_grad[:rows].cpu().float() @ weight[:, :columns].cpu().float()
        torch.testing.assert_close(
            input_grad[:rows, :columns].cpu().float(), expected, atol=0.05 * n**0.5, rtol=0.02
        )
        del input_grad

        time_ms = Timer.cupti(kernel, interval_union=True)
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
        tflops=float(2 * m * n * k / seconds / 1e12 if seconds else 0.0),
        memory_bandwidth_gbps=float(
            logical_bytes(m, n, k, element_type) / seconds / 1e9 if seconds else 0.0
        ),
        energy_j=float(energy_j),
    )


__all__ = ["profile_gemm_dgrad_torch_cublas"]
