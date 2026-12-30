"""Profile the linear-layer weight gradient with fp32 accumulation, as cuBLAS runs it.

Transformer Engine's ``Linear`` backward with ``fuse_wgrad_accumulation`` (Megatron-LM's
gradient-accumulation fusion) calls ``general_gemm(input, grad_output, layout="NT",
out=main_grad, accumulate=True)``: one cuBLASLt GEMM, bf16 operands, fp32 C with beta = 1.
``torch.addmm(main_grad, output_grad.t(), input, out_dtype=float32, out=main_grad)`` issues
the same cuBLAS GEMM in place, so the runner times that call.
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "gemm_wgrad:torch_cublas"
_DTYPES = frozenset({DType.BF16, DType.FP16})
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
    # bf16 operands once, the fp32 gradient read and written once.
    return (m * n + m * k) * int(element_type.size_bytes()) + 2 * 4 * n * k


def accumulate(torch, main_grad, output_grad, layer_input):
    """The measured call: main_grad += output_gradᵀ · input, in place, fp32 output."""
    return torch.addmm(
        main_grad, output_grad.t(), layer_input, out_dtype=torch.float32, out=main_grad
    )


def profile_gemm_wgrad_torch_cublas(m: int, n: int, k: int, dtype: DType | str) -> ComputeMetrics:
    element_type = validate_args(m, n, k, dtype)
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires Torch") from exc

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(43)
        torch_dtype = element_type.torch()
        output_grad = torch.randn((m, n), dtype=torch_dtype, device=device, generator=generator)
        layer_input = torch.randn((m, k), dtype=torch_dtype, device=device, generator=generator)
        main_grad = torch.randn((n, k), dtype=torch.float32, device=device, generator=generator)

        def kernel():
            return accumulate(torch, main_grad, output_grad, layer_input)

        # Independent check on a block: previous gradient plus a CPU fp32 product.
        rows, columns = min(n, _CHECK_ROWS), min(k, _CHECK_COLUMNS)
        before = main_grad[:rows, :columns].cpu()
        result = kernel()
        torch.cuda.synchronize()
        if result.data_ptr() != main_grad.data_ptr() or result.dtype is not torch.float32:
            raise AssertionError(
                f"{_BACKEND} did not accumulate into the fp32 main gradient in place"
            )
        expected = (
            before
            + output_grad[:, :rows].cpu().float().t() @ layer_input[:, :columns].cpu().float()
        )
        torch.testing.assert_close(
            main_grad[:rows, :columns].cpu(), expected, atol=0.01 * m**0.5, rtol=0.01
        )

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


__all__ = ["profile_gemm_wgrad_torch_cublas"]
