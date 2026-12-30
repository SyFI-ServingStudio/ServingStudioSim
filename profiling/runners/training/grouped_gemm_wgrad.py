"""Profile the MoE expert weight gradient: one ``torch._grouped_mm`` over the token dimension.

TorchTitan's ``GroupedExperts`` runs ``torch._grouped_mm(x, w, offs)``; its autograd
(``derivatives.yaml``: ``_grouped_mm`` mat2 gradient) computes the weight gradient as
``torch._grouped_mm(x.t(), grad_out, offs)``, a 2-D × 2-D grouped GEMM whose offsets
split the shared token dimension. The runner times that call as TorchTitan's autograd runs it:
the output is in the input dtype (bf16). ``torch._grouped_mm`` rejects an fp32 ``out_dtype``
for bf16 operands ("output dtype must match mat_a dtype"), so an fp32 weight gradient is not
a launch this callable can make.
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "grouped_gemm_wgrad:torch"
_CHECK_COLUMNS = 32


def validate_args(
    n, k, dtype, num_local_experts, per_group_batches
) -> tuple[DType, tuple[int, ...]]:
    for name, value in (("n", n), ("k", k), ("num_local_experts", num_local_experts)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    batches = tuple(int(batch) for batch in per_group_batches)
    if len(batches) != num_local_experts:
        raise ValueError(
            f"per_group_batches has {len(batches)} entries, expected {num_local_experts}"
        )
    if any(batch < 0 for batch in batches) or sum(batches) == 0:
        raise ValueError("per_group_batches must be non-negative with a positive sum")
    element_type = DType.from_value(dtype)
    if element_type is not DType.BF16:
        raise ProfilerNotImplemented(f"{_BACKEND} supports bf16, got {element_type.value}")
    return element_type, batches


def logical_bytes(n: int, k: int, batches: tuple[int, ...], element_type: DType) -> int:
    total_rows = sum(batches)
    element_bytes = int(element_type.size_bytes())
    return total_rows * (k + n) * element_bytes + element_bytes * len(batches) * k * n


def profile_grouped_gemm_wgrad_torch(
    n: int,
    k: int,
    dtype: DType | str,
    num_local_experts: int,
    per_group_batches: tuple[int, ...] | list[int],
) -> ComputeMetrics:
    element_type, batches = validate_args(n, k, dtype, num_local_experts, per_group_batches)
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires Torch") from exc

    total_rows = sum(batches)
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(47)
        routed_input = torch.randn(
            (total_rows, k), dtype=torch.bfloat16, device=device, generator=generator
        )
        output_grad = torch.randn(
            (total_rows, n), dtype=torch.bfloat16, device=device, generator=generator
        )
        group_ends = []
        running_total = 0
        for batch in batches:
            running_total += batch
            group_ends.append(running_total)
        offsets = torch.tensor(group_ends, dtype=torch.int32, device=device)
        transposed_input = routed_input.t()

        def kernel():
            return torch._grouped_mm(transposed_input, output_grad, offs=offsets)

        # Independent check: every expert's leading columns against a CPU fp32 product.
        weight_grad = kernel()
        torch.cuda.synchronize()
        if (
            tuple(weight_grad.shape) != (num_local_experts, k, n)
            or weight_grad.dtype is not torch.bfloat16
        ):
            raise AssertionError(
                f"{_BACKEND} returned {tuple(weight_grad.shape)} {weight_grad.dtype}"
            )
        columns = min(n, _CHECK_COLUMNS)
        input_cpu = routed_input[:, :columns].cpu().float()
        grad_cpu = output_grad[:, :columns].cpu().float()
        start = 0
        for expert, end in enumerate(group_ends):
            expected = input_cpu[start:end].t() @ grad_cpu[start:end]
            actual = weight_grad[expert, :columns, :columns].cpu().float()
            torch.testing.assert_close(
                actual, expected, atol=0.01 * max(end - start, 1) ** 0.5, rtol=0.01
            )
            start = end
        del weight_grad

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
        tflops=float(2 * total_rows * n * k / seconds / 1e12 if seconds else 0.0),
        memory_bandwidth_gbps=float(
            logical_bytes(n, k, batches, element_type) / seconds / 1e9 if seconds else 0.0
        ),
        energy_j=float(energy_j),
    )


__all__ = ["profile_grouped_gemm_wgrad_torch"]
