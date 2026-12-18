"""vLLM's BF16 skinny-GEMM dispatch: the ``vllm_skinny_linear`` backend of
``single_gemm``.

vLLM routes an unquantized BF16 linear whose local ``(n, k)`` weight shape has a
plan in ``skinny_gemm_plans`` through the ``cuda_skinny_unquantized_gemm`` custom
op (``model_executor/layers/utils.py``). The op looks the plan up by EXACT token
count: a listed ``m`` runs the CuTe-DSL skinny kernel, every other ``m`` (and a
shape with no plan) falls through to ``F.linear``. This runner calls the op's
implementation, ``cuda_skinny_unquantized_gemm_impl``, on the canonical ``(n, k)``
weight, so the backend choice per ``(m, n, k)`` is vLLM's own and the row prices
whichever kernel vLLM would launch.

Runs in ``vllm_env``: the pinned vLLM checkout owns the plan table and the kernel.
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics


def profile_single_gemm_vllm_skinny(
    m: int,
    n: int,
    k: int,
    dtype: DType | str,
) -> ComputeMetrics:
    if DType.from_value(dtype) is not DType.BF16:
        raise ValueError(f"vllm_skinny_linear requires dtype=bf16, got {dtype!r}")
    if int(m) < 1:
        raise ValueError(f"vllm_skinny_linear requires m >= 1, got m={m}")

    try:
        import torch
        from vllm.model_executor.layers.utils import cuda_skinny_unquantized_gemm_impl
    except ImportError as exc:
        raise ProfilerNotImplemented("vLLM is required for the vllm_skinny_linear backend") from exc

    try:
        activations = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")

        def kernel():
            return cuda_skinny_unquantized_gemm_impl(activations, weight)

        # The skinny kernel JIT-compiles on its first call; keep that out of the timing.
        kernel()
        torch.cuda.synchronize()

        # The cuBLAS fall-through can be a split-K producer plus reduction: price the
        # GPU-active union, like the torch_linear backends.
        time_ms = Timer.cupti(kernel, interval_union=True)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)

        flops = 2 * m * n * k
        tflops = (flops / (time_ms / 1000.0)) / 1e12 if time_ms > 0.0 else 0.0
        bytes_accessed = int((activations.numel() + weight.numel() + m * n) * 2)
        bandwidth_gbps = (bytes_accessed / (time_ms / 1000.0)) / 1e9 if time_ms > 0.0 else 0.0
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=float(tflops),
            memory_bandwidth_gbps=float(bandwidth_gbps),
            energy_j=float(energy_j),
        )
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc
