"""Profile the engines' CUDA SiLU-and-mul ops: vLLM's custom op and SGLang's activation."""

from __future__ import annotations

from collections.abc import Callable

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.elementwise.silu_and_mul_reference import silu_and_mul_reference
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics


def profile_silu_and_mul_vllm_cuda(
    num_tokens: int, hidden_dim: int, dtype: DType | str
) -> ComputeMetrics:
    """``SiluAndMul.forward_cuda``: ``torch.ops._C.silu_and_mul``."""

    def load() -> Callable:
        import torch
        import vllm._C_stable_libtorch  # noqa: F401

        op = torch.ops._C.silu_and_mul
        return lambda inputs, out: op(out, inputs)

    return _profile("silu_and_mul:vllm_cuda", load, num_tokens, hidden_dim, dtype)


def profile_silu_and_mul_sglang_cuda(
    num_tokens: int, hidden_dim: int, dtype: DType | str
) -> ComputeMetrics:
    """``sglang.srt.layers.activation.silu_and_mul``, which picks SGLang's kernel by the width."""

    def load() -> Callable:
        from sglang.srt.layers.activation import silu_and_mul

        return silu_and_mul

    return _profile("silu_and_mul:sglang_cuda", load, num_tokens, hidden_dim, dtype)


def _profile(
    name: str, load: Callable[[], Callable], num_tokens: int, hidden_dim: int, dtype: DType | str
) -> ComputeMetrics:
    """Times ``load()(inputs, out)`` after checking its result."""
    for field, value in (("num_tokens", num_tokens), ("hidden_dim", hidden_dim)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{field} must be a positive integer, got {value!r}")
    if DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{name} requires dtype=bf16, got {dtype}")
    try:
        import torch

        silu_and_mul = load()
    except (ImportError, AttributeError) as exc:
        raise ProfilerNotImplemented(f"{name} is not in this environment: {exc}") from exc

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(0)
        inputs = torch.randn(
            (num_tokens, 2 * hidden_dim), dtype=torch.bfloat16, device=device, generator=generator
        )
        out = torch.empty((num_tokens, hidden_dim), dtype=torch.bfloat16, device=device)

        def launch() -> None:
            silu_and_mul(inputs, out)

        launch()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, silu_and_mul_reference(torch, inputs), rtol=2e-2, atol=2e-2)
        time_ms = Timer.cupti(launch, kernel_name=None)
        energy_j = Energy.perf(launch, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{name} ran out of CUDA memory") from exc
    except AssertionError:
        # A reference mismatch is a wrong result, not a failed launch.
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{name} failed: {exc}") from exc

    seconds = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(6 * num_tokens * hidden_dim / seconds / 1e9),
        energy_j=float(energy_j),
    )


__all__ = ["profile_silu_and_mul_sglang_cuda", "profile_silu_and_mul_vllm_cuda"]
