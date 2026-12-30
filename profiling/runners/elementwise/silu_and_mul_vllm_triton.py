"""Profile vLLM's Triton SiLU-and-mul kernels over interleaved gate/up rows."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.elementwise.silu_and_mul_reference import (
    interleaved_silu_and_mul_reference,
)
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_TOL = {"rtol": 2e-2, "atol": 2e-2}


def profile_silu_and_mul_vllm_triton(
    num_tokens: int, hidden_dim: int, dtype: DType | str
) -> ComputeMetrics:
    """``silu_and_mul_triton``: rows of [g0, u0, g1, u1, ...]."""

    def build(torch: Any, ops: Any, randn: Callable[..., Any]) -> Callable[[], Any]:
        gate_up = randn(num_tokens, 2 * hidden_dim)
        torch.testing.assert_close(
            ops.silu_and_mul_triton(gate_up),
            interleaved_silu_and_mul_reference(torch, gate_up),
            **_TOL,
        )
        return lambda: ops.silu_and_mul_triton(gate_up)

    _validate("silu_and_mul:vllm_triton", dtype, num_tokens=num_tokens, hidden_dim=hidden_dim)
    return _measure("silu_and_mul:vllm_triton", build, 6 * num_tokens * hidden_dim)


def profile_expert_weighted_silu_and_mul_vllm_triton(
    num_tokens: int, num_experts: int, hidden_dim: int, dtype: DType | str
) -> ComputeMetrics:
    """``sink_silu_mul_epilogue`` with unit expert factors, as bf16 experts call it.

    The token weights are the last columns of a wider row, as the gate-select
    kernel's output leaves them.
    """
    name = "expert_weighted_silu_and_mul:vllm_triton"
    _validate(
        name, dtype, num_tokens=num_tokens, num_experts=num_experts, hidden_dim=hidden_dim
    )
    width = num_experts * hidden_dim

    def build(torch: Any, ops: Any, randn: Callable[..., Any]) -> Callable[[], Any]:
        gate_up = randn(num_tokens, 2 * width)
        weights = randn(num_tokens, 8 + num_experts).float()[:, 8:]
        unit = torch.ones(num_experts, dtype=torch.float32, device=gate_up.device)

        def launch() -> Any:
            return ops.sink_silu_mul_epilogue(
                gate_up, unit, weights, unit, num_experts, gate_up.dtype
            )

        torch.testing.assert_close(
            launch(), interleaved_silu_and_mul_reference(torch, gate_up, weights), **_TOL
        )
        return launch

    return _measure(name, build, 6 * num_tokens * width + 4 * num_tokens * num_experts)


def _validate(name: str, dtype: DType | str, **sizes: int) -> None:
    for field, value in sizes.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{field} must be a positive integer, got {value!r}")
    if DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{name} requires dtype=bf16, got {dtype}")


def _measure(name: str, build: Callable[..., Callable[[], Any]], num_bytes: int) -> ComputeMetrics:
    """Times what ``build`` returns; ``build`` checks the kernel's values first."""
    try:
        import torch
        from vllm.models.inkling.nvidia.ops import silu_and_mul as ops
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{name} is not in this environment: {exc}") from exc

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(0)

        def randn(*shape: int) -> Any:
            return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)

        launch = build(torch, ops, randn)
        time_ms = Timer.cupti(launch, kernel_name=None)
        energy_j = Energy.perf(launch, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{name} ran out of CUDA memory") from exc
    except AssertionError:
        # A reference mismatch is a wrong result, not a failed launch.
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{name} failed: {exc}") from exc

    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(num_bytes / (time_ms / 1000.0) / 1e9),
        energy_j=float(energy_j),
    )


__all__ = [
    "profile_expert_weighted_silu_and_mul_vllm_triton",
    "profile_silu_and_mul_vllm_triton",
]
