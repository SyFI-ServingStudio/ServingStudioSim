"""Profile vLLM's LSE merge of two attention banks."""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_NAME = "attention_state_merge:vllm_triton"


def logical_bytes(num_tokens: int, num_heads: int, head_dim: int) -> int:
    return num_tokens * num_heads * (3 * 2 * head_dim + 2 * 4)


def profile_attention_state_merge_vllm_triton(
    num_tokens: int, num_heads: int, head_dim: int, dtype: DType | str
) -> ComputeMetrics:
    if min(num_tokens, num_heads, head_dim) < 1 or head_dim & (head_dim - 1):
        raise ProfilerNotImplemented(f"{_NAME} needs positive sizes and a power-of-two head_dim")
    if DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{_NAME} merges bf16 outputs")
    try:
        import torch
        from vllm.models.glm_loop.common.ops.kernels import merge_banks
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_NAME} requires vllm_nightly_env") from exc
    try:
        gen = torch.Generator(device="cuda").manual_seed(0)

        def random(*shape: int, dtype: Any) -> Any:
            return torch.randn(shape, device="cuda", generator=gen, dtype=dtype)

        rows = (num_tokens, num_heads)
        a, b = (random(*rows, head_dim, dtype=torch.bfloat16) for _ in range(2))
        a_lse, b_lse = (random(*rows, dtype=torch.float32) for _ in range(2))

        def launch() -> Any:
            return merge_banks(a, a_lse, b, b_lse)

        share = torch.sigmoid(a_lse - b_lse)[..., None]
        torch.testing.assert_close(
            launch().float(), a.float() * share + b.float() * (1 - share), atol=1e-2, rtol=1e-2
        )
        time_ms = Timer.cupti(launch)
        energy_j = Energy.perf(launch, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_NAME} ran out of GPU memory") from exc
    except Exception as exc:
        raise KernelLaunchFailed(f"{_NAME} failed: {exc}") from exc
    return ComputeMetrics(
        time_ms=float(time_ms),
        energy_j=float(energy_j),
        tflops=0.0,
        memory_bandwidth_gbps=logical_bytes(num_tokens, num_heads, head_dim) / time_ms / 1e6,
    )
