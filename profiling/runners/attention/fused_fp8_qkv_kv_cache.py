"""Time SGLang's fused E4M3 query conversion and K/V writes."""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics


def build_fused_store(
    torch: Any, device: Any, kernel: Any, tokens: int, hq: int, hkv: int, dim: int
) -> tuple[Any, Any]:
    """Use strided slices of a BF16 projection and shuffled physical pages."""
    rng = torch.Generator(device=device).manual_seed(0x7A77)
    projection = torch.randn(
        (tokens, hq + 2 * hkv, dim), dtype=torch.bfloat16, device=device, generator=rng
    )
    q, k, v = projection.split((hq, hkv, hkv), dim=1)
    pages = (tokens + 63) // 64
    physical = torch.randperm(pages, device=device, generator=rng) + 1
    slots = (64 * physical[:, None] + torch.arange(64, device=device)).flatten()[:tokens]
    fp8 = torch.float8_e4m3fn
    keys = torch.zeros(((pages + 1) * 64, hkv, dim), device=device, dtype=fp8)
    values = torch.zeros_like(keys)
    scale = torch.ones(1, dtype=torch.float32, device=device)

    def run() -> Any:
        return kernel(q, k, v, keys, values, slots, scale, scale)

    def check(out: Any) -> None:
        # Values are sampled near zero so no finite E4M3 saturation is required.
        if out.dtype != fp8 or not torch.equal(
            out.view(torch.uint8), q.flatten(1).to(fp8).view(torch.uint8)
        ):
            raise KernelLaunchFailed("fused_fp8_qkv_kv_cache: incorrect FP8 query")
        for name, pool, source in (("K", keys, k), ("V", values, v)):
            expected = torch.zeros_like(pool, dtype=torch.uint8)
            expected.index_copy_(0, slots, source.to(fp8).view(torch.uint8))
            if not torch.equal(pool.view(torch.uint8), expected):
                raise KernelLaunchFailed(f"fused_fp8_qkv_kv_cache: incorrect {name} pool")

    return run, check


def profile_fused_fp8_qkv_kv_cache(
    num_tokens: int, num_qo_heads: int, num_kv_heads: int, head_dim: int, dtype: DType
) -> ComputeMetrics:
    if min(num_tokens, num_qo_heads, num_kv_heads, head_dim) < 1:
        raise ValueError("expected positive token, head and dimension counts")
    if dtype != DType.BF16:
        raise ProfilerNotImplemented("fused_fp8_qkv_kv_cache requires BF16 inputs")
    try:
        import torch
        from sglang.kernels.ops.kvcache.fused_fp8_qkv_kv_cache import fused_fp8_qkv_kv_cache
    except ImportError as exc:
        raise ProfilerNotImplemented("requires SGLang's fused_fp8_qkv_kv_cache") from exc
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        run, check = build_fused_store(
            torch, device, fused_fp8_qkv_kv_cache, num_tokens, num_qo_heads, num_kv_heads, head_dim
        )
        check(run())
        time_ms = Timer.cupti(run, kernel_name=None, interval_union=True)
        energy_j = Energy.perf(run, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError("fused_fp8_qkv_kv_cache ran out of CUDA memory") from exc
    width = (num_qo_heads + 2 * num_kv_heads) * head_dim
    return ComputeMetrics(
        time_ms=time_ms,
        tflops=2 * num_tokens * num_kv_heads * head_dim / (time_ms * 1e9),
        memory_bandwidth_gbps=num_tokens * (3 * width + 8) / (time_ms * 1e6),
        energy_j=energy_j,
    )
