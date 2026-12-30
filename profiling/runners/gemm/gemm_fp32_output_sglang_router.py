"""Profile SGLang's BF16-input, FP32-output GEMMs.

``sglang_linear_bf16_fp32`` is ``linear_bf16_fp32(x, weight)`` at every row count, as the model
code calls it outside the MoE router. ``sglang_router_auto`` is the router's own dispatch
(python/sglang/srt/models/deepseek_v2.py, MoEGate.forward): ``tiny_gemm_bf16`` up to
``tiny_router_gemm_max_tokens(...)`` rows, else the same function. The threshold comes from
SGLang's helper, so the runner cannot disagree with the pinned checkout.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from profiling.db.args import DType
from profiling.profilers.copies import COUNT_COPIES
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_ROUTER = "gemm_fp32_output:sglang_router_auto"
_LINEAR = "gemm_fp32_output:sglang_linear_bf16_fp32"
_CHECK_ROWS = 256


def _linear_call(hidden: Any, weight: Any) -> Callable[[], Any]:
    from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32

    return partial(linear_bf16_fp32, hidden, weight)


def _router_call(hidden: Any, weight: Any) -> Callable[[], Any]:
    import torch
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
    from sglang.srt.models.deepseek_common.utils import tiny_router_gemm_max_tokens

    n, k = weight.shape
    if hidden.shape[0] <= tiny_router_gemm_max_tokens(
        num_experts=n, hidden_size=k, weight_dtype=weight.dtype
    ):
        return partial(tiny_gemm_bf16, hidden, weight, out_dtype=torch.float32)
    return _linear_call(hidden, weight)


def _check_output(torch: Any, actual: Any, hidden: Any, weight: Any) -> None:
    if actual.dtype is not torch.float32:
        raise AssertionError(f"expected FP32 output, got {actual.dtype}")
    m = hidden.shape[0]
    rows = torch.linspace(0, m - 1, min(m, _CHECK_ROWS), device=hidden.device)
    rows = rows.round().long().unique()
    expected = hidden[rows].float() @ weight.float().T
    torch.testing.assert_close(actual[rows], expected, atol=0.002, rtol=0.01)


def _profile(
    backend: str,
    pick_call: Callable[[Any, Any], Callable[[], Any]],
    m: int,
    n: int,
    k: int,
    input_dtype: DType | str,
) -> ComputeMetrics:
    for name, value in (("m", m), ("n", n), ("k", k)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if DType.from_value(input_dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{backend} requires input_dtype=bf16")

    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{backend} requires the SGLang environment") from exc

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(31)
        hidden = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=generator)
        weight = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=generator)
        launch = pick_call(hidden, weight)
        _check_output(torch, launch(), hidden, weight)
        # At some shapes cuBLASLt fills a workspace first.
        time_ms = Timer.cupti(launch, interval_union=True, copies=COUNT_COPIES)
        energy_j = Energy.perf(launch, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{backend} ran out of CUDA memory") from exc
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{backend} requires the SGLang environment") from exc
    except ProfilerNotImplemented:
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{backend} failed: {exc}") from exc

    elapsed_s = time_ms / 1000.0
    flops = 2 * m * n * k
    logical_bytes = 2 * m * k + 2 * n * k + 4 * m * n
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=float(flops / elapsed_s / 1e12 if elapsed_s else 0.0),
        memory_bandwidth_gbps=float(logical_bytes / elapsed_s / 1e9 if elapsed_s else 0.0),
        energy_j=float(energy_j),
    )


def profile_gemm_fp32_output_sglang_router(
    m: int, n: int, k: int, input_dtype: DType | str
) -> ComputeMetrics:
    return _profile(_ROUTER, _router_call, m, n, k, input_dtype)


def profile_gemm_fp32_output_sglang_linear(
    m: int, n: int, k: int, input_dtype: DType | str
) -> ComputeMetrics:
    return _profile(_LINEAR, _linear_call, m, n, k, input_dtype)


__all__ = [
    "profile_gemm_fp32_output_sglang_linear",
    "profile_gemm_fp32_output_sglang_router",
]
