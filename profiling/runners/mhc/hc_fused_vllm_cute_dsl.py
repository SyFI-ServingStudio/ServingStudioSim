"""Profile vLLM's fused gated-HC CuTe-DSL kernels (Qwen4Exp, upstream d38892d99d).

``hc_down_silu`` and ``hc_up_gate_mix_small_m`` replace a module's down GEMM plus
``hc_silu`` and its up GEMM plus ``hc_gate_mix`` (3 launches per module in the
decode graph). Each entry calls the public op as ``GatedResidual`` does, in the
production layout: the residual-stream input is ``[tokens, hc_mult * hidden]``, the
merged down+inject weight is ``[rank + hc_mult padded to 16, hc_mult * hidden]`` and the
up weight ``[hc_mult * hidden, rank]``. The up kernel's low-rank input is a column view
of the down projection's output, as in the model. Every call is checked against
``hc_reference`` before timing.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.mhc import hc_reference as ref

_BF16 = 2
_TOL = {"rtol": 3e-2, "atol": 3e-2}
_DOWN_PAD = 16  # GatedResidual pads rank + hc_mult rows to a multiple of 16.
_DOWN_MAX_M = 48  # cute_dsl hc_down_silu MAX_FUSED_M.
_UP_MAX_M = 32  # largest M GatedResidual sends to hc_up_gate_mix_small_m on SM100.


def _validate(backend: str, hidden_dtype: DType | str, hc_mult: int, **dims: int) -> None:
    for name, value in {**dims, "hc_mult": hc_mult}.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if DType.from_value(hidden_dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{backend} requires hidden_dtype=bf16, got {hidden_dtype}")
    if hc_mult != 4:
        raise ProfilerNotImplemented(f"{backend} is specialized to hc_mult=4, got {hc_mult}")


def _measure(
    backend: str,
    build: Callable[[Any, Callable[..., Any]], Callable[[], Any]],
    logical_bytes: int,
) -> ComputeMetrics:
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{backend} requires torch") from exc
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(0)

        def randn(*shape: int, scale: float = 1.0) -> Any:
            values = torch.randn(shape, dtype=torch.float32, device=device, generator=generator)
            return (scale * values).to(torch.bfloat16)

        launch = build(torch, randn)
        time_ms = Timer.cupti(launch, warmup=3, kernel_name=None)
        energy_j = Energy.perf(launch, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{backend} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, AssertionError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{backend} failed: {exc}") from exc
    seconds = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(logical_bytes / seconds / 1e9) if seconds > 0 else 0.0,
        energy_j=float(energy_j),
    )


def profile_hc_down_silu_vllm_cute_dsl(
    num_tokens: int, hidden_size: int, hc_mult: int, hc_lowrank: int, hidden_dtype: DType | str
) -> ComputeMetrics:
    """``hc_down_silu``: down + injection GEMM with the SiLU epilogue."""
    backend = "hc_down_silu:vllm_cute_dsl"
    _validate(
        backend,
        hidden_dtype,
        hc_mult,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        hc_lowrank=hc_lowrank,
    )
    if num_tokens > _DOWN_MAX_M:
        raise ProfilerNotImplemented(f"{backend} serves M <= {_DOWN_MAX_M}, got {num_tokens}")
    k = hc_mult * hidden_size
    if k % 8:
        raise ProfilerNotImplemented(f"{backend} needs K % 8 == 0, got {k}")
    rows = hc_lowrank + hc_mult
    padded = -(-rows // _DOWN_PAD) * _DOWN_PAD
    try:
        from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import hc_down_silu
    except ImportError as exc:
        raise ProfilerNotImplemented(
            f"{backend} requires the pinned vLLM environment with CuTe DSL"
        ) from exc

    def build(torch: Any, randn: Callable[..., Any]) -> Callable[[], Any]:
        xn, weight = randn(num_tokens, k), randn(padded, k, scale=0.02)
        low, inj = hc_down_silu(xn, weight, hc_lowrank, hc_mult)
        expected = ref.hc_down_silu_reference(torch, xn, weight, hc_lowrank, hc_mult)
        torch.testing.assert_close(low, expected[:, :hc_lowrank], **_TOL)
        torch.testing.assert_close(inj, expected[:, hc_lowrank:], **_TOL)
        return lambda: hc_down_silu(xn, weight, hc_lowrank, hc_mult)

    # Read the streams and the computed weight rows; write the low-rank and logit columns.
    return _measure(backend, build, _BF16 * (num_tokens * k + rows * k + num_tokens * rows))


def profile_hc_up_gate_mix_vllm_cute_dsl(
    num_tokens: int, hidden_size: int, hc_mult: int, hc_lowrank: int, hidden_dtype: DType | str
) -> ComputeMetrics:
    """``hc_up_gate_mix_small_m``: up GEMM, sigmoid gate and stream mean."""
    backend = "hc_up_gate_mix:vllm_cute_dsl"
    _validate(
        backend,
        hidden_dtype,
        hc_mult,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        hc_lowrank=hc_lowrank,
    )
    if num_tokens > _UP_MAX_M:
        raise ProfilerNotImplemented(f"{backend} serves M <= {_UP_MAX_M}, got {num_tokens}")
    width = hc_mult * hidden_size
    if hc_lowrank % 32 or width % 64:
        raise ProfilerNotImplemented(
            f"{backend} needs rank % 32 == 0 and width % 64 == 0, got {hc_lowrank}, {width}"
        )
    padded = -(-(hc_lowrank + hc_mult) // _DOWN_PAD) * _DOWN_PAD
    try:
        from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import (
            hc_up_gate_mix_small_m,
        )
    except ImportError as exc:
        raise ProfilerNotImplemented(
            f"{backend} requires the pinned vLLM environment with CuTe DSL"
        ) from exc

    def build(torch: Any, randn: Callable[..., Any]) -> Callable[[], Any]:
        # The low-rank rows are a column view of the down projection's padded output.
        low = randn(num_tokens, padded)[:, :hc_lowrank]
        xn, w_up = randn(num_tokens, width), randn(width, hc_lowrank, scale=0.1)
        torch.testing.assert_close(
            hc_up_gate_mix_small_m(low, xn, w_up),
            ref.hc_up_gate_mix_reference(torch, low, xn, w_up, hc_mult),
            **_TOL,
        )
        return lambda: hc_up_gate_mix_small_m(low, xn, w_up)

    logical_bytes = _BF16 * (num_tokens * (hc_lowrank + width + hidden_size) + width * hc_lowrank)
    return _measure(backend, build, logical_bytes)


__all__ = ["profile_hc_down_silu_vllm_cute_dsl", "profile_hc_up_gate_mix_vllm_cute_dsl"]
