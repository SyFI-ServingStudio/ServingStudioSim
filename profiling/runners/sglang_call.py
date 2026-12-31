"""Time one call of SGLang's: check its output, then CUPTI over every launch it makes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from profiling.profilers.copies import COUNT_COPIES
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

#: Largest relative Frobenius error of a BF16 output against its FP32 reference.
BF16_TOLERANCE = 1e-2


def positive_ints(backend: str, **values: Any) -> None:
    for name, value in values.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{backend}: {name} must be a positive integer, got {value!r}")


def expect_close(
    backend: str, what: str, got: Any, want: Any, tolerance: float = BF16_TOLERANCE
) -> None:
    got, want = got.float(), want.float()
    if got.shape != want.shape:
        raise KernelLaunchFailed(f"{backend}: {what} has shape {got.shape}, not {want.shape}")
    error = ((got - want).norm() / want.norm().clamp_min(1e-30)).item()
    if not error <= tolerance:  # a NaN fails too
        raise KernelLaunchFailed(f"{backend}: {what} differs from its reference by {error:.3e}")


def expect_equal(backend: str, what: str, got: Any, want: Any) -> None:
    if got.shape != want.shape or not bool((got == want).all()):
        raise KernelLaunchFailed(f"{backend}: {what} differs from its reference")


def profile_call(
    backend: str,
    prepare: Callable[[Any], tuple[Callable[[], object], float]],
    *,
    kernel_name: str | None = None,
    other_kernels_left_out: str | None = None,
) -> ComputeMetrics:
    """``prepare(torch)`` builds the operands, runs the call once, checks what it wrote and
    returns ``(call, logical bytes)``. Memory copies the call makes count like kernels."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - sglang_env always has torch
        raise ProfilerNotImplemented(f"{backend} requires torch") from exc
    try:
        with torch.inference_mode():
            call, logical_bytes = prepare(torch)
            time_ms = Timer.cupti(
                call,
                warmup=3,
                kernel_name=kernel_name,
                copies=COUNT_COPIES,
                other_kernels_left_out=other_kernels_left_out,
            )
            energy_j = Energy.perf(call, per_iter_time_ms=time_ms)
    except ImportError as exc:
        raise ProfilerNotImplemented(
            f"{backend} requires the SGLang environment (sglang_env)"
        ) from exc
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{backend} ran out of memory") from exc
    except (KernelLaunchFailed, ProfilerNotImplemented, ValueError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{backend} failed: {exc}") from exc
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(logical_bytes / (time_ms * 1e6)) if time_ms else 0.0,
        energy_j=float(energy_j),
    )


def generator(torch: Any) -> Any:
    return torch.Generator(device="cuda").manual_seed(0)


def rope_table(torch: Any, rows: int, rope_dim: int) -> Any:
    """``[rows, rope_dim / 2]`` complex64 rotations, the form of SGLang's ``freqs_cis``."""
    inverse = 10_000.0 ** (-torch.arange(0, rope_dim, 2, device="cuda") / rope_dim)
    angles = torch.outer(torch.arange(rows, device="cuda").float(), inverse)
    return torch.polar(torch.ones_like(angles), angles)


def rotate_tail(torch: Any, x: Any, freqs: Any, *, inverse: bool = False) -> Any:
    """``x [rows, ..., dim]``, the end of each vector turned by ``freqs [rows, rope_dim / 2]``."""
    width = 2 * freqs.shape[-1]
    tail = torch.view_as_complex(x[..., -width:].float().unflatten(-1, (-1, 2)).contiguous())
    turn = (freqs.conj() if inverse else freqs).view(len(x), *[1] * (x.ndim - 2), -1)
    turned = torch.view_as_real(tail * turn).flatten(-2)
    return torch.cat([x[..., :-width].float(), turned], dim=-1)


def rms_normalize(torch: Any, x: Any, weight: Any, eps: float) -> Any:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float()


__all__ = [
    "BF16_TOLERANCE",
    "expect_close",
    "expect_equal",
    "generator",
    "positive_ints",
    "profile_call",
    "rms_normalize",
    "rope_table",
    "rotate_tail",
]
