"""Kernel-only time of a callable on an AMD GPU, from torch.profiler.

The ROCm counterpart of ``Timer.cupti``'s default path: ten launches size a 300 ms
probe, which is kept unless its launches drift, and is replaced by a 2000 ms window
otherwise. L2 is displaced before every launch, outside the time returned.

torch.profiler (Kineto over rocprofiler) records each kernel's start and end on the
device, and so do the copies and fills HIP runs as kernels of its own. Every one the
callable launches counts. What it launches is read once, from one call alone; a window
whose kernels are not that list, call after call, is refused rather than priced.

Not covered, unlike CUPTI's path: the board's clock and power are not read, so a kernel
that a power cap holds is told only by its drift.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from statistics import fmean
from typing import NamedTuple

from profiling.profilers import timer
from profiling.profilers._duration import iters_for_duration
from profiling.profilers.cupti_kernel_profiler import clear_l2_cache, l2_clear_buffer

# torch.profiler loses a kernel that ends within some 60 us of its stop (a fifth of
# one-kernel captures on an MI210); after 2 ms none of 300 was lost.
_FLUSH_S = 0.01


class KernelSpan(NamedTuple):
    launch: int  # correlation id
    duration_ns: int
    name: str


def kernel_time_ms(fn: Callable[[], object], *, warmup: int) -> float:
    """Mean over the launches of ``fn`` of the summed durations of its kernels."""
    import torch

    buffer = l2_clear_buffer(torch.cuda.current_device())
    for _ in range(warmup):
        fn()
    clear_l2_cache(buffer)
    clear = [span.name for span in capture(lambda: clear_l2_cache(buffer))]
    call = [span.name for span in capture(fn)]

    def window(launches: int) -> list[float]:
        def run() -> None:
            for _ in range(launches):
                clear_l2_cache(buffer)
                fn()

        return per_launch_ms(capture(run), clear, call, launches)

    estimate = fmean(window(timer._CUPTI_ESTIMATE_ITERS))
    launches = iters_for_duration(timer._CUPTI_PROBE_DURATION_MS, estimate)
    probe = window(min(timer._CUPTI_MAX_ITER, max(timer._CUPTI_MIN_ITER, launches)))
    if not timer._drifted(probe):
        return fmean(probe)
    return fmean(window(timer._reps_from_probe(probe)))


def capture(run: Callable[[], object]) -> list[KernelSpan]:
    """The kernels ``run`` launches, in launch order.

    Not by start: the device clock is re-anchored now and then, which can set a kernel
    before the one it followed.
    """
    import torch
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as profiler:
        run()
        torch.cuda.synchronize()
        time.sleep(_FLUSH_S)
    events = profiler.profiler.kineto_results.events()
    # On ROCm torch names the device CUDA too; the CPU events are the HIP calls.
    return sorted(
        KernelSpan(event.correlation_id(), event.duration_ns(), event.name())
        for event in events
        if event.device_type() == torch._C._autograd.DeviceType.CUDA
    )


def per_launch_ms(
    spans: list[KernelSpan], clear: list[str], call: list[str], launches: int
) -> list[float]:
    """The time of each launch in a window of ``launches`` rounds of ``clear`` then ``call``."""
    if not call:
        raise RuntimeError("the timed callable launched no kernel")
    if [span.name for span in spans] != (clear + call) * launches:
        raise RuntimeError(
            f"{launches} launches ran {len(spans)} kernels, not {launches} times the "
            f"{len(clear)} of the L2 clear and the call's {call}"
        )
    width = len(clear) + len(call)
    return [
        sum(span.duration_ns for span in spans[start + len(clear) : start + width]) / 1e6
        for start in range(0, len(spans), width)
    ]


__all__ = ["KernelSpan", "capture", "kernel_time_ms", "per_launch_ms"]
