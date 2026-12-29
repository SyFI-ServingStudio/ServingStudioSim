"""What the board's clock and power do to a measurement.

A long kernel can hold the board at its power cap, which lowers the SM clock (a B200
at 1965 MHz to 1035-1170). The clock comes back 60-270 ms after that kernel ends, so
a short kernel timed next would read up to 1.6x slow, and evenly so: a GEMM of
14.16 us read 22.41 us, with no drift for the timer to see. A price must not depend
on what ran before it: ``wait_for_full_clock``.

Nor may it depend on how fast the host launches. A kernel that would run into the power
cap in a full queue stays under it when the GPU idles between launches, and reads up to
13% fast: ``BoardWindow`` tells.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

# Slowdowns that end once the GPU rests, by NVML's names.
_HOLDS = (
    "SwPowerCap",
    "HwSlowdown",
    "SwThermalSlowdown",
    "HwThermalSlowdown",
    "HwPowerBrakeSlowdown",
)
_POLL_S = 0.005
# NVML refreshes the clock about every 100 ms, so a pause has to outlast that to be the end
# of the climb.
_SETTLED_S = 0.15
# Several times the longest recovery seen (273 ms of 100 on a B200, 488 ms of 14 on an H200).
_TIMEOUT_S = 2.0
_IDLE_S = 0.2
# The poll of the energy counter, slow enough to leave the interpreter to the launches.
_ENERGY_POLL_S = 0.002
# Less of the window than this after the first refresh is too little to divide by.
_MIN_POWER_S = 0.1


def wait_for_full_clock(device: int | None = None) -> float:
    """Drain ``device`` (default: the current one), wait until its SM clock is back, and
    return the seconds waited. The clock is back when NVML names no power or thermal limit
    and the clock is at its maximum, or has not risen for ``_SETTLED_S``: a B200 rests at
    its maximum of 1965 MHz, an H200 at 1830 of 1980. No reading is taken as the clock at
    rest, because an earlier process may have left the board slow.

    Raises when that takes over ``_TIMEOUT_S``; without a GPU it returns at once. In a
    multi-GPU run every rank waits for its own GPU, before the barrier that starts the
    timed calls."""
    import torch

    if not torch.cuda.is_available():
        return 0.0
    if device is None:
        device = torch.cuda.current_device()
    torch.cuda.synchronize(device)
    pynvml, handle = _nvml_device(device)
    limit = pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_SM)
    holds = _hold_bits(pynvml)
    started = time.perf_counter()
    highest, risen_at = 0, 0.0
    while True:
        clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
        reasons = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
        waited = time.perf_counter() - started
        held = reasons & holds
        if held or clock > highest:
            highest, risen_at = max(clock, highest), waited
        if not held and (clock >= limit or waited - risen_at >= _SETTLED_S):
            return waited
        if waited > _TIMEOUT_S:
            raise RuntimeError(
                f"the SM clock is {clock} MHz of {limit} after {_TIMEOUT_S:.0f} s without work"
                f" (held by {_reason_names(pynvml, reasons)}); a time taken now would be too long"
            )
        time.sleep(_POLL_S)


class BoardWindow:
    """The board during one window of launches: ``start`` before the first, ``issued``
    after the last while the GPU still works them off, ``drained`` once it is done.

    The energy counter refreshes every 100 ms. The mean power runs from the first refresh
    inside the window, which a thread waits for: a pause before the window would let a
    held clock recover (up to 1% off over 2 s on an H200). It ends at the first refresh
    after ``drained``, less the idle time in between."""

    def __init__(self, device: int) -> None:
        self._pynvml, self._handle = _nvml_device(device)
        self._idle_w = _idle_watts(device)
        self._mean_w: float | None = None
        self.limit_w = self._pynvml.nvmlDeviceGetEnforcedPowerLimit(self._handle) / 1e3

    def start(self) -> None:
        self._first = ThreadPoolExecutor(1)
        self._refresh = self._first.submit(_energy_refresh, self._pynvml, self._handle)

    def issued(self) -> None:
        # Not after the GPU is drained: NVML drops the limit within milliseconds.
        reasons = self._pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(self._handle)
        self.power_limited = bool(reasons & _hold_bits(self._pynvml))

    def drained(self) -> None:
        drained_s = time.perf_counter()
        start_j, start_s = self._refresh.result()
        self._first.shutdown()
        if drained_s - start_s < _MIN_POWER_S:
            return
        end_j, end_s = _energy_refresh(self._pynvml, self._handle)
        worked_j = end_j - start_j - self._idle_w * (end_s - drained_s)
        self._mean_w = worked_j / (drained_s - start_s)

    def full_queue_w(self, busy_share: float) -> float | None:
        """The power the window's kernels would draw back to back, ``None`` when the window
        was too short to measure: only a caller that caps the launches has one."""
        if self._mean_w is None:
            return None
        return self._idle_w + (self._mean_w - self._idle_w) / busy_share


@lru_cache(maxsize=8)
def _idle_watts(device: int) -> float:
    """The power of ``device`` with a CUDA context and no work."""
    wait_for_full_clock(device)
    pynvml, handle = _nvml_device(device)
    start_j, start_s = _energy_refresh(pynvml, handle)
    time.sleep(_IDLE_S)
    end_j, end_s = _energy_refresh(pynvml, handle)
    return (end_j - start_j) / (end_s - start_s)


def _energy_refresh(pynvml: Any, handle: object) -> tuple[float, float]:
    """The energy counter in joules at its next refresh, and the time of that refresh."""
    before = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
    started = time.perf_counter()
    while (now := pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)) == before:
        if time.perf_counter() - started > _TIMEOUT_S:
            raise RuntimeError(f"NVML's energy counter did not move in {_TIMEOUT_S:.0f} s")
        time.sleep(_ENERGY_POLL_S)
    return now / 1e3, time.perf_counter()


def _hold_bits(pynvml: Any) -> int:
    return sum(getattr(pynvml, f"nvmlClocksThrottleReason{name}") for name in _HOLDS)


def _reason_names(pynvml: Any, reasons: int) -> str:
    """The set bits of NVML's clock event reasons, by NVML's own names."""
    prefix = "nvmlClocksThrottleReason"
    names = [
        name.removeprefix(prefix)
        for name in sorted(dir(pynvml))
        if name.startswith(prefix)
        and isinstance(bit := getattr(pynvml, name), int)
        and bit.bit_count() == 1
        and reasons & bit
    ]
    return f"{', '.join(names) or 'no reason named'}, {reasons:#x}"


@lru_cache(maxsize=8)
def _nvml_device(device_idx: int) -> tuple[Any, object]:
    import pynvml
    import torch

    from profiling.profilers.energy import _nvml_handle_for_cuda_device

    pynvml.nvmlInit()
    handle = _nvml_handle_for_cuda_device(pynvml, torch, device_idx)
    if handle is None:
        raise RuntimeError(f"NVML has no device for CUDA device {device_idx}")
    return pynvml, handle
