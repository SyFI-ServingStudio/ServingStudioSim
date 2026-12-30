"""NVML from the driver's own ``libnvidia-ml.so.1``.

Every container with a GPU has that library, whatever Python packages its image has, so all
profile environments read the board the same way. Functions and constants carry NVML's names.
"""

from __future__ import annotations

import ctypes
from ctypes import byref, c_char_p, c_int, c_uint, c_ulonglong, c_void_p
from functools import lru_cache
from typing import Any, NamedTuple

NVML_ERROR_NOT_SUPPORTED = 3
NVML_CLOCK_SM = 1
NVML_CLOCK_MEM = 2
NVML_TEMPERATURE_GPU = 0

nvmlClocksThrottleReasonNone = 0x0
nvmlClocksThrottleReasonGpuIdle = 0x1
nvmlClocksThrottleReasonApplicationsClocksSetting = 0x2
nvmlClocksThrottleReasonSwPowerCap = 0x4
nvmlClocksThrottleReasonHwSlowdown = 0x8
nvmlClocksThrottleReasonSyncBoost = 0x10
nvmlClocksThrottleReasonSwThermalSlowdown = 0x20
nvmlClocksThrottleReasonHwThermalSlowdown = 0x40
nvmlClocksThrottleReasonHwPowerBrakeSlowdown = 0x80
nvmlClocksThrottleReasonDisplayClockSetting = 0x100

_UUID_BYTES = 96


class NVMLError(Exception):
    """An NVML call that did not return success; ``value`` is NVML's code."""

    def __init__(self, function: str, value: int, text: str) -> None:
        super().__init__(f"{function}: {text}")
        self.value = value


class Utilization(NamedTuple):
    gpu: int
    memory: int


@lru_cache(maxsize=1)
def _library() -> Any:
    library = ctypes.CDLL("libnvidia-ml.so.1")
    library.nvmlErrorString.restype = c_char_p
    return library


def _call(function: str, *args: Any) -> None:
    library = _library()
    status = getattr(library, function)(*args)
    if status:
        raise NVMLError(function, status, library.nvmlErrorString(status).decode())


def _read(function: str, kind: Any, handle: object, *args: Any) -> int:
    value = kind()
    _call(function, handle, *args, byref(value))
    return value.value


def nvmlInit() -> None:
    _call("nvmlInit_v2")


def nvmlShutdown() -> None:
    _call("nvmlShutdown")


def nvmlDeviceGetHandleByIndex(index: int) -> object:
    handle = c_void_p()
    _call("nvmlDeviceGetHandleByIndex_v2", c_uint(index), byref(handle))
    return handle


def nvmlDeviceGetHandleByUUID(uuid: str) -> object:
    handle = c_void_p()
    _call("nvmlDeviceGetHandleByUUID", c_char_p(uuid.encode()), byref(handle))
    return handle


def nvmlDeviceGetUUID(handle: object) -> str:
    text = ctypes.create_string_buffer(_UUID_BYTES)
    _call("nvmlDeviceGetUUID", handle, text, c_uint(_UUID_BYTES))
    return text.value.decode()


def nvmlDeviceGetClockInfo(handle: object, clock: int) -> int:
    """MHz now."""
    return _read("nvmlDeviceGetClockInfo", c_uint, handle, c_int(clock))


def nvmlDeviceGetMaxClockInfo(handle: object, clock: int) -> int:
    """MHz at most."""
    return _read("nvmlDeviceGetMaxClockInfo", c_uint, handle, c_int(clock))


def nvmlDeviceGetCurrentClocksThrottleReasons(handle: object) -> int:
    return _read("nvmlDeviceGetCurrentClocksThrottleReasons", c_ulonglong, handle)


def nvmlDeviceGetPowerUsage(handle: object) -> int:
    """Milliwatts."""
    return _read("nvmlDeviceGetPowerUsage", c_uint, handle)


def nvmlDeviceGetPowerManagementLimit(handle: object) -> int:
    """Milliwatts."""
    return _read("nvmlDeviceGetPowerManagementLimit", c_uint, handle)


def nvmlDeviceGetEnforcedPowerLimit(handle: object) -> int:
    """Milliwatts."""
    return _read("nvmlDeviceGetEnforcedPowerLimit", c_uint, handle)


def nvmlDeviceGetTotalEnergyConsumption(handle: object) -> int:
    """Millijoules since the driver was loaded."""
    return _read("nvmlDeviceGetTotalEnergyConsumption", c_ulonglong, handle)


def nvmlDeviceGetTemperature(handle: object, sensor: int) -> int:
    """Degrees Celsius."""
    return _read("nvmlDeviceGetTemperature", c_uint, handle, c_int(sensor))


def nvmlDeviceGetPerformanceState(handle: object) -> int:
    return _read("nvmlDeviceGetPerformanceState", c_int, handle)


def nvmlDeviceGetUtilizationRates(handle: object) -> Utilization:
    """Percent."""
    rates = (c_uint * 2)()
    _call("nvmlDeviceGetUtilizationRates", handle, rates)
    return Utilization(*rates)
