from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from profiling.profilers import board, timer
from profiling.profilers.timer import Timer

_FULL = 1965
_POWER = 0x4


class _Board:
    """A GPU whose (SM clock, reasons) read as ``states`` in turn, one per poll, then stay."""

    def __init__(self, states: list[tuple[int, int]]):
        self.states = states
        self.now = 0.0
        self.synchronized: list[int] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        names = ("GpuIdle", "", "SwPowerCap", "HwSlowdown", "", "SwThermalSlowdown")
        names += ("HwThermalSlowdown", "HwPowerBrakeSlowdown")
        bits = {f"nvmlClocksThrottleReason{n}": 1 << i for i, n in enumerate(names) if n}
        pynvml = SimpleNamespace(
            NVML_CLOCK_SM=1,
            **bits,
            nvmlDeviceGetMaxClockInfo=lambda handle, domain: _FULL,
            nvmlDeviceGetClockInfo=lambda handle, domain: self.states[0][0],
            nvmlDeviceGetCurrentClocksThrottleReasons=lambda handle: self.states[0][1],
        )
        cuda = SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 3,
            synchronize=self.synchronized.append,
        )
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
        monkeypatch.setattr(board, "_nvml_device", lambda device: (pynvml, f"handle{device}"))
        clock = SimpleNamespace(perf_counter=lambda: self.now, sleep=self.sleep)
        monkeypatch.setattr(board, "time", clock)

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if len(self.states) > 1:
            self.states.pop(0)


def _wait(monkeypatch: pytest.MonkeyPatch, *steps: tuple[int, int, int]) -> float:
    """The wait on a GPU that goes through ``steps`` of (polls, clock, reasons)."""
    _Board([state for polls, *state in steps for _ in range(polls)]).install(monkeypatch)
    return board.wait_for_full_clock()


def test_a_board_at_full_clock_is_not_waited_for(monkeypatch: pytest.MonkeyPatch):
    gpu = _Board([(_FULL, 0x1)])
    gpu.install(monkeypatch)
    assert board.wait_for_full_clock() == 0.0
    assert board.wait_for_full_clock(5) == 0.0
    assert gpu.synchronized == [3, 5]


def test_the_wait_ends_when_the_clock_reaches_its_maximum(monkeypatch: pytest.MonkeyPatch):
    waited = _wait(monkeypatch, (4, 1050, _POWER), (3, 1950, 0), (1, _FULL, 0))
    assert waited == pytest.approx(7 * board._POLL_S)


def test_a_power_limit_holds_the_wait_at_any_clock(monkeypatch: pytest.MonkeyPatch):
    # An H200 pauses at 1815 MHz for 300 ms before NVML drops the limit at 1830.
    waited = _wait(monkeypatch, (20, 1440, _POWER), (60, 1815, _POWER), (1, 1830, 0x1))
    assert waited == pytest.approx(80 * board._POLL_S + board._SETTLED_S, abs=2 * board._POLL_S)


def test_a_low_first_reading_does_not_end_the_wait(monkeypatch: pytest.MonkeyPatch):
    # The process before left the board slow and NVML already names no limit.
    waited = _wait(monkeypatch, (20, 1050, 0x1), (20, 1500, 0x1), (1, 1830, 0x1))
    assert waited == pytest.approx(40 * board._POLL_S + board._SETTLED_S, abs=2 * board._POLL_S)


def test_a_limit_that_stays_is_an_error(monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(RuntimeError, match=r"1050 MHz of 1965 after 2 s .*held by SwPowerCap, 0x4"):
        _wait(monkeypatch, (1, 1050, _POWER))


@pytest.mark.parametrize(("seconds", "watts"), [(1.03, 680.0), (0.05, None)])
def test_a_window_reads_the_limit_while_the_gpu_works_and_its_power_after(
    monkeypatch: pytest.MonkeyPatch, seconds: float, watts: float | None
):
    """1 s at 400 W with the GPU busy half of it: 680 W back to back over 120 W idle. The
    counter refreshes every 100 ms and the window ends between refreshes."""
    gpu = _Board([(_FULL, _POWER)])
    gpu.install(monkeypatch)
    pynvml, _ = board._nvml_device(0)
    start: float | None = None
    end: float | None = None

    def energy_mj(handle: str) -> int:
        gpu.now += 0.001
        tick = int(gpu.now * 10 + 1e-6) / 10
        busy = 0.0 if start is None else min(tick, end or tick) - start
        return round(1e3 * (120.0 * (tick - busy) + 400.0 * busy))

    pynvml.nvmlDeviceGetTotalEnergyConsumption = energy_mj
    pynvml.nvmlDeviceGetEnforcedPowerLimit = lambda handle: 700_000
    monkeypatch.setattr(board, "_idle_watts", lambda device: 120.0)
    window = board.BoardWindow(0)
    window.start()
    window._refresh.result()
    start = gpu.now
    gpu.now += seconds
    window.issued()
    end = gpu.now
    gpu.states = [(_FULL, 0x1)]
    window.drained()
    assert window.power_limited
    assert window.limit_w == 700.0
    assert window.full_queue_w(0.5) == (None if watts is None else pytest.approx(watts, rel=0.01))


def test_the_idle_power_is_read_once_per_board(monkeypatch: pytest.MonkeyPatch):
    gpu = _Board([(_FULL, 0x1)])
    gpu.install(monkeypatch)
    pynvml, _ = board._nvml_device(0)
    reads: list[float] = []

    def energy_mj(handle: str) -> int:
        gpu.now += 0.001
        reads.append(gpu.now)
        return 118_000 * int(gpu.now * 10 + 1e-6) // 10

    pynvml.nvmlDeviceGetTotalEnergyConsumption = energy_mj
    board._idle_watts.cache_clear()
    assert board._idle_watts(3) == pytest.approx(118.0, rel=0.02)
    count = len(reads)
    board._idle_watts(3)
    assert len(reads) == count
    board._idle_watts.cache_clear()


@pytest.mark.parametrize("method", ["do_bench", "cuda_event", "wall_clock", "cupti"])
def test_every_timer_waits_before_it_runs_the_kernel(monkeypatch: pytest.MonkeyPatch, method: str):
    ran: list[None] = []

    def rest() -> None:
        assert not ran
        raise InterruptedError

    monkeypatch.setattr(timer, "wait_for_full_clock", rest)
    with pytest.raises(InterruptedError):
        getattr(Timer, method)(lambda: ran.append(None), warmup=1, rep=2)
