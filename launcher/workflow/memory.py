"""Memory-aware admission of simulation runs.

`--parallelism` bounds how many runs are in flight, not how much memory they
take. On 2026-12-03 a 240-run AgentX sweep on a 1.5 TB host without swap
(pakuchi) needed 240 x ~7 GB private memory per run, more than the host had,
and the page cache thrashed it unresponsive for hours. This gate makes a run
also wait for memory: it starts only if, after it, the host keeps a reserve.

The check, each time a run asks to start::

    MemAvailable - sum(running: max(0, estimate - private RSS now)) - estimate(new) >= reserve

``MemAvailable`` (``/proc/meminfo``) already counts what running runs use; the
sum adds what they may still grow to, since a run reaches its peak some time
after it starts. A run's *estimate* is the largest private (``RssAnon``) peak
of a finished successful run of the same key (deployment + trace files), x1.1;
before one finished, the larger of a conservative default and the peaks of
that key's running runs. The first run always starts, so the gate cannot
deadlock a sweep; it only delays.

Knobs (environment): ``VIBESIM_MEM_GATE=off`` disables it;
``VIBESIM_RUN_MEM_GB`` is the default estimate (8); ``VIBESIM_MEM_RESERVE_GB``
the reserve (default max(16 GB, 5% of MemTotal)). Without ``/proc/meminfo``
(not Linux) the gate is off.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Awaitable, Callable, Hashable
from dataclasses import dataclass, field

GIB = 1 << 30
DEFAULT_RUN_ESTIMATE_GB = 8.0
MIN_RESERVE_GB = 16.0
RESERVE_FRACTION = 0.05
ESTIMATE_MARGIN = 1.1
POLL_SECONDS = 2.0
WAIT_LOG_EVERY_SECONDS = 60.0


def read_meminfo(path: str = "/proc/meminfo") -> dict[str, int]:
    """``/proc/meminfo`` in bytes, by field name."""
    fields: dict[str, int] = {}
    with open(path, encoding="ascii") as stream:
        for line in stream:
            name, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[0].isdigit():
                scale = 1024 if len(parts) > 1 and parts[1] == "kB" else 1
                fields[name] = int(parts[0]) * scale
    return fields


def rss_anon_bytes(pid: int) -> int | None:
    """Private resident memory (``RssAnon``) of `pid`; ``None`` once it is gone."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as stream:
            for line in stream:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return 0


@dataclass(eq=False)
class MemoryTicket:
    """One admitted run: its key, its process once started, its peak so far."""

    key: Hashable
    pid: int | None = None
    peak: int = 0
    #: Set by the caller when the run succeeded; only then does its peak
    #: become the key's estimate (a run that died at startup says nothing).
    succeeded: bool = False

    def started(self, pid: int) -> None:
        self.pid = pid


@dataclass
class MemoryGate:
    reserve_bytes: int
    default_estimate_bytes: int
    poll_seconds: float = POLL_SECONDS
    meminfo: Callable[[], dict[str, int]] = read_meminfo
    rss_of: Callable[[int], int | None] = rss_anon_bytes
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    log: Callable[[str], None] = print
    _measured: dict[Hashable, int] = field(default_factory=dict, init=False)
    _running: list[MemoryTicket] = field(default_factory=list, init=False)
    _sampler: asyncio.Task | None = field(default=None, init=False, repr=False)
    _last_wait_log: float = field(default=float("-inf"), init=False, repr=False)

    @classmethod
    def from_env(cls) -> MemoryGate | None:
        """The gate the environment asks for (see the module docs), or ``None``."""
        if os.environ.get("VIBESIM_MEM_GATE", "").strip().lower() in {"off", "0", "false", "no"}:
            return None
        try:
            total = read_meminfo().get("MemTotal", 0)
        except OSError:
            return None
        if total <= 0:
            return None
        default_gb = float(os.environ.get("VIBESIM_RUN_MEM_GB") or DEFAULT_RUN_ESTIMATE_GB)
        reserve_env = os.environ.get("VIBESIM_MEM_RESERVE_GB")
        reserve = (
            float(reserve_env) * GIB
            if reserve_env
            else max(MIN_RESERVE_GB * GIB, RESERVE_FRACTION * total)
        )
        return cls(reserve_bytes=int(reserve), default_estimate_bytes=int(default_gb * GIB))

    def estimate(self, key: Hashable) -> int:
        """What a run of `key` is expected to take at its peak."""
        live = max((ticket.peak for ticket in self._running if ticket.key == key), default=0)
        measured = self._measured.get(key)
        base = (
            int(measured * ESTIMATE_MARGIN) if measured is not None else self.default_estimate_bytes
        )
        return max(base, live)

    def _sample(self, ticket: MemoryTicket) -> int:
        if ticket.pid is None:
            return 0
        rss = self.rss_of(ticket.pid)
        if rss is None:
            return 0
        ticket.peak = max(ticket.peak, rss)
        return rss

    def headroom(self) -> int:
        """Memory left above the reserve once every running run reaches its estimate."""
        available = self.meminfo().get("MemAvailable", 0)
        growth = sum(
            max(0, self.estimate(ticket.key) - self._sample(ticket)) for ticket in self._running
        )
        return available - growth - self.reserve_bytes

    async def admit(self, key: Hashable) -> MemoryTicket:
        """Wait until a run of `key` fits, then count it as running."""
        while self._running:
            need = self.estimate(key)
            headroom = self.headroom()
            if headroom >= need:
                break
            now = time.monotonic()
            if now - self._last_wait_log >= WAIT_LOG_EVERY_SECONDS:
                self._last_wait_log = now
                self.log(
                    f"[memory] holding runs: {len(self._running)} running, next needs "
                    f"{need / GIB:.1f} GB, {max(headroom, 0) / GIB:.1f} GB free above the "
                    f"{self.reserve_bytes / GIB:.0f} GB reserve"
                )
            await self.sleep(self.poll_seconds)
        ticket = MemoryTicket(key)
        self._running.append(ticket)
        if self._sampler is None or self._sampler.done():
            self._sampler = asyncio.ensure_future(self._sample_running())
        return ticket

    def release(self, ticket: MemoryTicket, *, succeeded: bool) -> None:
        """`ticket`'s run ended; a successful run's peak becomes its key's estimate."""
        self._sample(ticket)
        if ticket in self._running:
            self._running.remove(ticket)
        if succeeded and ticket.peak > 0:
            self._measured[ticket.key] = max(self._measured.get(ticket.key, 0), ticket.peak)

    async def _sample_running(self) -> None:
        """Track running runs' peaks even while no run waits to start."""
        while self._running:
            for ticket in list(self._running):
                self._sample(ticket)
            await self.sleep(self.poll_seconds)
