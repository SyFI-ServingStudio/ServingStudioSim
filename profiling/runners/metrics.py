"""L1a runner return types.

Runners return these dataclasses and nothing DB-shaped. L1b owns persistence
and query policy.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ComputeMetrics:
    time_ms: float
    tflops: float
    memory_bandwidth_gbps: float
    energy_j: float = 0.0
    # Extra busy time on this device after accounting for earlier overlapping launches.
    exposed_time_ms: float | None = None


@dataclass(frozen=True)
class CommMetrics:
    # message_size is an args/sweep axis (the cache key), NOT a measured result,
    # so it is not carried here. The simulator derives a collective's moved bytes
    # from `busbw_gbps × time` (the real per-GPU fabric traffic), so the result
    # only needs the measured rates + time.
    time_ms: float
    algbw_gbps: float
    busbw_gbps: float
    energy_j: float = 0.0


Metrics = ComputeMetrics | CommMetrics


class TracedTime(float):
    """Milliseconds, with what else the timer saw of the call, for the trace file."""

    trace: dict[str, Any]

    def __new__(cls, time_ms: float, trace: dict[str, Any]) -> TracedTime:
        self = super().__new__(cls, time_ms)
        self.trace = trace
        return self

    def __reduce__(self):
        return type(self), (float(self), self.trace)


class RefusedTime(TracedTime):
    """Not a number, with the reason: what a timer returns for a call it cannot time.

    The ranks of a group measure many calls in a row. An exception would end the group and
    lose the other calls too; this passes through a runner's arithmetic, and only the one
    call gets an error (``RunnerResult.of``)."""

    reason: str

    def __new__(cls, reason: str, trace: dict[str, Any] | None = None) -> RefusedTime:
        self = super().__new__(cls, math.nan, trace or {})
        self.reason = reason
        return self

    def __reduce__(self):
        return type(self), (self.reason, self.trace)


class DoubtfulTime(TracedTime):
    """A reading that missed its timer's check in every one of a bounded number of tries. It is
    stored, with the doubt beside it, so that nobody measures the call again and again."""

    doubt: str
    retries: int

    def __new__(cls, time_ms: float, doubt: str, trace: dict[str, Any], retries: int = 0):
        self = super().__new__(cls, time_ms, trace)
        self.doubt, self.retries = doubt, retries
        return self

    def __reduce__(self):
        return type(self), (float(self), self.doubt, self.trace, self.retries)


_noted: ContextVar[list[tuple[str, int]] | None] = ContextVar("_noted", default=None)


def note_doubt(doubt: str, retries: int) -> None:
    """Say that a time the running spec takes missed its check in every try. For the one-GPU
    timer, whose runners compute with the plain number; ``collecting_doubts`` gets it."""
    noted = _noted.get()
    if noted is None:
        warnings.warn(f"low confidence after {retries} retries: {doubt}", stacklevel=3)
    else:
        noted.append((doubt, retries))


@contextmanager
def collecting_doubts() -> Iterator[Callable[[], dict[str, Any]]]:
    """Collect what ``note_doubt`` says inside, for one spec. Yields a function that gives it as
    fields of ``RunnerResult``."""
    noted: list[tuple[str, int]] = []

    def fields() -> dict[str, Any]:
        if not noted:
            return {}
        return {"doubt": "; ".join(d for d, _ in noted), "retries": max(n for _, n in noted)}

    token = _noted.set(noted)
    try:
        yield fields
    finally:
        _noted.reset(token)


@dataclass(frozen=True)
class RunnerResult:
    """One item of a list-runner's return value.

    The runner contract is ``run(kwargs_list) -> list[RunnerResult]``, 1:1 and
    in-order with the input specs. A success carries ``metrics`` (and ``error is
    None``); a per-item failure carries ``error`` (and ``metrics is None``). This
    keeps per-item ok/error resilience inside the runner layer (the ``batched``
    adapter for compute, or the native comm parent) instead of the worker loop.
    Distinct from L1b's ``ChunkResult``, which additionally carries ``gpu_name``.
    """

    metrics: Metrics | None = None
    error: str | None = None
    # What the timer saw of the call beyond its time (``TracedTime``); it is not stored.
    trace: dict[str, Any] | None = None
    # Why the time is not to be trusted much, and how often it was tried again (``DoubtfulTime``).
    doubt: str | None = None
    retries: int = 0

    @classmethod
    def of(cls, metrics: Metrics) -> RunnerResult:
        """The metrics, or the reason why their time was refused."""
        trace = getattr(metrics.time_ms, "trace", None)
        if isinstance(metrics.time_ms, RefusedTime):
            return cls(error=metrics.time_ms.reason, trace=trace)
        if isinstance(metrics.time_ms, DoubtfulTime):
            time = metrics.time_ms
            return cls(metrics=metrics, trace=trace, doubt=time.doubt, retries=time.retries)
        return cls(metrics=metrics, trace=trace)
