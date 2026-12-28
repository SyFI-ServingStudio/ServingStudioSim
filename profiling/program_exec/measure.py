"""Timing: isolated in the same image, serial, and serial with L2 cleared. Worker only."""

from __future__ import annotations

import math
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any

import torch

from profiling.db.batch import args_to_spec, coerce_args
from profiling.db.registry import find_kernel_profiler_spec
from profiling.profilers.cupti_kernel_profiler import (
    CuptiKernelProfiler,
    KernelRecord,
    _ordered_records,
    interval_union_duration_ns,
)
from profiling.program_exec import group as tp_group
from profiling.program_exec.adapters import find_adapter
from profiling.program_exec.executor import Executor
from profiling.program_exec.ir import Call, Slot

#: A segment: (the call's index in the recording, segment name). Names: ``Call.slot_of``.
SegmentKey = tuple[int, str]


def _plain(_call: Call) -> Callable[[str, Callable[[], Any]], Any]:
    return lambda _label, launch: launch()


def segment_ms(call: Call, segment: str, records: list[KernelRecord]) -> float:
    """Kernel time of a segment, counted as this kind's runner does (sum, or overlap once)."""
    if segment in find_adapter(call.key).interval_union:
        return interval_union_duration_ns(records) / 1e6
    return sum(record.duration_ns for record in records) / 1e6


def capture_segments(
    executor: Executor, profiler: CuptiKernelProfiler, *, clear_l2: bool
) -> list[tuple[SegmentKey, KernelRecord]]:
    """Run once, capture each segment on its own (synchronized in between), and return the segment
    of every kernel in launch order.

    When the runner counts only one kernel (``counted_kernel``), the others form their own segment.
    """
    captured: list[tuple[SegmentKey, KernelRecord]] = []

    def segment_for(call: Call):
        counted = find_adapter(call.key).counted_kernel
        collective = find_adapter(call.key).collective
        used = set()

        def segment(label: str, launch: Callable[[], Any]) -> Any:
            if label in used:
                raise RuntimeError(f"{call.label}: segment {label!r} ran twice")
            used.add(label)
            results = []

            def measured() -> None:
                if collective:
                    # Start all ranks together, so the time excludes waiting for their last segment.
                    tp_group.barrier()
                results.append(launch())

            records = profiler.capture_once(measured, clear_l2_before_run=clear_l2)
            for record in _ordered_records(records):
                kept = counted.get(label, "") in record.name
                key = label if kept else f"{label} (kernels the runner does not count)"
                captured.append(((call.index, key), record))
            return results[0]

        return segment

    executor.run(segment_for)
    return captured


def _grouped(
    captured: Iterable[tuple[SegmentKey, KernelRecord]],
) -> dict[SegmentKey, list[KernelRecord]]:
    groups: dict[SegmentKey, list[KernelRecord]] = {}
    for key, record in captured:
        groups.setdefault(key, []).append(record)
    return groups


def _mean(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "p10_ms": ordered[len(ordered) // 10],
        "p90_ms": ordered[(len(ordered) * 9) // 10],
        "samples": len(samples),
    }


def measure_segments(
    executor: Executor, profiler: CuptiKernelProfiler, *, iterations: int, clear_l2: bool
) -> dict[SegmentKey, dict[str, float]]:
    calls = {call.index: call for call, _ in executor.launches}
    samples: dict[SegmentKey, list[float]] = {}
    for _ in range(iterations):
        captured = capture_segments(executor, profiler, clear_l2=clear_l2)
        for key, records in _grouped(captured).items():
            samples.setdefault(key, []).append(segment_ms(calls[key[0]], key[1], records))
    return {key: _mean(values) for key, values in samples.items()}


class _GpuStall:
    """With several ranks, block the GPU until the host has queued the whole segment.

    Otherwise a batch of short kernels keeps the GPU waiting for the host. Hosts differ in speed, so
    the first all-reduce to arrive would count the other ranks' launch delay as its own time.
    """

    SIZE = 8192

    def __init__(self, executor: Executor, profiler: CuptiKernelProfiler, repeats: int) -> None:
        self._matrix = torch.zeros(self.SIZE, self.SIZE, device="cuda")
        self._product = torch.zeros_like(self._matrix)
        self._count = 1
        self()
        torch.cuda.synchronize()
        stall_s = self._seconds(self)
        run_s = self._seconds(lambda: [executor.run(_plain) for _ in range(repeats)])
        # run_s bounds the host's launch time for these runs; all ranks use the largest count.
        needed = math.ceil(1.5 * run_s / stall_s)
        group = tp_group.current()
        self._count = needed if group is None else max(group.gather(needed))
        self.names = [
            record.name
            for record in _ordered_records(profiler.capture_once(self, clear_l2_before_run=False))
        ]

    @staticmethod
    def _seconds(action: Callable[[], Any]) -> float:
        tp_group.barrier()
        started = time.perf_counter()
        action()
        torch.cuda.synchronize()
        return time.perf_counter() - started

    def __call__(self) -> None:
        for _ in range(self._count):
            torch.mm(self._matrix, self._matrix, out=self._product)


def measure_serial(
    executor: Executor,
    profiler: CuptiKernelProfiler,
    expected: list[tuple[SegmentKey, str]],
    *,
    captures: int,
    repeats: int,
) -> tuple[dict[SegmentKey, dict[str, float]], dict[str, Any]]:
    """Run the program back to back, ``repeats`` times per capture, all ranks starting together.

    The first run is dropped (the host is not ahead of the GPU yet). With several ranks,
    ``_GpuStall`` blocks the GPU first; its kernels do not count. ``expected`` (each kernel's
    segment and name, from the per-segment capture) splits the records; a name mismatch is an error.
    """
    calls = {call.index: call for call, _ in executor.launches}
    names = Counter(name for _, name in expected)
    samples: dict[SegmentKey, list[float]] = {key: [] for key, _ in expected}
    totals: dict[str, list[float]] = {"kernel_sum": [], "gpu_active": [], "span": []}

    stall = None if tp_group.current() is None else _GpuStall(executor, profiler, repeats)
    stall_names = [] if stall is None else stall.names

    def burst() -> None:
        tp_group.barrier()
        if stall is not None:
            stall()
        for _ in range(repeats):
            executor.run(_plain)

    for _ in range(captures):
        records = _ordered_records(profiler.capture_once(burst, clear_l2_before_run=False))
        if [record.name for record in records[: len(stall_names)]] != stall_names:
            raise RuntimeError("the stall kernels differ from those captured alone")
        records = records[len(stall_names) :]
        if len(records) != repeats * len(expected):
            extra = Counter(record.name for record in records)
            extra.subtract({name: repeats * n for name, n in names.items()})
            raise RuntimeError(
                f"a capture has {len(records)} kernels, expected {repeats} × {len(expected)}; "
                f"difference { {name: n for name, n in extra.items() if n} }"
            )
        for repeat in range(1, repeats):
            window = records[repeat * len(expected) : (repeat + 1) * len(expected)]
            for (key, name), record in zip(expected, window, strict=True):
                if record.name != name:
                    raise RuntimeError(
                        f"{calls[key[0]].label}: expected {name}, captured {record.name}"
                    )
            split = _grouped((key, r) for (key, _), r in zip(expected, window, strict=True))
            for key, group in split.items():
                samples[key].append(segment_ms(calls[key[0]], key[1], group))
            totals["kernel_sum"].append(
                sum(segment_ms(calls[k[0]], k[1], g) for k, g in split.items())
            )
            totals["gpu_active"].append(interval_union_duration_ns(window) / 1e6)
            # From this run's first kernel to the next run's first, gaps between kernels included;
            # the last run has no next one and is skipped.
            following = (
                records[(repeat + 1) * len(expected)].start_ns if repeat + 1 < repeats else None
            )
            if following is not None:
                totals["span"].append((following - window[0].start_ns) / 1e6)
    layer = {name: _mean(values) for name, values in totals.items()}
    layer["kernels_per_run"] = len(expected)
    return {key: _mean(values) for key, values in samples.items() if values}, layer


def warm_up(executor: Executor, runs: int) -> None:
    for _ in range(runs):
        executor.run(_plain)
    torch.cuda.synchronize()


def measure_isolated(slot: Slot, known: dict[str, float]) -> float:
    """The registered runner on the same args in this process (own operands, L2 cleared before each
    launch): sum over a slot's launches, times ``repeat``. ``known`` caches measured args."""
    spec = find_kernel_profiler_spec(slot.kind, slot.backend)
    total = 0.0
    for args in slot.launches:
        key = f"{slot.kind}|{slot.backend}|{sorted((name, str(v)) for name, v in args.items())}"
        if key not in known:
            kwargs = args_to_spec(coerce_args(spec.args_schema, dict(args)))
            (result,) = spec.load_list_runner()([kwargs])
            if result.error is not None:
                raise RuntimeError(str(result.error))
            known[key] = float(result.metrics.time_ms)
        total += known[key]
    return total * slot.repeat


def timed(log: Callable[[str], None], label: str, action: Callable[[], Any]) -> Any:
    started = time.time()
    result = action()
    log(f"{label}: {time.time() - started:.1f}s")
    return result
