"""ROCm captures -> the normalized alignment files `alignment/nsys` writes.

    python -m alignment parse-rocm --captures rank0.db rank1.db ... \
        --metrics iterations.jsonl --output parsed.json --sequences-output kernel_sequences.json

One file per rank, in rank order. The ranks are the tensor-parallel peers of one
engine. Everything after the ownership rule below is `alignment.nsys.parse`.

**Ownership.** A kernel belongs to the iteration its *launch* fell in. Its
execution time cannot decide this: the GPU runs behind the host, so a kernel
often starts after the marker it was launched under has closed. There are two
kinds of iteration marker:

* A host range labelled `vllm_iteration(N): phase`. It owns what its own thread
  launched inside it. This needs the host API in the capture.
* A `vibesim_sentinel` kernel launched before each forward. It owns every kernel
  launched after it and before the next one, and carries `N` as `N + 1`
  work-groups along y. This needs no host events.

Kernels that belong to no iteration are counted by reason in the document's
`captures` and printed. Anything that makes ownership uncertain is an error.

**Complete iterations.** The document holds the iterations in which every rank ran
kernels, under the same phases and with a known end. The barrier model compares
ranks, so an iteration without one of them would be measured wrong. Those left out
are listed in `iterations_left_out` and printed. A phase without kernels is fine.
"""

from __future__ import annotations

import argparse
import bisect
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..nsys.evidence import kernel_category
from ..nsys.parse import (
    KernelEvent,
    RangeStats,
    Worker,
    _parse_label,
    aggregate_metrics_by_iteration,
    build_parsed_document,
    forward_index,
    iteration_kind,
    load_metrics_and_dummies,
    write_kernel_sequences,
)
from ..nsys.parsed_io import kernel_rows_path, write_parsed
from .capture import Capture, Dispatch
from .kineto import read_kineto
from .rocpd import MAGIC as SQLITE_MAGIC
from .rocpd import read_rocpd

SENTINEL_KERNEL = "vibesim_sentinel"

BEFORE_FIRST = "launched before the first iteration"
OUTSIDE = "launched outside every iteration marker"
OTHER_THREAD = "launched by a thread without iteration markers"

_RANK_IN_NAME = re.compile(r"rank[_-]?(\d+)")
_DP_IN_NAME = re.compile(r"(?:^|[_.-])dp(\d+)(?=[_.-])")


@dataclass
class Window:
    """One marker of one rank and the kernels it owns."""

    iteration: int
    phase: str
    start_ns: int
    end_ns: int
    tid: int | None = None
    #: Set on the last sentinel's window, which nothing closes: it owns whatever
    #: ran until the capture stopped.
    to_capture_end: bool = False
    #: The next sentinel is not of the next iteration, so this window may also own
    #: the kernels of iterations whose sentinel was lost.
    next_sentinel_missing: bool = False
    kernels: list[Dispatch] = field(default_factory=list)


@dataclass
class Ownership:
    #: "host_ranges", "sentinel_index" or "sentinel_order".
    marker: str
    windows: list[Window]
    #: reason -> [dispatches, total ns]
    unowned: dict[str, list[int]]


def read_capture(path: Path) -> Capture:
    with Path(path).open("rb") as handle:
        magic = handle.read(len(SQLITE_MAGIC))
    return read_rocpd(path) if magic == SQLITE_MAGIC else read_kineto(path)


def assign_iterations(capture: Capture) -> Ownership:
    sentinels = [item for item in capture.dispatches if SENTINEL_KERNEL in item.name]
    kernels = [item for item in capture.dispatches if SENTINEL_KERNEL not in item.name]
    ranges = [
        Window(parsed[0], parsed[1], marker.start_ns, marker.end_ns, marker.tid)
        for marker in capture.markers
        if (parsed := _parse_label(marker.label)) is not None
    ]
    unlaunched = sum(item.launched_by is None for item in kernels)
    if ranges and not unlaunched:
        _check_ranges(capture.path, ranges)
        return _by_host_range(ranges, kernels)
    if sentinels:
        return _by_sentinel(capture, sentinels, kernels)
    if ranges:
        raise ValueError(
            f"{capture.path}: {unlaunched} of {len(kernels)} kernels have no record of the host "
            "call that launched them, so the iteration ranges cannot own them; capture the HIP "
            "API as well (rocprofv3 --hip-runtime-trace) or launch sentinel kernels"
        )
    raise ValueError(
        f"{capture.path}: the capture has no iteration marker, neither "
        f"`vllm_iteration(N): phase` host ranges nor {SENTINEL_KERNEL} kernels"
    )


def _check_ranges(path: str, ranges: list[Window]) -> None:
    """Every launch must fall in one iteration, and in one innermost phase of it.

    So the ranges of one thread are apart or strictly nested, only ranges of one
    iteration nest, and an iteration does not come back after another one.
    """
    invalid = [item for item in ranges if item.start_ns <= 0 or item.end_ns < item.start_ns]
    if invalid:
        raise ValueError(
            f"{path}: {len(invalid)} iteration markers have no valid start and end "
            f"(first: {_name(invalid[0])})"
        )
    by_thread: dict[int, list[Window]] = defaultdict(list)
    for window in sorted(ranges, key=lambda item: (item.start_ns, -item.end_ns)):
        if window.end_ns > window.start_ns:
            by_thread[window.tid].append(window)
    for windows in by_thread.values():
        open_ranges: list[Window] = []
        last_iteration: dict[tuple[int, str], int] = {}
        changes = 0
        for previous, window in zip([None, *windows], windows):
            while open_ranges and open_ranges[-1].end_ns <= window.start_ns:
                open_ranges.pop()
            if open_ranges:
                outer = open_ranges[-1]
                same_bounds = (outer.start_ns, outer.end_ns) == (window.start_ns, window.end_ns)
                if (
                    outer.iteration != window.iteration
                    or window.end_ns > outer.end_ns
                    or same_bounds
                ):
                    raise ValueError(
                        f"{path}: iteration markers {_name(outer)} and {_name(window)} overlap on "
                        "one thread, so a launch in both has no single owner"
                    )
            open_ranges.append(window)
            changes += previous is not None and previous.iteration != window.iteration
            key = (window.iteration, window.phase)
            if last_iteration.setdefault(key, changes) != changes:
                raise ValueError(
                    f"{path}: {_name(window)} repeats a marker from before another iteration; the "
                    "capture holds two different iterations with one number"
                )


def _name(window: Window) -> str:
    return f"({window.iteration}): {window.phase} [{window.start_ns}, {window.end_ns})"


def _by_host_range(ranges: list[Window], kernels: list[Dispatch]) -> Ownership:
    by_thread: dict[int, list[Window]] = defaultdict(list)
    for window in sorted(ranges, key=lambda item: (item.start_ns, -item.end_ns)):
        by_thread[window.tid].append(window)
    starts = {tid: [item.start_ns for item in windows] for tid, windows in by_thread.items()}
    # The latest end among a thread's ranges up to each one: once it is behind
    # the launch, no earlier range can contain it.
    latest_end = {}
    for tid, windows in by_thread.items():
        ends = [windows[0].end_ns]
        for window in windows[1:]:
            ends.append(max(ends[-1], window.end_ns))
        latest_end[tid] = ends

    unowned: dict[str, list[int]] = {}
    for kernel in kernels:
        call = kernel.launched_by
        windows = by_thread.get(call.tid)
        if windows is None:
            _count(unowned, OTHER_THREAD, kernel)
            continue
        index = bisect.bisect_right(starts[call.tid], call.start_ns) - 1
        while index >= 0 and latest_end[call.tid][index] > call.start_ns:
            if windows[index].end_ns > call.start_ns:
                windows[index].kernels.append(kernel)
                break
            index -= 1
        else:
            _count(unowned, OUTSIDE, kernel)
    return Ownership("host_ranges", ranges, unowned)


def _by_sentinel(capture: Capture, sentinels: list[Dispatch], kernels: list[Dispatch]) -> Ownership:
    sentinels = sorted(sentinels, key=lambda item: item.launch_id)
    if any(b.start_ns <= a.start_ns for a, b in zip(sentinels, sentinels[1:])):
        raise ValueError(
            f"{capture.path}: the sentinels did not run in launch order, so they do not separate "
            "iterations"
        )
    without_grid = sum(item.groups_y is None for item in sentinels)
    if without_grid == len(sentinels):
        # The format has no launch grid. Sentinels are one per forward, so their
        # order numbers the iterations, but only relative to this capture.
        marker, indices = "sentinel_order", list(range(len(sentinels)))
    elif without_grid:
        raise ValueError(
            f"{capture.path}: {without_grid} of {len(sentinels)} sentinels have no launch grid, so "
            "they do not state their iteration"
        )
    else:
        marker, indices = "sentinel_index", [item.groups_y - 1 for item in sentinels]
        if indices[0] < 0 or any(b <= a for a, b in zip(indices, indices[1:])):
            raise ValueError(
                f"{capture.path}: the sentinels carry iterations {indices[:8]}..., which do not "
                "increase"
            )
    last_end = max(item.end_ns for item in capture.dispatches)
    windows = [
        Window(
            iteration, "forward", sentinel.start_ns, following.start_ns if following else last_end
        )
        for iteration, sentinel, following in zip(
            indices, sentinels, [*sentinels[1:], None], strict=True
        )
    ]
    windows[-1].to_capture_end = True
    for window, following in zip(windows, windows[1:]):
        window.next_sentinel_missing = following.iteration != window.iteration + 1
    launch_ids = [item.launch_id for item in sentinels]
    unowned: dict[str, list[int]] = {}
    for kernel in kernels:
        index = bisect.bisect_right(launch_ids, kernel.launch_id) - 1
        if index < 0:
            _count(unowned, BEFORE_FIRST, kernel)
        else:
            windows[index].kernels.append(kernel)
    return Ownership(marker, windows, unowned)


def _count(unowned: dict[str, list[int]], reason: str, kernel: Dispatch) -> None:
    entry = unowned.setdefault(reason, [0, 0])
    entry[0] += 1
    entry[1] += kernel.duration_ns


def parse_captures(
    paths: list[Path],
    metrics_jsonl: Path | None = None,
    iteration_start: int | None = None,
    iteration_end: int | None = None,
    *,
    default_stage: str = "all",
    top_n: int = 12,
) -> dict:
    """The normalized document of one engine's ranks, `paths[r]` being rank `r`."""
    if None not in (iteration_start, iteration_end) and iteration_start > iteration_end:
        raise ValueError("iteration_start must not exceed iteration_end")
    _check_names(paths)
    captures = [read_capture(path) for path in paths]
    _check_same_run(captures)
    owned = [assign_iterations(capture) for capture in captures]
    markers = {item.marker for item in owned}
    if len(markers) > 1:
        raise ValueError(f"the ranks use different iteration markers: {sorted(markers)}")

    rank_metrics, dummies = load_metrics_and_dummies(metrics_jsonl)
    if rank_metrics and markers == {"sentinel_order"}:
        raise ValueError(
            "these captures only number iterations from their own start, so they cannot be joined "
            "with metrics"
        )
    if dummies or any(dp_rank != 0 for dp_rank, _ in rank_metrics):
        raise ValueError("the metrics hold several data-parallel ranks; parse one replica's ranks")
    metrics = aggregate_metrics_by_iteration(rank_metrics)

    requested = [
        [
            window
            for window in ownership.windows
            if (iteration_start is None or window.iteration >= iteration_start)
            and (iteration_end is None or window.iteration <= iteration_end)
        ]
        for ownership in owned
    ]
    complete, left_out = _complete_iterations(requested)
    if not complete:
        raise ValueError(
            "no requested iteration is complete on every rank: "
            + ("; ".join(map(_describe, left_out[:5])) or "the captures hold none of them")
        )
    if metrics and (unknown := sorted(complete - set(metrics))):
        raise ValueError(f"iterations {unknown[:8]} have no metrics record")

    ranges: list[RangeStats] = []
    summaries = []
    for rank, (capture, ownership) in enumerate(zip(captures, owned, strict=True)):
        kept = [window for window in requested[rank] if window.iteration in complete]
        worker = Worker(capture.pid, capture.pid, f"rank{rank}", rank)
        for window in kept:
            stage = iteration_kind(metrics.get(window.iteration), default_stage)
            ranges.append(_range_stats(window, worker, stage))
        summaries.append(_summary(rank, capture, ownership, requested[rank], kept))
    _check_ranks_overlap(ranges)

    document = build_parsed_document(
        ranges,
        sqlite=", ".join(capture.path for capture in captures),
        iteration_start=iteration_start,
        iteration_end=iteration_end,
        range_mode="phases",
        scanned_kernel_rows=sum(item.kernel_count for item in ranges),
        jit_module_loads=0,
        metrics=metrics,
        rank_metrics=rank_metrics,
        forwards=forward_index(rank_metrics, dummies),
        dp_rank_by_device={rank: 0 for rank in range(len(captures))},
        tp_size=len(captures),
        replica_ranks=len(captures),
        top_n=top_n,
    )
    # Module loads are not read from these captures. Leave the fields out rather
    # than state that no iteration compiled anything.
    del document["jit_module_loads"]
    for detail in document["iteration_details"]:
        for row in (detail, *detail["ranges"]):
            del row["jit_module_loads"], row["jit_stall_ns"]
    return {
        **document,
        "source": captures[0].kind,
        "iteration_marker": owned[0].marker,
        "iterations_left_out": left_out,
        "captures": summaries,
        "collectives_disjoint_across_ranks": _disjoint_collectives(ranges),
    }


def _complete_iterations(requested: list[list[Window]]) -> tuple[set[int], list[dict]]:
    """The iterations every rank ran, and what each other one lacks."""
    phases: list[dict[int, Counter[str]]] = []
    kernels: list[Counter[int]] = []
    open_ended: list[set[int]] = []
    for windows in requested:
        phases.append(defaultdict(Counter))
        kernels.append(Counter())
        open_ended.append({item.iteration for item in windows if item.next_sentinel_missing})
        for window in windows:
            phases[-1][window.iteration][window.phase] += 1
            kernels[-1][window.iteration] += len(window.kernels)
    ranks = range(len(requested))
    complete, left_out = set(), []
    for iteration in sorted({window.iteration for windows in requested for window in windows}):
        idle = [rank for rank in ranks if not kernels[rank][iteration]]
        active = [rank for rank in ranks if rank not in idle]
        other = [r for r in active if phases[r][iteration] != phases[active[0]][iteration]]
        unclosed = [rank for rank in ranks if iteration in open_ended[rank]]
        if idle or other or unclosed:
            left_out.append(
                {
                    "iteration": iteration,
                    "ranks_without_kernels": idle,
                    "ranks_with_other_phases": other,
                    "ranks_without_next_sentinel": unclosed,
                }
            )
        else:
            complete.add(iteration)
    return complete, left_out


def _describe(entry: dict) -> str:
    reasons = []
    if entry["ranks_without_kernels"]:
        reasons.append(f"no kernels from ranks {entry['ranks_without_kernels']}")
    if entry["ranks_with_other_phases"]:
        reasons.append(f"other phases on ranks {entry['ranks_with_other_phases']}")
    if entry["ranks_without_next_sentinel"]:
        reasons.append(
            f"no sentinel right after it on ranks {entry['ranks_without_next_sentinel']}"
        )
    return f"iteration {entry['iteration']} has {' and '.join(reasons)}"


def _range_stats(window: Window, worker: Worker, stage: str) -> RangeStats:
    item = RangeStats(
        iteration=window.iteration,
        phase=window.phase,
        stage=stage,
        worker=worker,
        start=window.start_ns,
        end=window.end_ns,
        emitting_global_tid=window.tid,
    )
    for kernel in sorted(window.kernels, key=lambda kernel: (kernel.start_ns, kernel.launch_id)):
        category = kernel_category(kernel.name)
        item.intervals.append((kernel.start_ns, kernel.end_ns))
        item.kernel_count += 1
        item.sum_ns += kernel.duration_ns
        item.category_ns[category] += kernel.duration_ns
        item.kernel_name_ns[kernel.name] += kernel.duration_ns
        item.kernel_name_count[kernel.name] += 1
        item.kernel_events.append(
            KernelEvent(
                start=kernel.start_ns,
                end=kernel.end_ns,
                name=kernel.name,
                category=category,
                stream_id=kernel.stream_id,
                correlation_id=kernel.launch_id,
            )
        )
    return item


def _summary(
    rank: int,
    capture: Capture,
    ownership: Ownership,
    requested: list[Window],
    kept: list[Window],
) -> dict:
    """Where every dispatch of one capture went."""
    all_owned, in_requested, in_iterations = (
        sum(len(window.kernels) for window in windows)
        for windows in (ownership.windows, requested, kept)
    )
    early = sum(
        item.launched_by is not None and item.start_ns < item.launched_by.start_ns
        for item in capture.dispatches
    )
    unowned = {
        reason: {"dispatches": count, "total_ns": total}
        for reason, (count, total) in sorted(ownership.unowned.items())
    }
    return {
        "rank": rank,
        "path": capture.path,
        "gpu": capture.gpu,
        "dispatches": len(capture.dispatches),
        "in_iterations": in_iterations,
        "in_left_out_iterations": in_requested - in_iterations,
        "outside_requested_iterations": all_owned - in_requested,
        "sentinels": sum(SENTINEL_KERNEL in item.name for item in capture.dispatches),
        "in_no_iteration": unowned,
        # Not kernels, so no iteration holds them.
        "memory_operations_not_included": (
            None
            if capture.memory_operations is None
            else dict(zip(("count", "total_ns"), capture.memory_operations, strict=True))
        ),
        # Impossible on one clock: the profiler's host and GPU times disagree.
        "started_before_launch": early,
        "iteration_running_to_capture_end": next(
            (window.iteration for window in kept if window.to_capture_end), None
        ),
    }


def _check_names(paths: list[Path]) -> None:
    """The order of the arguments is the rank order; names that say otherwise win."""
    dp_ranks = set()
    for rank, path in enumerate(paths):
        named = _RANK_IN_NAME.findall(Path(path).name)
        if named and int(named[-1]) != rank:
            raise ValueError(f"{path} is given as rank {rank} but is named rank {named[-1]}")
        dp_ranks.update(_DP_IN_NAME.findall(Path(path).name))
    if len(dp_ranks) > 1:
        raise ValueError(
            f"the captures are named for data-parallel ranks {sorted(dp_ranks)}; parse one "
            "replica's ranks"
        )


def _check_same_run(captures: list[Capture]) -> None:
    for rank, capture in enumerate(captures):
        if capture.rank is not None and capture.rank != rank:
            raise ValueError(
                f"{capture.path} is given as rank {rank} but states rank {capture.rank}"
            )
    if len({capture.kind for capture in captures}) > 1:
        raise ValueError("the ranks mix rocpd and Kineto captures, whose clocks differ")
    if len({capture.identity for capture in captures}) != len(captures):
        raise ValueError("one capture is given for more than one rank")
    if len(captures) > 1 and (unstated := [c.path for c in captures if c.clock is None]):
        raise ValueError(
            f"{unstated} do not state their clock (rocpd machine_id, Kineto baseTimeNanoseconds), "
            "so their timestamps cannot be compared across ranks"
        )
    if len({capture.clock for capture in captures}) > 1:
        raise ValueError(
            "the ranks' timestamps are not on one clock (different nodes, or different Kineto "
            "baseTimeNanoseconds)"
        )


def _check_ranks_overlap(ranges: list[RangeStats]) -> None:
    """Tensor-parallel peers run an iteration together; if not, the clocks differ."""
    spans: dict[int, dict[int, tuple[int, int]]] = defaultdict(dict)
    for item in ranges:
        for start, end in item.intervals:
            seen = spans[item.iteration].get(item.worker.device_id, (start, end))
            spans[item.iteration][item.worker.device_id] = (min(seen[0], start), max(seen[1], end))
    for iteration, by_rank in sorted(spans.items()):
        latest_start = max(start for start, _ in by_rank.values())
        earliest_end = min(end for _, end in by_rank.values())
        if latest_start > earliest_end:
            raise ValueError(
                f"iteration {iteration}: one rank's kernels start {latest_start - earliest_end} ns "
                "after another's end; the ranks are not on one clock or not the same run"
            )


def _disjoint_collectives(ranges: list[RangeStats]) -> dict | None:
    """How often one rank's collective kernel ended before a peer's began.

    An all-reduce or all-gather cannot do that on one clock, so a nonzero count
    questions the time axis. It is not an error: one-directional operations may.
    `None` when the ranks have no collective kernels to pair.
    """
    by_window: dict[tuple[int, str], dict[int, list[KernelEvent]]] = defaultdict(dict)
    for item in ranges:
        events = [event for event in item.kernel_events if event.category == "nccl_collective"]
        by_window[item.iteration, item.phase].setdefault(item.worker.device_id, []).extend(events)
    ranks = {item.worker.device_id for item in ranges}
    compared = disjoint = largest_gap = unpaired = 0
    for by_rank in by_window.values():
        counts = {len(events) for events in by_rank.values()}
        if len(by_rank) != len(ranks) or len(counts) != 1:
            unpaired += 1
            continue
        for peers in zip(*by_rank.values(), strict=True):
            gap = max(event.start for event in peers) - min(event.end for event in peers)
            compared += 1
            disjoint += gap > 0
            largest_gap = max(largest_gap, gap)
    if len(ranks) == 1 or not (compared or unpaired):
        return None
    return {
        "compared": compared,
        "disjoint": disjoint,
        "largest_gap_ns": largest_gap,
        "windows_with_unequal_counts": unpaired,
    }


def _report(document: dict) -> list[str]:
    lines = [
        f"iteration marker: {document['iteration_marker']}",
        f"{len(document['iterations'])} iterations, {document['iterations'][0]} to "
        f"{document['iterations'][-1]}",
        *(f"left out: {_describe(entry)}" for entry in document["iterations_left_out"]),
    ]
    for item in document["captures"]:
        lines.append(
            f"rank {item['rank']}: {item['in_iterations']} of {item['dispatches']} dispatches "
            f"included; {item['sentinels']} sentinels, {item['in_left_out_iterations']} in "
            f"iterations left out, {item['outside_requested_iterations']} not requested"
        )
        for reason, entry in item["in_no_iteration"].items():
            lines.append(
                f"  not included: {entry['dispatches']} dispatches "
                f"({entry['total_ns'] / 1e6:.3f} ms) {reason}"
            )
        memory = item["memory_operations_not_included"]
        if memory is None:
            lines.append("  the capture holds no memory operations (absent, or not traced)")
        else:
            lines.append(
                f"  not included: {memory['count']} memory operations "
                f"({memory['total_ns'] / 1e6:.3f} ms)"
            )
        if item["started_before_launch"]:
            lines.append(
                f"  WARNING: {item['started_before_launch']} kernels start before their launch; "
                "the capture's host and GPU times disagree"
            )
        if item["iteration_running_to_capture_end"] is not None:
            lines.append(
                f"  iteration {item['iteration_running_to_capture_end']} runs to the end of the "
                "capture: no later sentinel closes it"
            )
    collectives = document["collectives_disjoint_across_ranks"]
    if collectives and collectives["disjoint"]:
        lines.append(
            f"WARNING: {collectives['disjoint']} of {collectives['compared']} collectives do not "
            f"overlap across ranks (gap up to {collectives['largest_gap_ns']} ns); check the clocks"
        )
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m alignment parse-rocm",
        description="Parse one ROCm capture per rank into the normalized alignment files",
    )
    parser.add_argument(
        "--captures",
        type=Path,
        nargs="+",
        required=True,
        help="rocprofv3 rocpd databases or PyTorch profiler traces, one per rank in rank order",
    )
    parser.add_argument("--metrics", type=Path, default=None, help="engine iteration metrics JSONL")
    parser.add_argument("--iteration-start", type=int, default=None)
    parser.add_argument("--iteration-end", type=int, default=None)
    parser.add_argument(
        "--default-stage", default="all", help="stage of every iteration when no metrics are given"
    )
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True, help="write parsed.json here")
    parser.add_argument(
        "--sequences-output", type=Path, required=True, help="write kernel_sequences.json here"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    document = parse_captures(
        args.captures,
        args.metrics,
        args.iteration_start,
        args.iteration_end,
        default_stage=args.default_stage,
        top_n=args.top_n,
    )
    write_parsed(args.output, document)
    write_kernel_sequences(args.sequences_output, document, args.output)
    for line in _report(document):
        print(line)
    print(f"wrote {args.output}, {kernel_rows_path(args.output).name} and {args.sequences_output}")
    return 0
