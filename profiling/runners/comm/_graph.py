"""The one timer of the multi-GPU runners.

A row is the time of one call that all ranks start together: from the moment every rank
has arrived until the last kernel of the slowest one ends. A gap a step may show before the
call starts is not in it.

A serving step replays its collectives inside a CUDA graph. The timer replays one graph
that holds ``GRAPH_CALLS`` times a call and a meeting, and takes from CUPTI's records, for
every call, the time from the last rank out of the meeting before it to the end of the last
rank's last kernel. The row is the median over the calls and the replays.

* The meeting is a one-element all-reduce, in which every rank waits for the last. After
  it the first kernels of 8 B200s start within 6-7 us, also when the hosts launch the
  graph 3.5 ms apart; without it, 100-140 us and 3.5 ms.
* Every call needs its own. Back to back, a rank that is done, or a root that only sends,
  starts the next call while the others still work on this one, and the calls overlap: a
  33.5 MB broadcast over 4 B200s read 78 us instead of 154, a reduce-scatter of 32,768
  rows from one of 4 GPUs 534 instead of 629.
* The meeting's own time cannot be measured alone and taken off: on 8 B200s it is 17-18 us
  after another meeting and 15-22 us after a call, depending on the call.
* A call that computes too, as the mega MoE, slows down when it meets the power limit. The
  graph is replayed for 0.3 s before anything is timed, and CUPTI records all replays in one
  window: with a window for each, the GPUs rested in between, and a mega MoE of 1,024 tokens
  read 795, 800 and 984 us in three replays in a row. The window starts with such replays as
  well: with two of 20 ms, that MoE read 793-865 us and 19-50 us less than without CUPTI.
* CUPTI may slow a call. The graph is therefore replayed without it as well, timed by two
  events in it, and so is one without the calls. What CUPTI adds to a turn, less what it adds
  to a turn without the call, may be 2.5 us or 2% of the row; past that the call is timed
  again, three times in all. If none passes, the row is the middle one of the three readings,
  stored with its doubt (``DoubtfulTime``): at the power limit some calls never hold still.
  A turn without CUPTI is the mean of one timed before the window and one after it, because
  a call at the power limit does not hold still: over 4 B200s a mega MoE of 1.08 ms took
  1,174, 1,197 and 1,181 us a turn without CUPTI, and 1,173 and 1,188 in the windows between.
  The KDA state exchange over 4 B200s takes 9-18 us longer under CUPTI. On another machine
  with 8 B200s it added 3-4 us to a turn with a mega MoE of 4 or 24 tokens, and as much to
  the meetings and the L2 clear alone. The row itself is CUPTI's, with nothing taken off.
* A rank without a call only meets. Its records tell whether the meeting held, but the time
  runs from the last to leave of the ranks that call: another may leave later still.

Nothing else that spans several GPUs may run on the machine. With two groups of ranks side by
side on 8 B200s, 10 of the rows left the limits below that each group kept when alone, 9 were
refused, and some calls stood still for milliseconds. The cause is not known.

CUPTI gives the records of all GPUs on one clock, the host's, but on 8 B200s one GPU drifted off
it by 1 us a row, to 3 us, and in one row was 6 us late. The host therefore launches kernels one
by one at the end of the window. From the launch to the kernel's start, and from its end to the
host's seeing it, a late clock lengthens the first and shortens the second. Half the difference,
less its mean over the GPUs, is taken off that GPU's records. In 16 all-reduces of 3-70 us on 4
and 8 B200s that left the ends on the GPUs 0.2-0.8 us apart; without it seven were 0.1-0.4 apart
and nine 0.5-4.7. A time that needs one GPU's clock only bounds the error too: (call, call,
meeting) less (call, meeting), by events and without CUPTI, for calls in which every rank holds
the same amount. On 8 B200s 21 such calls of 4-970 us came to the row within 1.0 us or 0.5%.
``all_reduce/nccl`` came out 4-6 us longer at two of three sizes, on 4 B200s as well. Its second
call follows a call instead of a meeting, which lengthens the meeting, an NCCL all-reduce too,
by as much.

A call that only moves data finds its buffers in L2, as in a step, where the exchange reads
what the kernel before it just wrote. One that also computes with a layer's weights
(``reads_weights``) finds nothing there, because a step uses each layer's weights once. L2 is
then cleared after the ranks have met, as the one-GPU timer clears it, and they meet again:
the clear is in no call's time and disturbs no rank that is still at work. With its weights
in L2, a turn with a mega MoE of 4 tokens over 8 B200s took 52.3 us instead of 60.4.

Every rank must capture the same number of calls or the group deadlocks, so the count
is a constant. A captured call also fixes which buffer set it uses, and some collectives
rotate through two sets, others through three; ``GRAPH_CALLS`` is a multiple of six so
that every replay ends where the next one starts.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from functools import lru_cache
from statistics import median
from typing import Any, NamedTuple

from profiling.profilers.board import wait_for_full_clock
from profiling.runners.metrics import DoubtfulTime, RefusedTime, TracedTime

GRAPH_CALLS = 24
_EAGER_CALLS = 6  # JIT, connection setup and allocator warmup.
# Replays of a phase, as many with CUPTI as without. A call at the power limit is up to 3%
# longer or shorter from one replay to the next, so a phase lasts 0.1 s where 50 do.
_REPLAYS = 5
_PHASE_US = 100_000
_MAX_REPLAYS = 50
_DROPPED_REPLAYS = 2  # The first ones under CUPTI.
# A call that also computes may run into the power limit, 40 to 210 ms after it starts
# (``profiling.profilers.timer``): replayed that long before it is timed.
_LEAD_US = 300_000
_MAX_LEAD = 500
# Kernels the host launches one by one at the end of the window, to compare the GPUs' clocks.
_CLOCK_KERNELS = 100
# What CUPTI may add to a call: the larger of the two.
_SLOWED_US = 2.5
_SLOWED_SHARE = 0.02
# How often a call that CUPTI changes by more is timed, the first time included.
_TRIES = 3


def collective_time_ms(
    torch,
    run_once: Callable[[], None] | None,
    group=None,
    *,
    reads_weights: bool = False,
) -> float:
    """Milliseconds per call. A rank that takes no part passes ``run_once=None``; it still
    joins every barrier and every meeting. All ranks (``group``, by default the whole world)
    return the same time, or the same ``RefusedTime``. A reading CUPTI changes too much is taken
    again, up to ``_TRIES`` in all, then stored with its doubt. ``reads_weights``: the call also
    computes with a layer's weights, and finds none of its data in L2."""
    import torch.distributed as dist

    from profiling.profilers.cupti_kernel_profiler import (
        kernel_activity_profiler,
        l2_clear_buffer,
    )

    meeting, hosts = _group(group, "nccl"), _group(group, "gloo")
    token = torch.ones(1, device="cuda")
    clear_buffer = l2_clear_buffer("cuda") if reads_weights else None

    def meet() -> None:
        dist.all_reduce(token, group=meeting)

    def between() -> None:
        """What runs between two calls, the ranks' meeting last."""
        meet()
        if clear_buffer is not None:
            clear_buffer.sum()
            meet()

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        between()
        if run_once is not None:
            for _ in range(_EAGER_CALLS):
                run_once()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)

    def turning(call: Callable[[], None] | None):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            between()
            for i in range(GRAPH_CALLS):
                if call is not None:
                    call()
                between()
                # The first turn is untimed: it brings the ranks to where the others start.
                if i == 0:
                    start.record()
            end.record()
        return graph

    def replay(graph, count: int) -> None:
        for _ in range(count):
            # A sending root never waits for its receivers, so it could run replays ahead.
            # The hosts' own barrier: an NCCL one is a kernel among CUPTI's records.
            dist.barrier(group=hosts)
            graph.replay()
            torch.cuda.synchronize()

    def turns(graph, count: int) -> list[float]:
        """Microseconds a turn, of each replay."""
        times = []
        for _ in range(count):
            replay(graph, 1)
            times.append(1e3 * start.elapsed_time(end) / (GRAPH_CALLS - 1))
        return times

    def gather(mine) -> list[Any]:
        ranks = [None] * dist.get_world_size(group)
        dist.all_gather_object(ranks, mine, group=hosts)
        return ranks

    profiler = kernel_activity_profiler()

    def records_of(body: Callable[[], None]) -> int:
        alone = torch.cuda.CUDAGraph()
        with torch.cuda.graph(alone):
            body()
        profiler.start()
        replay(alone, 1)
        return len(profiler.stop())

    sizes = records_of(between), records_of(meet)
    graph, idle = turning(run_once), turning(None)
    # Each rank waits for its own GPU; the first barrier then holds them all.
    wait_for_full_clock()
    idle_without = turns(idle, _REPLAYS)
    profiler.start()
    idle_slowed = turns(idle, _DROPPED_REPLAYS + _REPLAYS)[_DROPPED_REPLAYS:]
    profiler.stop()
    turn_us = max(gather(turns(graph, 2)[-1]))
    lead = min(_MAX_LEAD, math.ceil(_LEAD_US / (turn_us * GRAPH_CALLS)))
    phase = math.ceil(_PHASE_US / (turn_us * GRAPH_CALLS)) if reads_weights else 0
    count = min(_MAX_REPLAYS, max(_REPLAYS, phase))
    # One window for all replays: to open or close one takes long enough for the clock to
    # recover, so a call that computes gets its lead again inside.
    dropped = max(_DROPPED_REPLAYS, lead) if reads_weights else _DROPPED_REPLAYS

    def reading() -> TracedTime:
        replay(graph, lead)
        before = turns(graph, count)
        profiler.start()
        slowed = turns(graph, dropped + count)
        launched = []
        for _ in range(_CLOCK_KERNELS):
            at = time.clock_gettime_ns(time.CLOCK_REALTIME)
            token.add_(0)
            torch.cuda.synchronize()
            launched.append((at, time.clock_gettime_ns(time.CLOCK_REALTIME)))
        records = sorted(profiler.stop(), key=lambda item: item["start_ns"])
        replays = _replays(records[:-_CLOCK_KERNELS], len(slowed), *sizes)
        replay(graph, dropped)
        after = turns(graph, count)
        mine = _Rank(
            run_once is not None,
            (idle_without, idle_slowed, before, slowed[dropped:], after),
            replays[dropped:],
            _clock_late(records[-_CLOCK_KERNELS:], launched),
        )
        return _row_ms(_on_one_clock(gather(mine)))

    # Every rank computes the same reading from what all gathered, so all stop at the same try.
    doubtful = []
    while len(doubtful) < _TRIES:
        found = reading()
        if not isinstance(found, DoubtfulTime):
            return found
        doubtful.append(found)
    return _middle(doubtful)


class _Turn(NamedTuple):
    """One turn on one rank, in ns: the first start and the last end of the meeting before the
    call, and the first start and the last end of the call's own kernels, None without any."""

    arrived: int
    met: int
    started: int | None
    done: int | None


class _Rank(NamedTuple):
    """What one rank measured."""

    calls: bool  # False: it only meets.
    # Microseconds a turn, of each replay: without a call, without CUPTI and with it; then with
    # the call, before CUPTI, with it and after it.
    turns_us: tuple[list[float], list[float], list[float], list[float], list[float]]
    replays: list[list[_Turn] | str]  # Or what is wrong with a replay's records.
    clock_late: int  # ns by which this GPU's records are late, plus what all GPUs share.


def _clock_late(records: list[dict], launched: list[tuple[int, int]]) -> int:
    """From the host's launch of a kernel to its start, and from its end to the host's seeing it:
    a late clock lengthens the first and shortens the second, a slow path to the GPU lengthens
    both. Of each the lower quartile: either may be held up, neither comes early."""
    pairs = list(zip(records, launched, strict=True))
    to_start = sorted(item["start_ns"] - at for item, (at, _) in pairs)
    to_seen = sorted(seen - item["end_ns"] for item, (_, seen) in pairs)
    return (to_start[len(pairs) // 4] - to_seen[len(pairs) // 4]) // 2


def _on_one_clock(ranks: list[_Rank]) -> list[_Rank]:
    """Each rank's times, less what its clock is later than the ranks' mean."""
    mean = sum(rank.clock_late for rank in ranks) / len(ranks)

    def moved(rank: _Rank) -> _Rank:
        by = round(rank.clock_late - mean)
        replays = [
            replay
            if isinstance(replay, str)
            else [_Turn(*(at if at is None else at - by for at in turn)) for turn in replay]
            for replay in rank.replays
        ]
        return rank._replace(replays=replays)

    return [moved(rank) for rank in ranks]


def _replays(
    records: list[dict], count: int, between: int, meeting: int
) -> list[list[_Turn] | str]:
    """The turns of each of ``count`` replays in one CUPTI window."""
    each, rest = divmod(len(records), count)
    if rest:
        return [f"{len(records)} records in {count} replays"] * count
    records = sorted(records, key=lambda item: item["start_ns"])
    return [_turns(records[i * each : (i + 1) * each], between, meeting) for i in range(count)]


def _turns(records: list[dict], between: int, meeting: int) -> list[_Turn] | str:
    """The turns of one replay on this rank, or what is wrong with its records. ``between``
    records lie between two calls, the last ``meeting`` of them the meeting."""
    # A GPU by itself has no meeting: its call follows the end of the clears.
    meeting = meeting or between
    turn, rest = divmod(len(records) - between, GRAPH_CALLS)
    if rest or not 0 < meeting <= between <= turn:
        return f"{len(records)} records in {GRAPH_CALLS} turns, {between} between two calls"
    names = [item["name"] for item in records]
    turns = []
    for at in range(0, len(records) - between, turn):
        met = records[at + between - meeting : at + between]
        call = records[at + between : at + turn]
        if names[at : at + between] != names[-between:]:
            return f"{names[at]} where a meeting should be"
        turns.append(
            _Turn(
                met[0]["start_ns"],
                max(item["end_ns"] for item in met),
                min((item["start_ns"] for item in call), default=None),
                max((item["end_ns"] for item in call), default=None),
            )
        )
    return turns


def _middle(readings: list[DoubtfulTime]) -> DoubtfulTime:
    """The reading in the middle, with what all of them were."""
    chosen = sorted(readings)[len(readings) // 2]
    doubt = (
        f"CUPTI changed the call by more than {_SLOWED_US} us and {_SLOWED_SHARE:.0%} in each of"
    )
    doubt += f" {len(readings)} readings: " + ", ".join(one.doubt for one in readings)
    return DoubtfulTime(float(chosen), doubt, chosen.trace, retries=len(readings) - 1)


def _row_ms(ranks: list[_Rank]) -> TracedTime:
    """The row, in doubt when CUPTI changed the call, or why there is none, and what else the
    ranks' records say about it."""
    late = [rank.clock_late / 1e3 for rank in ranks]
    trace: dict[str, Any] = {
        "timer": "collective",
        "ranks": len(ranks),
        "clock_late_by_rank_us": [us - sum(late) / len(late) for us in late],
    }
    if not any(rank.calls for rank in ranks):
        return RefusedTime("no rank has a call", trace)
    times, held, left, started = [], [], [], []
    for replay in zip(*(rank.replays for rank in ranks), strict=True):
        wrong = [turns for turns in replay if isinstance(turns, str)]
        if wrong:
            return RefusedTime(f"CUPTI's records do not fit the graph: {wrong[0]}", trace)
        # The first turn starts as the ranks arrive from the host.
        for turn in list(zip(*replay, strict=True))[1:]:
            held.append((min(one.met for one in turn) - max(one.arrived for one in turn)) / 1e3)
            trace["ranks_are_in_the_meeting_together_us"] = [median(held), min(held)]
            if held[-1] < 0:
                why = "a GPU left a meeting before the last one came: the GPUs' clocks disagree"
                return RefusedTime(why, trace)
            calls = [one for one, rank in zip(turn, ranks, strict=True) if rank.calls]
            if any(one.done is None for one in calls):
                return RefusedTime("CUPTI has no kernel of a rank's call", trace)
            if any(one.started >= one.done for one in calls):
                return RefusedTime("a rank's call ends before it starts", trace)
            if any(one.done and not rank.calls for one, rank in zip(turn, ranks, strict=True)):
                return RefusedTime("a rank without a call has kernels of one", trace)
            met, starts = [one.met for one in calls], [one.started for one in calls]
            times.append((max(one.done for one in calls) - max(met)) / 1e3)
            left.append((max(met) - min(met)) / 1e3)
            started.append((max(starts) - min(starts)) / 1e3)
    if min(times) <= 0:
        return RefusedTime(f"a call of {min(times):.1f} us", trace)
    row = median(times)
    # The ranks end a replay together: its slowest rank's turn is the turn.
    idle, idle_slowed, before, turn_slowed, after = (
        median(max(us) for us in zip(*(rank.turns_us[i] for rank in ranks), strict=True))
        for i in range(5)
    )
    whole, alone = turn_slowed - (before + after) / 2, idle_slowed - idle
    limit = max(_SLOWED_US, _SLOWED_SHARE * row)
    trace |= {
        "row_us": row,
        "a_turn_before_and_after_cupti_us": [before, after],
        "cupti_adds_to_a_turn_us": whole,
        "cupti_adds_to_a_turn_without_the_call_us": alone,
        "cupti_adds_to_the_call_us": whole - alone,
        "kept_by_the_difference_only": abs(whole) > limit >= abs(whole - alone),
        "ranks_leave_the_meeting_within_us": [median(left), max(left)],
        "ranks_start_the_call_within_us": [median(started), max(started)],
    }
    if abs(whole - alone) > limit:
        return DoubtfulTime(row / 1e3, f"{row:.1f} us ({whole - alone:+.1f})", trace)
    return TracedTime(row / 1e3, trace)


@lru_cache(maxsize=8)
def _group(group, backend: str):
    """The ranks of ``group`` as a group of ``backend``; the launchers set up one or the other."""
    import torch.distributed as dist

    ranks = (
        list(range(dist.get_world_size())) if group is None else dist.get_process_group_ranks(group)
    )
    return dist.new_group(ranks, backend=backend, use_local_synchronization=True)
