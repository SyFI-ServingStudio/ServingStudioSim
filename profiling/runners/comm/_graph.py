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
  read 795, 800 and 984 us in three replays in a row.
* CUPTI may slow a call. The graph is therefore replayed without it as well, timed by two
  events in it, and the row is refused if a call and a meeting then differ by more than
  2.5 us and more than 2% of the row. The KDA state exchange over 4 B200s takes 9-18 us
  longer under CUPTI.

Nothing else that spans several GPUs may run on the machine. With two groups of ranks side by
side on 8 B200s, 10 of the rows left the limits below that each group kept when alone, 9 were
refused, and some calls stood still for milliseconds. The cause is not known.

CUPTI gives the records of all GPUs on one clock, the host's. Its error between two GPUs was
not measured by itself, but it is in the row, and a time that needs one GPU's clock only
bounds it: (call, call, meeting) less (call, meeting), by events and without CUPTI, for
calls in which every rank holds the same amount. On 8 B200s 21 such calls of 4-970 us came
to the row within 1.0 us or 0.5%. ``all_reduce/nccl`` came out 4-6 us longer at two of three
sizes, on 4 B200s as well. Its second call follows a call instead of a meeting, which
lengthens the meeting, an NCCL all-reduce too, by as much.

A call that only moves data finds its buffers in L2, as in a step, where the exchange reads
what the kernel before it just wrote. One that also computes with a layer's weights
(``reads_weights``) finds nothing there, because a step uses each layer's weights once. L2 is
then cleared after the ranks have met, as the one-GPU timer clears it, and they meet again:
the clear is in no call's time and disturbs no rank that is still at work. With its weights
in L2, a mega MoE over 8 B200s read 52.3 us at 4 tokens instead of 60.4.

Every rank must capture the same number of calls or the group deadlocks, so the count
is a constant. A captured call also fixes which buffer set it uses, and some collectives
rotate through two sets, others through three; ``GRAPH_CALLS`` is a multiple of six so
that every replay ends where the next one starts.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from statistics import median
from typing import Any

from profiling.profilers.board import wait_for_full_clock
from profiling.runners.metrics import RefusedTime

GRAPH_CALLS = 24
_EAGER_CALLS = 6  # JIT, connection setup and allocator warmup.
_REPLAYS = 5  # Without CUPTI, and as many with it.
_DROPPED_REPLAYS = 2  # The first ones under CUPTI.
# A call that also computes may run into the power limit, 40 to 210 ms after it starts
# (``profiling.profilers.timer``): replayed that long before it is timed.
_LEAD_US = 300_000
_MAX_LEAD = 500
# What CUPTI may add to a call: the larger of the two.
_SLOWED_US = 2.5
_SLOWED_SHARE = 0.02


def collective_time_ms(
    torch,
    run_once: Callable[[], None] | None,
    group=None,
    *,
    reads_weights: bool = False,
) -> float:
    """Milliseconds per call. A rank that takes no part passes ``run_once=None``; it still
    joins every barrier and every meeting. All ranks (``group``, by default the whole world)
    return the same time, or the same ``RefusedTime``. ``reads_weights``: the call also computes
    with a layer's weights, and finds none of its data in L2."""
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
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        between()
        for i in range(GRAPH_CALLS):
            if run_once is not None:
                run_once()
            between()
            # The first turn is untimed: it brings the ranks to where the others start.
            if i == 0:
                start.record()
        end.record()

    def replay(graph, count: int) -> None:
        for _ in range(count):
            # A sending root never waits for its receivers, so it could run replays ahead.
            # The hosts' own barrier: an NCCL one is a kernel among CUPTI's records.
            dist.barrier(group=hosts)
            graph.replay()
            torch.cuda.synchronize()

    def turns(count: int) -> list[float]:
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
    # Each rank waits for its own GPU; the first barrier then holds them all.
    wait_for_full_clock()
    turn_us = max(gather(turns(2)[-1]))
    replay(graph, min(_MAX_LEAD, math.ceil(_LEAD_US / (turn_us * GRAPH_CALLS))))
    without = turns(_REPLAYS)
    # One window for all replays: closing one takes long enough for the clock to recover.
    profiler.start()
    slowed = turns(_DROPPED_REPLAYS + _REPLAYS)
    records = sorted(profiler.stop(), key=lambda item: item["start_ns"])
    each = len(records) // len(slowed)
    spans = [
        _spans(records[i * each : (i + 1) * each], *sizes)
        for i in range(_DROPPED_REPLAYS, len(slowed))
    ]
    return _row_ms(gather((without, slowed[_DROPPED_REPLAYS:], spans)))


#: One turn on one rank: the first start and the last end of the meeting before the call, and
#: the last end of the call's own kernels, None on a rank without any.
_Span = tuple[int, int, int | None]


def _spans(records: list[dict], between: int, meeting: int) -> list[_Span] | str:
    """The turns of one replay on this rank, or what is wrong with its records. ``between``
    records lie between two calls, the last ``meeting`` of them the meeting."""
    turn, rest = divmod(len(records) - between, GRAPH_CALLS)
    if rest or not 0 < meeting <= between <= turn:
        return f"{len(records)} records in {GRAPH_CALLS} turns, {between} between two calls"
    names = [item["name"] for item in records]
    spans = []
    for at in range(0, len(records) - between, turn):
        met = records[at + between - meeting : at + between]
        call = records[at + between : at + turn]
        if names[at : at + between] != names[-between:]:
            return f"{names[at]} where a meeting should be"
        spans.append(
            (
                met[0]["start_ns"],
                max(item["end_ns"] for item in met),
                max((item["end_ns"] for item in call), default=None),
            )
        )
    return spans


def _row_ms(ranks: list[tuple[list[float], list[float], list[list[_Span] | str]]]) -> float:
    """The row from every rank's turns without and with CUPTI, and its spans, or why there
    is none."""
    times = []
    for replayed in zip(*(spans for _, _, spans in ranks), strict=True):
        wrong = [spans for spans in replayed if isinstance(spans, str)]
        if wrong:
            return RefusedTime(f"CUPTI's records do not fit the graph: {wrong[0]}")
        # The first turn starts as the ranks arrive from the host.
        for turn in list(zip(*replayed, strict=True))[1:]:
            arrived, met, done = zip(*turn, strict=True)
            if min(met) < max(arrived):
                return RefusedTime(
                    "a GPU left a meeting before the last one came: the GPUs' clocks disagree"
                )
            times.append((max(end for end in done if end is not None) - max(met)) / 1e3)
    row = median(times)
    without, slowed = (
        median(max(turns) for turns in zip(*(rank[i] for rank in ranks), strict=True))
        for i in (0, 1)
    )
    if abs(slowed - without) > max(_SLOWED_US, _SLOWED_SHARE * row):
        return RefusedTime(
            f"a call and a meeting take {slowed:.1f} us under CUPTI and {without:.1f} us"
            f" without, so its {row:.1f} us are not the call's time"
        )
    if row <= 0:
        return RefusedTime(f"invalid collective time {row} us")
    return row / 1e3


@lru_cache(maxsize=8)
def _group(group, backend: str):
    """The ranks of ``group`` as a group of ``backend``; the launchers set up one or the other."""
    import torch.distributed as dist

    ranks = (
        list(range(dist.get_world_size())) if group is None else dist.get_process_group_ranks(group)
    )
    return dist.new_group(ranks, backend=backend, use_local_synchronization=True)
