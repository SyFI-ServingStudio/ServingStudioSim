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
* CUPTI may slow a call. The graph is therefore replayed without it as well, timed by two
  events in it, and the row is refused if a call and a meeting then differ by more than
  2.5 us and more than 2% of the row. The KDA state exchange over 4 B200s takes 9-18 us
  longer under CUPTI.

CUPTI gives the records of all GPUs on one clock, the host's. Its error between two GPUs was
not measured by itself, but it is in the row, and a time that needs one GPU's clock only
bounds it: (call, call, meeting) less (call, meeting), by events and without CUPTI, for
calls in which every rank holds the same amount. On 8 B200s 21 such calls of 4-970 us came
to the row within 1.0 us or 0.5%. ``all_reduce/nccl`` came out 4-6 us longer at two of three
sizes, on 4 B200s as well. Its second call follows a call instead of a meeting, which
lengthens the meeting, an NCCL all-reduce too, by as much.

The buffers are warm in L2, as in a step, where the exchange reads what the call before
it just wrote.

Every rank must capture the same number of calls or the group deadlocks, so the count
is a constant. A captured call also fixes which buffer set it uses, and some collectives
rotate through two sets, others through three; ``GRAPH_CALLS`` is a multiple of six so
that every replay ends where the next one starts.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from statistics import median
from typing import Any

from profiling.profilers.board import wait_for_full_clock

GRAPH_CALLS = 24
_EAGER_CALLS = 6  # JIT, connection setup and allocator warmup.
_REPLAYS = 7  # Without CUPTI, and as many with it.
_DROPPED_REPLAYS = 2
# What CUPTI may add to a call: the larger of the two.
_SLOWED_US = 2.5
_SLOWED_SHARE = 0.02


def collective_time_ms(torch, run_once: Callable[[], None] | None, group=None) -> float:
    """Milliseconds per call. A rank that takes no part passes ``run_once=None``; it still
    joins every barrier and every meeting. All ranks (``group``, by default the whole world)
    return the same time or raise the same error."""
    import torch.distributed as dist

    from profiling.profilers.cupti_kernel_profiler import kernel_activity_profiler

    meeting = _nccl_group(group)
    token = torch.ones(1, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        dist.all_reduce(token, group=meeting)
        if run_once is not None:
            for _ in range(_EAGER_CALLS):
                run_once()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dist.all_reduce(token, group=meeting)
        for i in range(GRAPH_CALLS):
            if run_once is not None:
                run_once()
            dist.all_reduce(token, group=meeting)
            # The first turn is untimed: it brings the ranks to where the others start.
            if i == 0:
                start.record()
        end.record()
    alone = torch.cuda.CUDAGraph()
    with torch.cuda.graph(alone):
        dist.all_reduce(token, group=meeting)

    profiler = kernel_activity_profiler()

    def replay(graph, count: int, *, record: bool) -> tuple[list[float], list[list[dict]]]:
        """Microseconds a turn and, if asked for, CUPTI's records, of each replay."""
        turns, records = [], []
        for _ in range(count):
            # A sending root never waits for its receivers, so it could run replays ahead.
            dist.barrier(group=group)
            if record:
                profiler.start()
            graph.replay()
            torch.cuda.synchronize()
            if record:
                records.append(sorted(profiler.stop(), key=lambda item: item["start_ns"]))
            turns.append(1e3 * start.elapsed_time(end) / (GRAPH_CALLS - 1))
        return turns[_DROPPED_REPLAYS:], records[_DROPPED_REPLAYS:]

    # Each rank waits for its own GPU; the first barrier then holds them all.
    wait_for_full_clock()
    without, _ = replay(graph, _REPLAYS, record=False)
    slowed, records = replay(graph, _REPLAYS, record=True)
    _, meetings = replay(alone, _DROPPED_REPLAYS + 1, record=True)
    mine = without, slowed, [_spans(replayed, len(meetings[0])) for replayed in records]
    ranks: list[Any] = [None] * dist.get_world_size(group)
    dist.all_gather_object(ranks, mine, group=group)
    return _row_us(ranks) / 1e3


#: One turn on one rank: the first start and the last end of the meeting before the call, and
#: the last end of the call's own kernels, None on a rank without any.
_Span = tuple[int, int, int | None]


def _spans(records: list[dict], meeting: int) -> list[_Span] | str:
    """The turns of one replay on this rank, or what is wrong with its records. A meeting has
    ``meeting`` records."""
    turn, rest = divmod(len(records) - meeting, GRAPH_CALLS)
    if rest or not 0 < meeting <= turn:
        return f"{len(records)} records in {GRAPH_CALLS} turns, {meeting} in a meeting"
    names = [item["name"] for item in records]
    spans = []
    for at in range(0, len(records) - meeting, turn):
        met, call = records[at : at + meeting], records[at + meeting : at + turn]
        if names[at : at + meeting] != names[-meeting:]:
            return f"{names[at]} where a meeting should be"
        spans.append(
            (
                met[0]["start_ns"],
                max(item["end_ns"] for item in met),
                max((item["end_ns"] for item in call), default=None),
            )
        )
    return spans


def _row_us(ranks: list[tuple[list[float], list[float], list[list[_Span] | str]]]) -> float:
    """The row from every rank's turns without and with CUPTI, and its spans."""
    times = []
    for replayed in zip(*(spans for _, _, spans in ranks), strict=True):
        wrong = [spans for spans in replayed if isinstance(spans, str)]
        if wrong:
            raise RuntimeError(f"CUPTI's records do not fit the graph: {wrong[0]}")
        # The first turn starts as the ranks arrive from the host.
        for turn in list(zip(*replayed, strict=True))[1:]:
            arrived, met, done = zip(*turn, strict=True)
            if min(met) < max(arrived):
                raise RuntimeError(
                    "a GPU left a meeting before the last one came: the GPUs' clocks disagree"
                )
            times.append((max(end for end in done if end is not None) - max(met)) / 1e3)
    row = median(times)
    without, slowed = (
        median(max(turns) for turns in zip(*(rank[i] for rank in ranks), strict=True))
        for i in (0, 1)
    )
    if abs(slowed - without) > max(_SLOWED_US, _SLOWED_SHARE * row):
        raise RuntimeError(
            f"a call and a meeting take {slowed:.1f} us under CUPTI and {without:.1f} us"
            f" without, so its {row:.1f} us are not the call's time"
        )
    if row <= 0:
        raise RuntimeError(f"invalid collective time {row} us")
    return row


@lru_cache(maxsize=8)
def _nccl_group(group):
    """The ranks of ``group`` as an NCCL group: some launchers set up gloo only."""
    import torch.distributed as dist

    ranks = (
        list(range(dist.get_world_size())) if group is None else dist.get_process_group_ranks(group)
    )
    return dist.new_group(ranks, backend="nccl", use_local_synchronization=True)
