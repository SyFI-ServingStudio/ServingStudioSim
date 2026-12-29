"""The one timer of the multi-GPU runners.

A row is the time of one call that all ranks start together: from the moment every rank
has arrived until the slowest one is done. A gap a step may show before the call starts is
not in it.

A serving step replays its collectives inside a CUDA graph. The timer captures one graph
holding ``CALLS`` times a call and a meeting, then ``CALLS`` meetings alone, with an event
before, between and after the two loops. A replay gives the difference of the two per call;
the row is the median over the replays of the slowest rank's.

* The meeting is a one-element all-reduce, in which every rank waits for the last. After
  it the first kernels of 8 B200s start within 6-7 us, also when the hosts launch the
  graph 3.5 ms apart; without it, 100-140 us and 3.5 ms.
* Every call needs its own. Back to back, a rank that is done, or a root that only sends,
  starts the next call while the others still work on this one, and the calls overlap: a
  33.5 MB broadcast over 4 B200s read 78 us instead of 154, a reduce-scatter of 32,768
  rows from one of 4 GPUs 534 instead of 629.
* Against CUPTI's times of the kernels, from the last rank out of the meeting to the last
  kernel's end, over 63 calls on 2 and 4 B200s: within 2% from 60 us, a median 0.2 us
  lower at 12-60 us, and 0.5 us lower below 12 us (2.5 us at most), where the meeting
  hides a part of the call's end. An event pair around each call reads 4-5 us higher.
* The events sit in the graph, so neither the launch nor the replay is timed. They tick
  in about 2 us, hence ``CALLS`` calls between them.

The buffers are warm in L2, as in a step, where the exchange reads what the call before
it just wrote.

Every rank must capture the same number of calls or the group deadlocks, so the count
is a constant. A captured call also fixes which buffer set it uses, and some collectives
rotate through two sets, others through three; ``GRAPH_CALLS`` is a multiple of six so
that every replay ends where the next one starts.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache

from profiling.profilers.board import wait_for_full_clock

GRAPH_CALLS = 24
CALLS = GRAPH_CALLS - 1
_EAGER_CALLS = 6  # JIT, connection setup and allocator warmup.
_REPLAYS = 13
_DROPPED_REPLAYS = 2


def collective_time_ms(torch, run_once: Callable[[], None] | None, group=None) -> float:
    """Milliseconds per call. A rank that takes no part passes ``run_once=None``; it still
    joins every barrier, every meeting and the reduction over the ranks (``group``, by
    default the whole world)."""
    import torch.distributed as dist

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
    start, called, end = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(3))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # The first call is untimed: it brings the ranks to where the others start.
        for i in range(GRAPH_CALLS):
            if run_once is not None:
                run_once()
            dist.all_reduce(token, group=meeting)
            if i == 0:
                start.record()
        called.record()
        for _ in range(CALLS):
            dist.all_reduce(token, group=meeting)
        end.record()
    # Each rank waits for its own GPU; the first barrier then holds them all.
    wait_for_full_clock()
    samples = [0.0] * _REPLAYS
    for replay in range(_REPLAYS):
        # A sending root never waits for its receivers, so it could run replays ahead.
        dist.barrier(group=group)
        graph.replay()
        torch.cuda.synchronize()
        samples[replay] = (start.elapsed_time(called) - called.elapsed_time(end)) / CALLS
    del graph
    slowest = torch.tensor(samples[_DROPPED_REPLAYS:], dtype=torch.float64, device="cuda")
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX, group=group)
    time_ms = float(slowest.median())
    if not (math.isfinite(time_ms) and time_ms > 0):
        raise RuntimeError(f"invalid collective time {time_ms} ms")
    return time_ms


@lru_cache(maxsize=8)
def _nccl_group(group):
    """The ranks of ``group`` as an NCCL group: some launchers set up gloo only."""
    import torch.distributed as dist

    ranks = (
        list(range(dist.get_world_size())) if group is None else dist.get_process_group_ranks(group)
    )
    return dist.new_group(ranks, backend="nccl", use_local_synchronization=True)
