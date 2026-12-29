"""The one timer of the multi-GPU runners.

A row is the time of the call inside a CUDA graph: the slowest rank, the median over
replays. A gap a step may show before the call starts is not in it.

A serving step replays its collectives inside a CUDA graph. The timer captures one
graph holding an untimed call, a one-element all-reduce, a start event, ``CALLS``
back-to-back calls and an end event, replays it, and keeps the median over the replays
of the slowest rank's time per call.

* The all-reduce is where the ranks meet. Their hosts launch a graph up to milliseconds
  apart, and a barrier outside the graph leaves that inside the timed calls. The untimed
  call cannot stand in for it: a root that only sends does not wait for the others, starts
  its clock early and then stalls on them (one row gathered from one of 8 GPUs read
  10-129 us over four runs; 10 us both times with the all-reduce). After the all-reduce
  the first kernels of 8 B200s start within 6-7 us, also when the hosts launch 3.5 ms
  apart; without it, 100-140 us and 3.5 ms.
* The events sit in the graph, so neither the launch nor the replay is timed. One
  event pair costs a few microseconds and ticks in about 2 us, hence ``CALLS`` calls
  between them.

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
    joins every barrier, the meeting and the reduction over the ranks (``group``, by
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
    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        if run_once is not None:
            run_once()
        dist.all_reduce(token, group=meeting)
        start.record()
        if run_once is not None:
            for _ in range(CALLS):
                run_once()
        end.record()
    # Each rank waits for its own GPU; the first barrier then holds them all.
    wait_for_full_clock()
    samples = [0.0] * _REPLAYS
    for replay in range(_REPLAYS):
        # A sending root never waits for its receivers, so it could run replays ahead.
        dist.barrier(group=group)
        graph.replay()
        torch.cuda.synchronize()
        if run_once is not None:
            samples[replay] = start.elapsed_time(end) / CALLS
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
