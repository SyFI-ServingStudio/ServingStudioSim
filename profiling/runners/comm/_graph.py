"""The one timer of the multi-GPU runners.

A row is the time of the call inside a CUDA graph: the slowest rank, the median over
replays. A gap a step may show before the call starts is not in it.

A serving step replays its collectives inside a CUDA graph. The timer captures one
graph holding an untimed call, a start event, ``CALLS`` back-to-back calls and an end
event, replays it, and keeps the median over the replays of the slowest rank's time
per call.

* The untimed call is where the ranks meet. Their hosts launch a graph up to
  milliseconds apart, and a barrier outside the graph leaves that inside the first
  timed call.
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

GRAPH_CALLS = 24
CALLS = GRAPH_CALLS - 1
_EAGER_CALLS = 6  # JIT, connection setup and allocator warmup.
_REPLAYS = 13
_DROPPED_REPLAYS = 2


def collective_time_ms(torch, run_once: Callable[[], None] | None, group=None) -> float:
    """Milliseconds per call. A rank that takes no part passes ``run_once=None``; it still
    joins every barrier and the reduction over the ranks (``group``, by default the whole
    world)."""
    import torch.distributed as dist

    graph = start = end = None
    if run_once is not None:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(_EAGER_CALLS):
                run_once()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True, external=True)
        end = torch.cuda.Event(enable_timing=True, external=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_once()
            start.record()
            for _ in range(CALLS):
                run_once()
            end.record()
    samples = [0.0] * _REPLAYS
    for replay in range(_REPLAYS):
        # A sending root never waits for its receivers, so it could run replays ahead.
        dist.barrier(group=group)
        if graph is not None:
            graph.replay()
            torch.cuda.synchronize()
            samples[replay] = start.elapsed_time(end) / CALLS
    del graph
    slowest = torch.tensor(samples[_DROPPED_REPLAYS:], dtype=torch.float64, device="cuda")
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX, group=group)
    time_ms = float(slowest.median())
    if not (math.isfinite(time_ms) and time_ms > 0):
        raise RuntimeError(f"invalid collective time {time_ms} ms")
    return time_ms
