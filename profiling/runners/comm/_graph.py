"""CUDA-graph replay timing shared by the list-native comm runners.

One call is captured ``iters`` times into one CUDA graph after ``_WARMUP_CALLS``
eager calls on a side stream; the graph is replayed ``_REPLAYS`` times back to
back and the CUDA-event time per call is kept from the slowest rank. Replay
keeps host launch cost out of the measurement, so a small transfer reads its
GPU time rather than how fast Python can issue it.

``bytes_per_call`` sets ``iters`` (fewer captured calls for big transfers). It
must be derived from the spec, identical on every rank: ranks that capture
different counts deadlock. A rank with nothing to do passes ``run_once=None``;
it still joins every barrier and the final max so the group stays in lockstep.
"""

from __future__ import annotations

from collections.abc import Callable

_GRAPH_BYTE_BUDGET = 8.0 * 1024**3
_MIN_ITERS_PER_GRAPH = 4
_MAX_ITERS_PER_GRAPH = 100
_REPLAYS = 20
_WARMUP_CALLS = 20


def iters_per_graph(bytes_per_call: int) -> int:
    affordable = int(_GRAPH_BYTE_BUDGET // max(1, bytes_per_call))
    return max(_MIN_ITERS_PER_GRAPH, min(_MAX_ITERS_PER_GRAPH, affordable))


def graph_time_ms(torch, run_once: Callable[[], None] | None, bytes_per_call: int) -> float:
    """Mean per-call time under CUDA-graph replay, slowest rank."""
    import torch.distributed as dist

    elapsed = 0.0
    graph = None
    iters = iters_per_graph(bytes_per_call)
    if run_once is not None:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(_WARMUP_CALLS):
                run_once()
        torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    dist.barrier()
    if run_once is not None:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(iters):
                run_once()
        for _ in range(2):
            graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    if graph is not None:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(_REPLAYS):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        elapsed = start.elapsed_time(end) / (_REPLAYS * iters)
        del graph
    slowest = torch.tensor([elapsed], dtype=torch.float64, device="cuda")
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    return float(slowest.item())
