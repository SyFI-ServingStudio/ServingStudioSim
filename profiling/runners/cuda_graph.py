"""Capture one call into a CUDA graph, so that its launches wait for no host code.

A runner whose call spends host time between kernels leaves the GPU idle there. The clock
then recovers, and a kernel at the power limit reads faster than under a full queue
(``Timer.cupti`` refuses such a window). vLLM's decode replays a captured graph as well.
"""

from __future__ import annotations

from typing import Any


def capture_graph(torch: Any, launch: Any) -> tuple[Any, Any]:
    """Warm ``launch`` on a side stream, then capture one call into a CUDA graph."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            launch()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = launch()
    torch.cuda.synchronize()
    return graph, outputs
