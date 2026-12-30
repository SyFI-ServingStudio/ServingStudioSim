"""Capture one call into a CUDA graph, so that its launches wait for no host code.

A runner whose call spends host time between kernels leaves the GPU idle there. The clock
then recovers, and a kernel at the power limit reads faster than under a full queue
(``Timer.cupti`` refuses such a window). vLLM's decode replays a captured graph as well.
"""

from __future__ import annotations

from typing import Any

from profiling.runners.exceptions import KernelLaunchFailed

# Relative L2 error a replay may have against the host's own launch: kernels that add the
# experts' rows in the order they finish round differently from call to call.
_MAX_ERROR = 1e-2
_CHECK_ELEMENTS = 1 << 28


def capture_graph(torch: Any, launch: Any, *, rows_from: int | None = None) -> tuple[Any, Any]:
    """Warm ``launch`` on a side stream, capture one call, and check one replay's output.

    ``launch`` returns the tensors it writes. They are overwritten before the replay, which
    must write them all again, as the call from the host did. ``rows_from``: the position
    among them of the index that names, for each logical row, the row of the first output
    holding it (negative: none). The kernel may then place the rows in another order on every
    call and leave others unwritten, so the logical rows are compared.
    """
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    # Every stream and every graph caches its own memory: free what the last one no longer
    # uses, or the largest shapes, which fit once, run out of memory here.
    torch.cuda.empty_cache()
    with torch.cuda.stream(side):
        # The first output is dropped before the second call: two of the largest do not fit.
        launch()
        expected = launch()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    # In host memory: the next call may write to the same memory, and needs the room.
    expected = [tensor.to("cpu", copy=True) for tensor in _tensors(torch, expected)]
    torch.cuda.empty_cache()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = launch()
    torch.cuda.synchronize()

    written = _tensors(torch, outputs)
    if not written or len(written) != len(expected):
        raise KernelLaunchFailed("the captured call returned no output to check")
    for tensor in written:
        tensor.fill_(_unwritten(tensor))
    graph.replay()
    torch.cuda.synchronize()
    for index, (got, want) in enumerate(zip(written, expected, strict=True)):
        if index == rows_from:
            continue  # the order itself; a wrong one pairs the wrong rows below
        order = None
        if index == 0 and rows_from is not None:
            order = written[rows_from], expected[rows_from]
        _check_replay(got, want, f"output {index}", order)
    return graph, outputs


def _tensors(torch: Any, outputs: Any) -> list[Any]:
    items = outputs if isinstance(outputs, (list, tuple)) else [outputs]
    return [item for item in items if isinstance(item, torch.Tensor)]


def _unwritten(tensor: Any) -> float | int:
    """The value that marks an element no kernel wrote."""
    return float("nan") if tensor.is_floating_point() else -7


def _pieces(got: Any, want: Any, order: tuple[Any, Any] | None) -> Any:
    """Both outputs in pieces: they are compared in fp32, and the largest are gigabytes of bf16."""
    if order is None:
        yield from zip(
            got.flatten().split(_CHECK_ELEMENTS), want.flatten().split(_CHECK_ELEMENTS), strict=True
        )
        return
    rows = max(1, _CHECK_ELEMENTS // got[0].numel())
    for a, b in zip(order[0].flatten().split(rows), order[1].flatten().split(rows), strict=True):
        yield got[a[a >= 0].long()], want[b[b >= 0].long()]


def _check_replay(got: Any, want: Any, name: str, order: tuple[Any, Any] | None = None) -> None:
    if got.shape != want.shape:
        raise KernelLaunchFailed(f"{name}: replay {got.shape}, host {want.shape}")
    error = norm = 0.0
    count = missing = 0
    for a, b in _pieces(got, want, order):
        if a.shape != b.shape:
            raise KernelLaunchFailed(f"{name}: replay {a.shape[0]} rows, host {b.shape[0]}")
        written = ~a.isnan() if a.is_floating_point() else a != _unwritten(a)
        count += int(written.sum())
        missing += int((~written).sum())
        a, b = a.float(), b.to(a.device).float()
        error += float((a - b)[written].norm()) ** 2
        norm += float(b.norm()) ** 2
    if count == 0 or missing:
        raise KernelLaunchFailed(f"{name}: the replay wrote {count} of {count + missing} elements")
    if not error <= _MAX_ERROR**2 * norm:
        raise KernelLaunchFailed(
            f"{name}: the replay differs from the call from the host, "
            f"L2 {error**0.5:.3g} of {norm**0.5:.3g}"
        )
