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


def capture_graph(torch: Any, launch: Any, *, partial_output: bool = False) -> tuple[Any, Any]:
    """Warm ``launch`` on a side stream, capture one call, and check one replay's output.

    ``launch`` returns the tensors it writes. They are overwritten before the replay, which
    must write them all again, as the call from the host did. ``partial_output``: the kernel
    leaves unused rows of its output unwritten, so only what the replay wrote is compared.
    """
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            expected = launch()
        # The next call may write to the same memory.
        expected = [tensor.clone() for tensor in _tensors(torch, expected)]
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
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
        _check_replay(got, want, f"output {index}", partial_output)
    return graph, outputs


def _tensors(torch: Any, outputs: Any) -> list[Any]:
    items = outputs if isinstance(outputs, (list, tuple)) else [outputs]
    return [item for item in items if isinstance(item, torch.Tensor)]


def _unwritten(tensor: Any) -> float | int:
    """The value that marks an element no kernel wrote."""
    return float("nan") if tensor.is_floating_point() else -7


def _check_replay(got: Any, want: Any, name: str, partial: bool) -> None:
    if got.shape != want.shape:
        raise KernelLaunchFailed(f"{name}: replay {got.shape}, host {want.shape}")
    error = norm = count = 0.0
    # In pieces: the comparison is in fp32, and the largest outputs are gigabytes of bf16.
    for a, b in zip(
        got.flatten().split(_CHECK_ELEMENTS), want.flatten().split(_CHECK_ELEMENTS), strict=True
    ):
        written = ~a.isnan() if a.is_floating_point() else a != _unwritten(a)
        count += int(written.sum())
        a, b = a[written].float(), b[written].float()
        error += float((a - b).norm()) ** 2
        norm += float(b.norm()) ** 2
    if count == 0 or (count < got.numel() and not partial):
        raise KernelLaunchFailed(f"{name}: the replay wrote {count:.0f} of {got.numel()} elements")
    if not error <= _MAX_ERROR**2 * norm:
        raise KernelLaunchFailed(
            f"{name}: the replay differs from the call from the host, "
            f"L2 {error**0.5:.3g} of {norm**0.5:.3g}"
        )
