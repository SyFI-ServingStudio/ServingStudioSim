"""capture_graph accepts a graph only after one replay wrote the output the host's call wrote."""

import contextlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from profiling.runners.cuda_graph import capture_graph  # noqa: E402
from profiling.runners.exceptions import KernelLaunchFailed  # noqa: E402


def _torch(replay):
    """Torch with a CUDA whose graph runs ``replay``, whatever was captured."""
    stream = SimpleNamespace(wait_stream=lambda other: None)
    cuda = SimpleNamespace(
        Stream=lambda: stream,
        current_stream=lambda: stream,
        stream=lambda stream: contextlib.nullcontext(),
        graph=lambda graph: contextlib.nullcontext(),
        synchronize=lambda: None,
        empty_cache=lambda: None,
        CUDAGraph=lambda: SimpleNamespace(replay=replay),
    )
    return SimpleNamespace(cuda=cuda, Tensor=torch.Tensor)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int32])
def test_a_replay_that_writes_the_output_passes(dtype):
    out = torch.empty(4, 8, dtype=dtype)

    def launch():
        out.copy_(torch.arange(32).view(4, 8))
        return out

    graph, outputs = capture_graph(_torch(launch), launch)
    assert outputs is out
    assert graph.replay is launch


def test_a_replay_that_writes_nothing_fails():
    out = torch.empty(4, 8)
    with pytest.raises(KernelLaunchFailed, match="wrote 0 of 32"):
        capture_graph(_torch(lambda: None), lambda: out.fill_(1.0))


def test_a_replay_that_writes_other_values_fails():
    out = torch.empty(4, 8)
    with pytest.raises(KernelLaunchFailed, match="differs"):
        capture_graph(_torch(lambda: out.fill_(2.0)), lambda: out.fill_(1.0))


def _rows_launch(calls):
    """Each call writes the values of one of ``calls`` to the rows its order names (-1: none)."""
    rows, index = torch.zeros(6, 8), torch.empty(5, dtype=torch.int32)
    calls = iter(calls)

    def launch():
        order, values = map(torch.tensor, next(calls))
        kept = order >= 0
        rows[order[kept]] = values[kept].float().unsqueeze(1).expand(-1, 8)
        index.copy_(order)
        return [rows, index]

    return launch


_CALL = [0, 1, -1, 2, 3], [1, 2, 0, 3, 4]


def test_rows_in_another_order_pass_only_by_their_index():
    calls = [_CALL, _CALL, _CALL, ([5, 1, -1, 0, 2], _CALL[1])]
    launch = _rows_launch(calls)
    capture_graph(_torch(launch), launch, rows_from=1)
    launch = _rows_launch(calls)
    with pytest.raises(KernelLaunchFailed, match="wrote 32 of 48"):
        capture_graph(_torch(launch), launch)


def test_a_row_in_the_wrong_place_fails():
    launch = _rows_launch([_CALL, _CALL, _CALL, (_CALL[0], [2, 1, 0, 3, 4])])
    with pytest.raises(KernelLaunchFailed, match="differs"):
        capture_graph(_torch(launch), launch, rows_from=1)


def test_a_call_without_output_fails():
    with pytest.raises(KernelLaunchFailed, match="no output"):
        capture_graph(_torch(lambda: None), lambda: None)
