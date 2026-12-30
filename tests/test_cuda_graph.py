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


def test_unwritten_rows_need_partial_output():
    out = torch.zeros(4, 8)

    def launch():
        out[:3] = 1.0
        return [out, None]

    with pytest.raises(KernelLaunchFailed, match="wrote 24 of 32"):
        capture_graph(_torch(launch), launch)
    capture_graph(_torch(launch), launch, partial_output=True)


def test_a_call_without_output_fails():
    with pytest.raises(KernelLaunchFailed, match="no output"):
        capture_graph(_torch(lambda: None), lambda: None)
