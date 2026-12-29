"""CPU checks for the one timer of the multi-GPU runners, against a stand-in for torch.cuda."""

from __future__ import annotations

import contextlib
import inspect
import sys
import types

import pytest

from profiling.runners.comm import _graph


class _Cuda:
    """Runs a captured graph as a list of nodes; every node advances the device clock."""

    def __init__(self, replay_ms):
        self.clock, self.capture, self.replay_ms, self.replays = 0.0, None, replay_ms, 0
        self.met = False
        cuda = self

        class Event:
            def __init__(self, enable_timing, external):
                assert enable_timing and external

            def record(self):
                cuda.capture.append(self.stamp)

            def stamp(self):
                self.at = cuda.clock

            def elapsed_time(self, end):
                return end.at - self.at

        class CUDAGraph:
            def replay(self):
                cuda.replays += 1
                cuda.met = False
                for node in self.nodes:
                    node()

        self.Event, self.CUDAGraph = Event, CUDAGraph
        self.Stream = lambda: types.SimpleNamespace(wait_stream=lambda other: None)
        self.current_stream = lambda: None
        self.synchronize = lambda: None
        self.stream = lambda stream: contextlib.nullcontext()

    @contextlib.contextmanager
    def graph(self, graph):
        self.capture = graph.nodes = []
        yield
        self.capture = None

    def meet(self):
        """The first time the other rank arrives late; a meeting takes a while itself."""
        self.clock += 0.125 if self.met else 40.0
        self.met = True

    def call(self):
        def node():
            self.clock += self.replay_ms(self.replays)

        node() if self.capture is None else self.capture.append(node)


class _Tensor(list):
    def median(self):
        return sorted(self)[(len(self) - 1) // 2]


def _time(monkeypatch, replay_ms, other_rank=None, joins=True):
    cuda, barriers, meetings = _Cuda(replay_ms), [], []
    _graph._nccl_group.cache_clear()

    def all_reduce(values, op=None, group=None):
        if group == "nccl g":  # the meeting: the ranks leave it together, after the last one
            assert values == [1.0]
            meetings.append(cuda.capture is not None)
            if cuda.capture is not None:
                cuda.capture.append(cuda.meet)
        elif other_rank is not None:
            values[:] = [max(value, other_rank) for value in values]

    dist = types.SimpleNamespace(
        barrier=lambda group: barriers.append(group),
        all_reduce=all_reduce,
        get_process_group_ranks=lambda group: [0, 1],
        new_group=lambda ranks, backend, **_: f"{backend} g",
        ReduceOp=types.SimpleNamespace(MAX="max"),
    )
    torch = types.ModuleType("torch")
    torch.cuda, torch.float64, torch.distributed = cuda, None, dist
    torch.ones = lambda count, device: _Tensor([1.0] * count)
    torch.tensor = lambda values, dtype, device: _Tensor(values)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    rests = []
    monkeypatch.setattr(_graph, "wait_for_full_clock", lambda: rests.append(len(barriers)))
    time_ms = _graph.collective_time_ms(torch, cuda.call if joins else None, group="g")
    assert barriers == ["g"] * 2 * _graph._REPLAYS
    # Once to connect, then after every call and as often alone, on every rank.
    assert meetings == [False] + [True] * 2 * _graph.GRAPH_CALLS
    # Every rank waits for its own GPU before the ranks meet for each of the two graphs.
    assert rests == [0, _graph._REPLAYS]
    return time_ms


def test_time_is_the_median_replay_per_call(monkeypatch):
    # The first two replays and one late one do not move the median.
    slow = {1: 9.0, 2: 9.0, 7: 5.0}
    assert _time(monkeypatch, lambda replay: slow.get(replay, 0.25)) == pytest.approx(0.25)


def test_the_slowest_rank_sets_the_time(monkeypatch):
    assert _time(monkeypatch, lambda replay: 0.25, other_rank=0.75) == pytest.approx(0.75)


def test_a_rank_without_work_joins_every_barrier(monkeypatch):
    assert _time(monkeypatch, None, other_rank=0.5, joins=False) == pytest.approx(0.5)


def test_every_replay_ends_where_the_next_starts():
    """Collectives rotate through two or three buffer sets chosen at capture."""
    assert _graph.GRAPH_CALLS % 6 == 0 and _graph._EAGER_CALLS % 6 == 0
    assert _graph.CALLS == _graph.GRAPH_CALLS - 1


def test_the_call_count_is_no_argument():
    """Ranks that capture different counts deadlock."""
    parameters = inspect.signature(_graph.collective_time_ms).parameters
    assert list(parameters) == ["torch", "run_once", "group"]
