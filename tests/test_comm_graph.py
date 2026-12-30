"""CPU checks for the one timer of the multi-GPU runners, against a stand-in for torch.cuda."""

from __future__ import annotations

import contextlib
import inspect
import sys
import types

import pytest

from profiling.profilers import cupti_kernel_profiler
from profiling.runners.comm import _graph

_LATE_US, _MEETING_US = 40.0, 17.0


class _Cuda:
    """Runs a captured graph as a list of nodes; every kernel advances this rank's clock."""

    def __init__(self, call_us):
        self.clock_us, self.capture, self.call_us = 0.0, None, call_us
        self.replays, self.records, self.met = 0, None, False
        cuda = self

        class Event:
            def __init__(self, enable_timing, external):
                assert enable_timing and external

            def record(self):
                cuda.capture.append(self.stamp)

            def stamp(self):
                self.at_us = cuda.clock_us

            def elapsed_time(self, end):
                return (end.at_us - self.at_us) / 1e3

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

    def launch(self, name, us):
        start = self.clock_us
        self.clock_us += us
        if self.records is not None:
            self.records.append(
                {"name": name, "start_ns": start * 1e3, "end_ns": self.clock_us * 1e3}
            )

    def meet(self):
        """The first time the other rank arrives late."""
        self.launch("meeting", _MEETING_US if self.met else _LATE_US)
        self.met = True

    def call(self):
        def node():
            self.launch("call", self.call_us(self.replays, self.records is not None))

        node() if self.capture is None else self.capture.append(node)

    def start(self):
        assert self.records is None
        self.records = []

    def stop(self):
        records, self.records = self.records, None
        return records


def _time(monkeypatch, call_us, joins=True, other_rank=lambda mine: mine):
    cuda, barriers, meetings = _Cuda(call_us), [], []
    _graph._nccl_group.cache_clear()

    def all_reduce(values, op=None, group=None):
        assert values == [1.0] and group == "nccl g"
        meetings.append(cuda.capture is not None)
        if cuda.capture is not None:
            cuda.capture.append(cuda.meet)

    def all_gather_object(ranks, mine, group):
        ranks[:] = [mine, other_rank(mine)]

    dist = types.SimpleNamespace(
        barrier=lambda group: barriers.append(group),
        all_reduce=all_reduce,
        all_gather_object=all_gather_object,
        get_world_size=lambda group: 2,
        get_process_group_ranks=lambda group: [0, 1],
        new_group=lambda ranks, backend, **_: f"{backend} g",
    )
    torch = types.ModuleType("torch")
    torch.cuda, torch.distributed = cuda, dist
    torch.ones = lambda count, device: [1.0] * count
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setattr(cupti_kernel_profiler, "kernel_activity_profiler", lambda: cuda)
    rests = []
    monkeypatch.setattr(_graph, "wait_for_full_clock", lambda: rests.append(len(barriers)))
    time_ms = _graph.collective_time_ms(torch, cuda.call if joins else None, group="g")
    # Every rank takes part in the same barriers and meetings, whether it has a call or not.
    assert barriers == ["g"] * (2 * _graph._REPLAYS + _graph._DROPPED_REPLAYS + 1)
    assert meetings == [False] + [True] * (_graph.GRAPH_CALLS + 1) + [True]
    assert rests == [0]
    return 1e3 * time_ms


def _slower_by(us):
    """The other rank ends each call later, and so both start the next meeting later."""

    def other_rank(mine):
        without, slowed, replays = mine
        return without, slowed, [[(a, m, (e or m) + 1e3 * us) for a, m, e in r] for r in replays]

    return other_rank


def test_time_is_the_median_call(monkeypatch):
    # The first replays under CUPTI and one late one do not move the median.
    slow = {_graph._REPLAYS + 1: 90.0, _graph._REPLAYS + 2: 90.0, _graph._REPLAYS + 4: 50.0}
    assert _time(monkeypatch, lambda replay, cupti: slow.get(replay, 25.0)) == pytest.approx(25.0)


def test_the_slowest_rank_sets_the_time(monkeypatch):
    time_us = _time(monkeypatch, lambda replay, cupti: 25.0, other_rank=_slower_by(9.0))
    assert time_us == pytest.approx(34.0)


def test_a_rank_without_work_takes_part(monkeypatch):
    time_us = _time(monkeypatch, None, joins=False, other_rank=_slower_by(9.0))
    assert time_us == pytest.approx(9.0)


@pytest.mark.parametrize(
    ("call_us", "added_us", "kept"), [(25.0, 2.4, True), (25.0, 2.6, False), (500.0, 9.0, True)]
)
def test_a_call_cupti_slows_has_no_row(monkeypatch, call_us, added_us, kept):
    refused = contextlib.nullcontext() if kept else pytest.raises(RuntimeError, match="under CUPTI")
    with refused:
        _time(monkeypatch, lambda replay, cupti: call_us + added_us * cupti)


def test_clocks_that_disagree_are_an_error(monkeypatch):
    def other_rank(mine):
        without, slowed, replays = mine
        early = 1e3 * (_MEETING_US + 1)
        return (
            without,
            slowed,
            [[(a - early, m - early, e - early) for a, m, e in r] for r in replays],
        )

    with pytest.raises(RuntimeError, match="clocks disagree"):
        _time(monkeypatch, lambda replay, cupti: 25.0, other_rank=other_rank)


def test_records_that_do_not_fit_the_graph_are_an_error():
    turn = [{"name": name, "start_ns": 0, "end_ns": 1} for name in ("meeting", "call")]
    fit = turn * _graph.GRAPH_CALLS + turn[:1]
    assert _graph._spans(fit, 1) == [(0, 1, 1)] * _graph.GRAPH_CALLS
    assert "records in" in _graph._spans(fit[1:], 1)
    assert "should be" in _graph._spans([turn[1], turn[0]] * _graph.GRAPH_CALLS + turn[:1], 1)


def test_every_replay_ends_where_the_next_starts():
    """Collectives rotate through two or three buffer sets chosen at capture."""
    assert _graph.GRAPH_CALLS % 6 == 0 and _graph._EAGER_CALLS % 6 == 0


def test_the_call_count_is_no_argument():
    """Ranks that capture different counts deadlock."""
    parameters = inspect.signature(_graph.collective_time_ms).parameters
    assert list(parameters) == ["torch", "run_once", "group"]
