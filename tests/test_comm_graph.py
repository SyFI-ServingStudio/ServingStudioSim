"""CPU checks for the one timer of the multi-GPU runners, against a stand-in for torch.cuda."""

from __future__ import annotations

import contextlib
import inspect
import pickle
import sys
import types
import weakref

import pytest

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.db.table import ProfileRow, Table
from profiling.exec import local_worker
from profiling.kernels.all_reduce import AllReduceArgs
from profiling.profilers import cupti_kernel_profiler
from profiling.runners.comm import _graph, _launcher
from profiling.runners.comm._batch import run_comm_batch
from profiling.runners.metrics import CommMetrics, RefusedTime, RunnerResult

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

    def sum(self):
        """The L2 clear."""
        clear = lambda: self.launch("clear", 80.0)  # noqa: E731
        clear() if self.capture is None else self.capture.append(clear)

    def start(self):
        assert self.records is None
        self.records = []

    def stop(self):
        records, self.records = self.records, None
        return records


def _time(monkeypatch, call_us, joins=True, other_rank=lambda mine: mine, reads_weights=False):
    cuda, barriers, meetings = _Cuda(call_us), [], []
    _graph._group.cache_clear()

    def all_reduce(values, op=None, group=None):
        assert values == [1.0] and group == "nccl g"
        meetings.append(cuda.capture is not None)
        if cuda.capture is not None:
            cuda.capture.append(cuda.meet)

    def barrier(group):
        assert group == "gloo g"  # An NCCL barrier is a kernel among CUPTI's records.
        barriers.append(group)

    def all_gather_object(ranks, mine, group):
        ranks[:] = [mine, other_rank(mine) if isinstance(mine, tuple) else mine]

    dist = types.SimpleNamespace(
        barrier=barrier,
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
    monkeypatch.setattr(cupti_kernel_profiler, "l2_clear_buffer", lambda device: cuda)
    rests = []
    monkeypatch.setattr(_graph, "wait_for_full_clock", lambda: rests.append(len(barriers)))
    time_ms = _graph.collective_time_ms(
        torch, cuda.call if joins else None, group="g", reads_weights=reads_weights
    )
    # Every rank takes part in the same meetings, whether it has a call or not: once from the
    # host, around every call, and in the two graphs that show how many kernels that is.
    each = 2 if reads_weights else 1
    assert meetings == [False] * each + [True] * (each * (_graph.GRAPH_CALLS + 2) + 1)
    assert rests == [2]
    return time_ms if isinstance(time_ms, RefusedTime) else 1e3 * time_ms


def _slower_by(us):
    """The other rank ends each call later, and so both start the next meeting later."""

    def other_rank(mine):
        without, slowed, replays = mine
        return without, slowed, [[(a, m, (e or m) + 1e3 * us) for a, m, e in r] for r in replays]

    return other_rank


def test_time_is_the_median_call(monkeypatch):
    # The first replays under CUPTI and one late one do not move the median.
    seen = []

    def call_us(replay, cupti):
        if cupti and replay not in seen:
            seen.append(replay)
        return {1: 90.0, 2: 90.0, 4: 50.0}.get(len(seen) if cupti else 0, 25.0)

    assert _time(monkeypatch, call_us) == pytest.approx(25.0)


def test_calls_run_a_while_before_they_are_timed(monkeypatch):
    """Up to 0.3 s after the first call a kernel runs faster than the power limit lets it."""
    clock_us = 0.0

    def call_us(replay, cupti):
        nonlocal clock_us
        time_us = 800.0 if clock_us < 200_000 else 1000.0
        clock_us += time_us
        return time_us

    assert _time(monkeypatch, call_us) == pytest.approx(1000.0)


def test_the_l2_clear_is_in_no_calls_time(monkeypatch):
    time_us = _time(monkeypatch, lambda replay, cupti: 25.0, reads_weights=True)
    assert time_us == pytest.approx(25.0)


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
    time = _time(monkeypatch, lambda replay, cupti: call_us + added_us * cupti)
    assert isinstance(time, RefusedTime) != kept
    assert kept or "under CUPTI" in time.reason


def test_clocks_that_disagree_have_no_row(monkeypatch):
    def other_rank(mine):
        without, slowed, replays = mine
        early = 1e3 * (_MEETING_US + 1)
        return (
            without,
            slowed,
            [[(a - early, m - early, e - early) for a, m, e in r] for r in replays],
        )

    time = _time(monkeypatch, lambda replay, cupti: 25.0, other_rank=other_rank)
    assert "clocks disagree" in time.reason


def test_records_that_do_not_fit_the_graph_are_an_error():
    turn = [{"name": name, "start_ns": 0, "end_ns": 1} for name in ("meeting", "call")]
    fit = turn * _graph.GRAPH_CALLS + turn[:1]
    assert _graph._spans(fit, 1, 1) == [(0, 1, 1)] * _graph.GRAPH_CALLS
    assert "records in" in _graph._spans(fit[1:], 1, 1)
    assert "should be" in _graph._spans([turn[1], turn[0]] * _graph.GRAPH_CALLS + turn[:1], 1, 1)


def test_every_replay_ends_where_the_next_starts():
    """Collectives rotate through two or three buffer sets chosen at capture."""
    assert _graph.GRAPH_CALLS % 6 == 0 and _graph._EAGER_CALLS % 6 == 0


def test_the_call_count_is_no_argument():
    """Ranks that capture different counts deadlock."""
    parameters = inspect.signature(_graph.collective_time_ms).parameters
    assert list(parameters) == ["torch", "run_once", "group", "reads_weights"]


def test_a_refused_call_costs_no_other_row():
    refused = pickle.loads(pickle.dumps(RefusedTime("too slow")))  # As it comes from rank 0.
    times = [0.5, refused, 0.25]
    payloads = [
        {"time_ms": t, "algbw_gbps": 1 / (t / 1e3), "busbw_gbps": 1 / (t / 1e3)} for t in times
    ]
    launcher = types.SimpleNamespace(run=lambda per_rank, specs: payloads)
    results = run_comm_batch(launcher, None, [{}, {}, {}])
    assert [r.error for r in results] == [None, "too slow", None]
    assert [r.metrics and r.metrics.time_ms for r in results] == [0.5, None, 0.25]


def test_a_failed_rank_lets_go_of_its_graph_before_it_leaves():
    """``destroy_process_group`` hangs while a graph with collectives is alive."""
    alive = []

    class Graph:
        pass

    def runner():
        graph = Graph()
        alive.append(weakref.ref(graph))
        try:
            raise RuntimeError("inner")
        except RuntimeError as exc:
            raise ValueError("outer") from exc

    try:
        runner()
    except ValueError as exc:
        assert alive[0]() is not None
        _launcher._drop_locals(exc)
        assert alive[0]() is None


@pytest.mark.parametrize("time_ms", [float("nan"), float("inf"), 0.0, -1.0])
def test_a_time_that_is_none_is_not_stored(tmp_path, time_ms):
    """A runner's arithmetic may turn a ``RefusedTime`` into a plain NaN."""
    metrics = CommMetrics(time_ms=time_ms, algbw_gbps=1.0, busbw_gbps=1.0)
    payload = local_worker._to_payload(RunnerResult(metrics=metrics), "TestGPU")
    assert not payload["ok"] and "no measurement" in payload["error"]

    args = AllReduceArgs(message_size_bytes=8, num_gpus=2, dtype=DType.FP32, fabric="nvlink")
    row = ProfileRow(args=args, metrics=metrics, gpu_name="TestGPU", backend="nccl")
    with pytest.raises(ValueError, match="no measurement"):
        Table(find_kernel_profiler_spec("all_reduce", "nccl"), tmp_path / "db").insert([row])
