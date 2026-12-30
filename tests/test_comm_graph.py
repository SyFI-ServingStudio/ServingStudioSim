"""CPU checks for the one timer of the multi-GPU runners, against a stand-in for torch.cuda."""

from __future__ import annotations

import contextlib
import inspect
import json
import pickle
import sys
import types
import weakref

import pytest

from profiling.db.args import DType
from profiling.db.registry import BackendSupport, find_kernel_profiler_spec
from profiling.db.table import ProfileRow, Table
from profiling.exec import local_worker
from profiling.exec.payload import chunk_result_from_payload
from profiling.kernels.all_reduce import AllReduceArgs
from profiling.profilers import cupti_kernel_profiler
from profiling.runners.comm import _graph, _launcher
from profiling.runners.comm._batch import run_comm_batch
from profiling.runners.metrics import (
    CommMetrics,
    DoubtfulTime,
    RefusedTime,
    RunnerResult,
    TracedTime,
)

_LATE_US, _MEETING_US = 40.0, 17.0


class _Token(list):
    """The one-element tensor of the meetings; adding to it is a kernel the host launches."""

    def __init__(self, values, cuda):
        super().__init__(values)
        self.cuda = cuda

    def add_(self, value):
        self.cuda.clock_us += 7.0
        self.cuda.launch("add", 2.0)


class _Cuda:
    """Runs a captured graph as a list of nodes; every kernel advances this rank's clock."""

    def __init__(self, call_us, meeting_us):
        self.meeting_us = meeting_us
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
        us = self.meeting_us(self.records is not None) if self.met else _LATE_US
        self.launch("meeting", us)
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


def _time(
    monkeypatch,
    call_us,
    joins=True,
    other_rank=lambda mine: mine,
    reads_weights=False,
    meeting_us=lambda cupti: _MEETING_US,
):
    cuda, barriers, meetings = _Cuda(call_us, meeting_us), [], []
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
        get_rank=lambda group: 0,
        get_process_group_ranks=lambda group: [0, 1],
        new_group=lambda ranks, backend, **_: f"{backend} g",
    )
    torch = types.ModuleType("torch")
    torch.cuda, torch.distributed = cuda, dist
    torch.ones = lambda count, device: _Token([1.0] * count, cuda)
    clock = types.SimpleNamespace(
        CLOCK_REALTIME="host", clock_gettime_ns=lambda which: round(cuda.clock_us * 1e3)
    )
    monkeypatch.setattr(_graph, "time", clock)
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
    # host, around every call, as often without the calls, and in the two graphs that show
    # how many kernels that is.
    each = 2 if reads_weights else 1
    assert meetings == [False] * each + [True] * (each * (2 * _graph.GRAPH_CALLS + 3) + 1)
    assert rests == [2]
    if isinstance(time_ms, RefusedTime):
        return time_ms
    if isinstance(time_ms, DoubtfulTime):
        return DoubtfulTime(1e3 * time_ms, time_ms.doubt, time_ms.trace, time_ms.retries)
    return TracedTime(1e3 * time_ms, time_ms.trace)


def _edited(edit, calls=True):
    """The other rank as this one, with ``edit`` applied to each of its turns."""
    return lambda mine: mine._replace(
        calls=calls, replays=[[edit(turn) for turn in replay] for replay in mine.replays]
    )


def _slower_by(us):
    """The other rank has a call, which ends later: both then start the next meeting later."""
    return _edited(
        lambda turn: turn._replace(
            started=turn.started or turn.met, done=(turn.done or turn.met) + 1e3 * us
        )
    )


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


def test_a_rank_without_a_call_does_not_move_the_start(monkeypatch):
    """It left the meeting 6 us after the others: the call still takes 25 us, not 19."""
    late = _edited(lambda turn: turn._replace(met=turn.met + 6e3, started=None, done=None), False)
    assert _time(monkeypatch, lambda replay, cupti: 25.0, other_rank=late) == pytest.approx(25.0)


def test_a_call_without_kernels_has_no_row(monkeypatch):
    none = _edited(lambda turn: turn._replace(started=None, done=None))
    time = _time(monkeypatch, lambda replay, cupti: 25.0, other_rank=none)
    assert "no kernel of a rank's call" in time.reason
    # Nor does a call that no rank makes.
    assert "no rank" in _time(monkeypatch, None, joins=False).reason


def test_a_call_that_ends_before_it_starts_has_no_row(monkeypatch):
    """One such turn is enough: the median would hide it."""

    def other_rank(mine):
        first, *rest = [list(replay) for replay in mine.replays]
        first[3] = first[3]._replace(met=first[3].done + 1)
        return mine._replace(replays=[first, *rest])

    time = _time(monkeypatch, lambda replay, cupti: 25.0, other_rank=other_rank)
    assert "a call of" in time.reason


def test_a_rank_whose_call_ends_before_it_starts_has_no_row(monkeypatch):
    """The other rank ends last, so the time of the group shows nothing."""
    odd = _edited(lambda turn: turn._replace(started=turn.done, done=turn.done - 5e3))
    time = _time(monkeypatch, lambda replay, cupti: 25.0, other_rank=odd)
    assert "ends before it starts" in time.reason


def test_a_rank_without_a_call_has_no_kernels_of_one(monkeypatch):
    other = _edited(lambda turn: turn, calls=False)
    time = _time(monkeypatch, lambda replay, cupti: 25.0, other_rank=other)
    assert "a rank without a call has kernels" in time.reason


@pytest.mark.parametrize(
    ("call_us", "added_us", "kept"), [(25.0, 2.4, True), (25.0, 2.6, False), (500.0, 9.0, True)]
)
def test_a_call_cupti_always_slows_is_in_doubt(monkeypatch, call_us, added_us, kept):
    time = _time(monkeypatch, lambda replay, cupti: call_us + added_us * cupti)
    assert time == pytest.approx(call_us + added_us)
    assert isinstance(time, DoubtfulTime) != kept
    assert kept or (time.retries == 2 and time.doubt.count(f"{call_us + added_us:.1f} us (+") == 3)


@pytest.mark.parametrize(
    ("added_us", "row_us", "retries"),
    [([9.0, 0.0], 25.0, None), ([9.0, -5.0, 0.0], 25.0, None), ([9.0, -5.0, 4.0], 29.0, 2)],
)
def test_a_call_in_doubt_is_timed_three_times_at_most(monkeypatch, added_us, row_us, retries):
    """The first reading that passes is the row; without one it is the middle reading."""
    windows, tried = [], []

    def call_us(replay, cupti):
        if cupti and (not windows or not windows[-1]):
            tried.append(added_us[len(tried)])  # An IndexError is a reading too many.
        windows.append(cupti)
        return 25.0 + tried[-1] * cupti if tried else 25.0

    time = _time(monkeypatch, call_us)
    assert time == pytest.approx(row_us) and len(tried) == len(added_us)
    assert getattr(time, "retries", None) == retries


def test_a_call_that_drifts_is_held_against_both_sides_of_the_window(monkeypatch):
    """It gets 10 us shorter from phase to phase: CUPTI's turns lie between the others."""
    windows = []

    def call_us(replay, cupti):
        if cupti and (not windows or windows[-1] != "on"):
            windows.append("on")
        if not cupti and windows and windows[-1] == "on":
            windows.append("off")
        # The windows before the call's own count kernels and time the meeting alone.
        return 100.0 - 10.0 * len(windows)

    time = _time(monkeypatch, call_us)
    assert not isinstance(time, RefusedTime)
    before, after = time.trace["a_turn_before_and_after_cupti_us"]
    assert before - after == pytest.approx(20.0)
    assert time.trace["cupti_adds_to_the_call_us"] == pytest.approx(0.0)


@pytest.mark.parametrize(("added_us", "kept"), [(0.0, True), (2.6, False)])
def test_a_meeting_cupti_slows_is_not_the_calls(monkeypatch, added_us, kept):
    time = _time(
        monkeypatch,
        lambda replay, cupti: 25.0 + added_us * cupti,
        meeting_us=lambda cupti: _MEETING_US + 4.0 * cupti,
    )
    assert isinstance(time, DoubtfulTime) != kept
    # The row is what CUPTI recorded; only the check takes the meeting's share off.
    assert time == pytest.approx(25.0 + added_us)
    trace = time.trace
    assert trace["cupti_adds_to_a_turn_us"] == pytest.approx(4.0 + added_us)
    assert trace["cupti_adds_to_a_turn_without_the_call_us"] == pytest.approx(4.0)
    assert trace["cupti_adds_to_the_call_us"] == pytest.approx(added_us)
    assert trace["kept_by_the_difference_only"] == kept


def test_the_trace_tells_how_far_apart_the_ranks_start(monkeypatch):
    late = _edited(lambda turn: turn._replace(met=turn.met + 2e3, started=turn.started + 3e3))
    time = _time(monkeypatch, lambda replay, cupti: 25.0, other_rank=late)
    assert time == pytest.approx(23.0)
    trace = time.trace
    assert trace["ranks_leave_the_meeting_within_us"] == pytest.approx([2.0, 2.0])
    assert trace["ranks_start_the_call_within_us"] == pytest.approx([3.0, 3.0])


def test_a_gpu_whose_clock_is_late_is_put_right(monkeypatch):
    """Its records are 3 us late, and so are those of the kernels its host launches."""
    late = _edited(lambda turn: _graph._Turn(*(at + 3000 for at in turn)))
    other = lambda mine: late(mine)._replace(clock_late=mine.clock_late + 3000)  # noqa: E731
    time = _time(monkeypatch, lambda replay, cupti: 25.0, other_rank=other)
    assert time == pytest.approx(25.0)
    assert time.trace["ranks_leave_the_meeting_within_us"] == pytest.approx([0.0, 0.0])
    assert time.trace["clock_late_by_rank_us"] == pytest.approx([-1.5, 1.5])


@pytest.mark.parametrize("late, slow", [(0, 0), (3, 0), (0, 2), (3, 2)])
def test_a_slow_path_to_a_gpu_is_not_a_late_clock(late, slow):
    """Every other launch is held up, and that moves no clock either."""
    records, launched = [], []
    for at in range(0, 10000, 100):
        start = at + 7 + slow + 50 * (at // 100 % 2)
        records.append({"start_ns": start + late, "end_ns": start + 2 + late})
        launched.append((at, start + 2 + 7 + slow))
    assert _graph._clock_late(records, launched) == late


def test_clocks_that_disagree_have_no_row(monkeypatch):
    early = 1e3 * (_MEETING_US + 1)
    other_rank = _edited(lambda turn: _graph._Turn(*(at - early for at in turn)))
    time = _time(monkeypatch, lambda replay, cupti: 25.0, other_rank=other_rank)
    assert "clocks disagree" in time.reason


def test_records_that_do_not_fit_the_graph_have_no_row(monkeypatch):
    turn = [{"name": name, "start_ns": 0, "end_ns": 1} for name in ("meeting", "call")]
    fit = turn * _graph.GRAPH_CALLS + turn[:1]
    assert _graph._turns(fit, 1, 1) == [(0, 1, 0, 1)] * _graph.GRAPH_CALLS
    assert "records in" in _graph._turns(fit[1:], 1, 1)
    assert "should be" in _graph._turns([turn[1], turn[0]] * _graph.GRAPH_CALLS + turn[:1], 1, 1)
    # A record too many or too few in the window of several replays: no telling whose.
    for records in (fit * 7 + turn[:1], fit * 6 + fit[1:]):
        assert _graph._replays(records, 7, 1, 1) == [f"{len(records)} records in 7 replays"] * 7
    # Every rank refuses when one has such records.
    broken = lambda mine: mine._replace(replays=["50 records in 7 replays"] * 5)  # noqa: E731
    time = _time(monkeypatch, lambda replay, cupti: 25.0, other_rank=broken)
    assert "50 records in 7 replays" in time.reason


def test_the_call_of_a_gpu_by_itself_starts_when_the_clears_end():
    """One rank's meeting runs no kernel."""
    clear, call = (
        {"name": name, "start_ns": start, "end_ns": start + 1}
        for name, start in (("clear", 0), ("call", 3))
    )
    records = [clear, clear, call] * _graph.GRAPH_CALLS + [clear, clear]
    assert _graph._turns(records, 2, 0) == [(0, 1, 3, 4)] * _graph.GRAPH_CALLS
    assert "records in" in _graph._turns([call] * _graph.GRAPH_CALLS, 0, 0)


def test_every_replay_ends_where_the_next_starts():
    """Collectives rotate through two or three buffer sets chosen at capture."""
    assert _graph.GRAPH_CALLS % 6 == 0 and _graph._EAGER_CALLS % 6 == 0


def test_the_call_count_is_no_argument():
    """Ranks that capture different counts deadlock."""
    parameters = inspect.signature(_graph.collective_time_ms).parameters
    assert list(parameters) == ["torch", "run_once", "group", "reads_weights"]


def test_a_refused_call_costs_no_other_row():
    # As they come from rank 0.
    refused, traced = pickle.loads(
        pickle.dumps((RefusedTime("too slow", {"n": 1}), TracedTime(0.25, {"n": 2})))
    )
    times = [0.5, refused, traced]
    payloads = [
        {"time_ms": t, "algbw_gbps": 1 / (t / 1e3), "busbw_gbps": 1 / (t / 1e3)} for t in times
    ]
    launcher = types.SimpleNamespace(run=lambda per_rank, specs: payloads)
    results = run_comm_batch(launcher, None, [{}, {}, {}])
    assert [r.error for r in results] == [None, "too slow", None]
    assert [r.metrics and r.metrics.time_ms for r in results] == [0.5, None, 0.25]
    assert [r.trace for r in results] == [None, {"n": 1}, {"n": 2}]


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


def test_the_trace_names_the_row_of_every_record(monkeypatch, tmp_path):
    times = [TracedTime(0.5, {"row_us": 500.0}), RefusedTime("too slow", {"row_us": 7.0}), 0.25]
    spec = types.SimpleNamespace(
        supports=BackendSupport(compute=None),
        args_schema=AllReduceArgs,
        load_list_runner=lambda: (
            lambda specs: [
                RunnerResult.of(CommMetrics(time_ms=t, algbw_gbps=1.0, busbw_gbps=1.0))
                for t in times
            ]
        ),
        load_row_provenance=lambda: None,
    )
    for name, value in {
        "find_kernel_profiler_spec": lambda kind, backend: spec,
        "unsupported_device": lambda *_: None,
        "_current_gpu_name": lambda: "NVIDIA B200",
        "_runtime_versions": lambda backend: {},
        "_visible_gpu_uuids": lambda: [],
    }.items():
        monkeypatch.setattr(local_worker, name, value)
    monkeypatch.setattr(local_worker.autotune_guard, "install", lambda: None)
    monkeypatch.setenv("VIBESIM_PROFILE_CUPTI_TRACE", str(tmp_path / "trace"))
    args = [
        dict(message_size_bytes=n, num_gpus=2, dtype="fp32", fabric="nvlink") for n in (8, 16, 32)
    ]
    request = {"kernel_kind": "all_reduce", "specs": [arg | {"backend": "nccl"} for arg in args]}
    (tmp_path / "in").write_text(json.dumps(request))
    local_worker._worker_main(tmp_path / "in", tmp_path / "out")

    lines = [json.loads(line) for line in (tmp_path / "trace").read_text().splitlines()]
    assert [(line["args"]["message_size_bytes"], line["row_us"]) for line in lines] == [
        (8, 500.0),
        (16, 7.0),
    ]
    assert {(line["kernel_kind"], line["backend"]) for line in lines} == {("all_reduce", "nccl")}


@pytest.mark.parametrize("time_ms", [float("nan"), float("inf"), 0.0, -1.0])
def test_a_time_that_is_none_is_not_stored(tmp_path, time_ms):
    """A runner's arithmetic may turn a ``RefusedTime`` into a plain NaN."""
    metrics = CommMetrics(time_ms=time_ms, algbw_gbps=1.0, busbw_gbps=1.0)
    payload = local_worker._to_payload(RunnerResult(metrics=metrics), "NVIDIA B200")
    assert not payload["ok"] and "no measurement" in payload["error"]

    args = AllReduceArgs(message_size_bytes=8, num_gpus=2, dtype=DType.FP32, fabric="nvlink")
    row = ProfileRow(args=args, metrics=metrics, gpu_name="NVIDIA B200", backend="nccl")
    with pytest.raises(ValueError, match="no measurement"):
        Table(find_kernel_profiler_spec("all_reduce", "nccl"), tmp_path / "db").insert([row])


def test_a_time_in_doubt_is_stored_with_its_doubt(tmp_path):
    """Readers find the row, so it is not measured again; a reading that passes clears it."""
    args = AllReduceArgs(message_size_bytes=8, num_gpus=2, dtype=DType.FP32, fabric="nvlink")
    table = Table(find_kernel_profiler_spec("all_reduce", "nccl"), tmp_path / "db")

    def store(time_ms):
        metrics = CommMetrics(time_ms=time_ms, algbw_gbps=1.0, busbw_gbps=1.0)
        payload = json.loads(
            json.dumps(local_worker._to_payload(RunnerResult.of(metrics), "NVIDIA B200"))
        )
        found = chunk_result_from_payload(payload)
        row = ProfileRow(
            args=args,
            metrics=found.metrics,
            gpu_name="NVIDIA B200",
            backend="nccl",
            doubt=found.doubt,
            retries=found.retries,
        )
        table.insert([row])
        (stored,) = table.rows_for([args], backend="nccl", gpu_name="NVIDIA B200")
        (read,) = table.query([args], backend="nccl", gpu_name="NVIDIA B200")
        assert read.time_ms == pytest.approx(float(time_ms))
        return stored["is_outlier"], stored["retry_count"], stored["outlier_reason"]

    assert store(DoubtfulTime(0.5, "CUPTI changed the call", {}, 2)) == (
        0,
        2,
        "CUPTI changed the call",
    )
    assert store(TracedTime(0.4, {})) == (0, 0, None)
