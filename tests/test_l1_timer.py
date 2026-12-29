from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from profiling.profilers import timer
from profiling.profilers.timer import Timer


@pytest.fixture(autouse=True)
def rests(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    """One entry per wait for the board; these tests have no GPU to wait for."""
    waits: list[None] = []
    monkeypatch.setattr(timer, "wait_for_full_clock", lambda: waits.append(None))
    return waits


def test_timer_do_bench_uses_triton_testing(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[int, int]] = []
    timings = [2.0, 2.1, 1.95]

    def fake_do_bench(fn, *, warmup: int, rep: int) -> float:
        calls.append((warmup, rep))
        fn()
        return timings.pop(0)

    fake_triton = SimpleNamespace(testing=SimpleNamespace(do_bench=fake_do_bench))
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    # do_bench converts a rep COUNT to a ms budget via the estimate; pin it to
    # 1.0 ms/iter so rep=3 -> 3 ms and the call stays CUDA-free.
    monkeypatch.setattr("profiling.profilers.timer._estimate_per_iter_ms", lambda fn: 1.0)

    fn_calls = 0

    def fn() -> None:
        nonlocal fn_calls
        fn_calls += 1

    assert Timer.do_bench(fn, warmup=2, rep=3) == 2.0
    assert calls == [(2, 3), (2, 3), (2, 3)]
    assert fn_calls == 3


def test_timer_warns_when_aggregate_runs_diverge(monkeypatch: pytest.MonkeyPatch):
    timings = [1.0, 1.1, 1.05]

    def fake_do_bench(fn, *, warmup: int, rep: int) -> float:
        del warmup, rep
        fn()
        return timings.pop(0)

    fake_triton = SimpleNamespace(testing=SimpleNamespace(do_bench=fake_do_bench))
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setattr("profiling.profilers.timer._estimate_per_iter_ms", lambda fn: 1.0)

    with pytest.warns(RuntimeWarning, match="Timer aggregate runs differ by 1.10x"):
        assert Timer.do_bench(lambda: None, warmup=0, rep=1) == 1.05


def test_timer_cuda_event_uses_real_cuda_events(monkeypatch: pytest.MonkeyPatch):
    event_pairs: list[FakeEvent] = []

    class FakeEvent:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing is True
            self.recorded = False
            self.synchronized = False
            event_pairs.append(self)

        def record(self) -> None:
            self.recorded = True

        def synchronize(self) -> None:
            self.synchronized = True

        def elapsed_time(self, end: FakeEvent) -> float:
            assert self.recorded
            assert end.recorded
            return 12.0

    class FakeCuda:
        synchronize_calls = 0

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def synchronize() -> None:
            FakeCuda.synchronize_calls += 1

        Event = FakeEvent

    fake_torch = SimpleNamespace(cuda=FakeCuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fn_calls = 0

    def fn() -> None:
        nonlocal fn_calls
        fn_calls += 1

    assert Timer.cuda_event(fn, warmup=2, rep=4) == 3.0
    assert fn_calls == 14
    assert FakeCuda.synchronize_calls == 1
    assert len(event_pairs) == 6
    assert event_pairs[1].synchronized


def test_timer_cupti_uses_reusable_profiler(monkeypatch: pytest.MonkeyPatch):
    calls: list[dict[str, object]] = []
    timings = [3.0, 3.1, 2.95]

    def fake_profile_kernel(fn, **kwargs):
        fn()
        calls.append(kwargs)
        return SimpleNamespace(mean_ms=timings.pop(0))

    fake_cupti = SimpleNamespace(profile_kernel=fake_profile_kernel)
    monkeypatch.setitem(sys.modules, "profiling.profilers.cupti_kernel_profiler", fake_cupti)

    fn_calls = 0

    def fn() -> None:
        nonlocal fn_calls
        fn_calls += 1

    assert Timer.cupti(fn, warmup=3, rep=5, kernel_name="gemm") == 3.0
    assert fn_calls == 3
    assert calls == [
        {
            "num_warmup": 3,
            "num_iter": 5,
            "clear_l2_before_run": True,
            "clear_l2_between_launches": True,
            "kernel_name_contains": "gemm",
        },
        {
            "num_warmup": 3,
            "num_iter": 5,
            "clear_l2_before_run": True,
            "clear_l2_between_launches": True,
            "kernel_name_contains": "gemm",
        },
        {
            "num_warmup": 3,
            "num_iter": 5,
            "clear_l2_before_run": True,
            "clear_l2_between_launches": True,
            "kernel_name_contains": "gemm",
        },
    ]


def _fake_triton_recording(calls: list[tuple[int, int]], timings: list[float]):
    def fake_do_bench(fn, *, warmup: int, rep: int) -> float:
        calls.append((warmup, rep))
        fn()
        return timings.pop(0)

    return SimpleNamespace(testing=SimpleNamespace(do_bench=fake_do_bench))


_FLAT_LAUNCHES = [3.0] * 40
# First quarter ~3.0, last quarter ~3.6: a kernel that downclocked inside the window.
_DRIFTING_LAUNCHES = [3.0] * 20 + [3.6] * 20


_POWER_LIMIT_W = 700.0


def _fake_cupti_module(
    calls: list[dict[str, object]],
    *,
    mean_ms: float = 3.0,
    per_iter_ms: list[float] | None = None,
    power_limited: bool = False,
    full_queue_w: tuple[float, ...] = (650.0,),
):
    """Every window reads the same launches; ``full_queue_w`` goes window by window, and its
    last value stays."""
    launches = _FLAT_LAUNCHES if per_iter_ms is None else per_iter_ms

    def fake_duration(fn, **kwargs):
        kwargs["_kind"] = "duration"
        calls.append(kwargs)
        return SimpleNamespace(
            mean_ms=mean_ms,
            per_iter_ms=launches,
            launch_spans_ns=[],
            busy_share=0.5,
            power_limited=power_limited,
            full_queue_w=full_queue_w[min(len(calls), len(full_queue_w)) - 1],
            power_limit_w=_POWER_LIMIT_W,
        )

    def fake_profile_kernel(fn, **kwargs):
        kwargs["_kind"] = "fixed"
        fn()
        calls.append(kwargs)
        return SimpleNamespace(mean_ms=mean_ms)

    return SimpleNamespace(
        profile_kernel_for_duration=fake_duration,
        profile_kernel=fake_profile_kernel,
    )


def test_timer_cupti_keeps_the_probe_when_the_kernel_does_not_drift(
    monkeypatch: pytest.MonkeyPatch,
):
    """A kernel that holds full clock is final within the probe, so that capture
    is the answer and the 2000 ms budget is never opened."""

    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules, "profiling.profilers.cupti_kernel_profiler", _fake_cupti_module(calls)
    )

    assert Timer.cupti(lambda: None, kernel_name="rmsnorm") == 3.0
    assert len(calls) == 1
    c = calls[0]
    assert c["_kind"] == "duration"
    assert (
        c["num_warmup"],
        c["estimate_iter"],
        c["clear_l2_before_run"],
        c["clear_l2_between_launches"],
        c["min_duration_ms"],
        c["min_iter"],
        c["max_iter"],
    ) == (
        0,
        10,
        True,
        True,
        300,
        10,
        10_000,
    )
    assert c["kernel_name_contains"] == "rmsnorm"


def test_timer_cupti_spends_the_full_budget_when_the_probe_drifts(
    monkeypatch: pytest.MonkeyPatch,
):
    """A throttled kernel pays the full 2000 ms, sized by a fixed launch count
    rather than a second ten-launch estimate the probe already made redundant."""

    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules,
        "profiling.profilers.cupti_kernel_profiler",
        _fake_cupti_module(calls, per_iter_ms=_DRIFTING_LAUNCHES),
    )

    assert Timer.cupti(lambda: None) == 3.0
    # Both captures go through the duration entry point. The sized one must NOT
    # be profile_kernel: that opens one CUPTI window per launch, and the idle
    # gaps between windows read a power-capped kernel up to 13% fast.
    assert [c["_kind"] for c in calls] == ["duration", "duration"]
    assert calls[0]["min_duration_ms"] == 300
    assert calls[0].get("launch_count") is None  # the probe sizes itself
    # The count follows the probe's CLOSING rate (3.6 ms, the throttled one),
    # not its opening 3.0 ms -- ceil(2000 / 3.6) rather than ceil(2000 / 3.0).
    assert calls[1]["launch_count"] == 556


def test_timer_cupti_spends_the_full_budget_under_a_power_limit(monkeypatch: pytest.MonkeyPatch):
    """The fall came before the first launch or too slowly to show as drift."""
    calls: list[dict[str, object]] = []
    module = _fake_cupti_module(calls, power_limited=True, full_queue_w=(710.0,))
    monkeypatch.setitem(sys.modules, "profiling.profilers.cupti_kernel_profiler", module)

    assert Timer.cupti(lambda: None) == 3.0
    assert [c.get("launch_count") for c in calls] == [None, 667]


@pytest.mark.parametrize(("watts", "windows"), [((734.0,), 1), ((800.0, 650.0), 2)])
def test_timer_cupti_measures_a_starved_gpu_again(
    monkeypatch: pytest.MonkeyPatch, watts: tuple[float, ...], windows: int
):
    calls: list[dict[str, object]] = []
    module = _fake_cupti_module(calls, full_queue_w=watts)
    monkeypatch.setitem(sys.modules, "profiling.profilers.cupti_kernel_profiler", module)

    assert Timer.cupti(lambda: None) == 3.0
    assert len(calls) == windows


@pytest.mark.parametrize(("budget", "windows"), [({}, 4), ({"min_duration_ms": 1_000}, 3)])
def test_timer_cupti_rejects_a_gpu_that_stays_starved(
    monkeypatch: pytest.MonkeyPatch, budget: dict[str, int], windows: int
):
    calls: list[dict[str, object]] = []
    module = _fake_cupti_module(calls, full_queue_w=(800.0,))
    monkeypatch.setitem(sys.modules, "profiling.profilers.cupti_kernel_profiler", module)

    with pytest.raises(RuntimeError, match=r"busy 50% .*in each of 3 tries.* 800 W of 700"):
        Timer.cupti(lambda: None, **budget)
    assert len(calls) == windows


def test_timer_cupti_full_budget_count_honours_the_launch_bounds(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules,
        "profiling.profilers.cupti_kernel_profiler",
        _fake_cupti_module(calls, per_iter_ms=_DRIFTING_LAUNCHES),
    )

    assert Timer.cupti(lambda: None, max_rep=200) == 3.0
    assert calls[1]["launch_count"] == 200


def test_timer_cupti_does_not_clear_a_kernel_it_could_not_sample(
    monkeypatch: pytest.MonkeyPatch,
):
    """Too few launches to compare the first with the last means no verdict, so pay the full budget.
    Such a kernel is slow enough that the probe costs little next to it."""

    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules,
        "profiling.profilers.cupti_kernel_profiler",
        _fake_cupti_module(calls, per_iter_ms=[3.0] * 5),
    )

    assert Timer.cupti(lambda: None) == 3.0
    assert [c["_kind"] for c in calls] == ["duration", "duration"]
    assert calls[1]["launch_count"] == 667


def test_timer_cupti_clears_a_kernel_sampled_only_at_the_launch_floor(
    monkeypatch: pytest.MonkeyPatch,
):
    """A probe sized at _CUPTI_MIN_ITER still gets a verdict: one launch against two.

    This is the slow-kernel path, and refusing it a verdict is the most
    expensive mistake the test can make: the kernel pays the probe AND the full
    budget, ending up slower than a plain fixed budget would have been. Measured
    over the A/B, 26 such captures spent 53.8 s to move the answer by 0.10%.
    """

    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules,
        "profiling.profilers.cupti_kernel_profiler",
        _fake_cupti_module(calls, per_iter_ms=[13.0] * 10),
    )

    Timer.cupti(lambda: None)
    assert [c["_kind"] for c in calls] == ["duration"]


def test_timer_cupti_keeps_the_probe_when_drift_stays_under_the_tolerance(
    monkeypatch: pytest.MonkeyPatch,
):
    """1.5% apart head to tail is under tolerance and buys nothing to confirm.

    Grouped by reported drift, the full budget then moved the answer by 0.56%
    for drift in 1-2% but by 4.9-7.3% above it, so the threshold sits at 2%.
    """

    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules,
        "profiling.profilers.cupti_kernel_profiler",
        _fake_cupti_module(calls, per_iter_ms=[1.0] * 20 + [1.015] * 20),
    )

    Timer.cupti(lambda: None)
    assert [c["_kind"] for c in calls] == ["duration"]


def test_timer_cupti_pays_the_full_budget_when_drift_clears_the_tolerance(
    monkeypatch: pytest.MonkeyPatch,
):
    """2.5% apart is real throttling, and the probe's tail is not the answer."""

    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules,
        "profiling.profilers.cupti_kernel_profiler",
        _fake_cupti_module(calls, per_iter_ms=[1.0] * 20 + [1.025] * 20),
    )

    Timer.cupti(lambda: None)
    assert [c["_kind"] for c in calls] == ["duration", "duration"]


def test_timer_cupti_re_estimates_when_the_probe_reports_no_launches(
    monkeypatch: pytest.MonkeyPatch,
):
    """Without a per-launch series there is nothing to size the capture from, so
    the full budget falls back to the duration-sized path and its own estimate."""

    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules,
        "profiling.profilers.cupti_kernel_profiler",
        _fake_cupti_module(calls, per_iter_ms=[]),
    )

    assert Timer.cupti(lambda: None) == 3.0
    assert [c["_kind"] for c in calls] == ["duration", "duration"]
    assert [c["min_duration_ms"] for c in calls] == [300, 2_000]


def test_timer_cupti_explicit_budget_skips_the_probe(monkeypatch: pytest.MonkeyPatch):
    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules,
        "profiling.profilers.cupti_kernel_profiler",
        _fake_cupti_module(calls, per_iter_ms=_DRIFTING_LAUNCHES),
    )

    assert Timer.cupti(lambda: None, min_duration_ms=5_000) == 3.0
    assert [c["min_duration_ms"] for c in calls] == [5_000]


def test_timer_cupti_duration_count_bounds_pass_through(monkeypatch: pytest.MonkeyPatch):
    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules, "profiling.profilers.cupti_kernel_profiler", _fake_cupti_module(calls)
    )

    assert (
        Timer.cupti(
            lambda: None,
            min_duration_ms=750,
            min_rep=50,
            max_rep=200,
        )
        == 3.0
    )
    c = calls[0]
    assert c["min_duration_ms"] == 750
    assert (c["min_iter"], c["max_iter"]) == (50, 200)


def test_timer_cupti_can_explicitly_disable_l2_displacement(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules, "profiling.profilers.cupti_kernel_profiler", _fake_cupti_module(calls)
    )

    assert Timer.cupti(lambda: None, clear_l2=False) == 3.0
    assert calls[0]["clear_l2_before_run"] is False
    assert calls[0]["clear_l2_between_launches"] is False


def test_timer_do_bench_default_is_time_centric(monkeypatch: pytest.MonkeyPatch):
    # No knobs => default 500 ms budget. do_bench is duration-native, so the
    # resolved iter count (max(ceil(500/2.0)=250, min_rep 3)=250) is converted
    # back to a ms budget: 250 * 2.0 = 500 ms handed to Triton.
    calls: list[tuple[int, int]] = []
    monkeypatch.setitem(sys.modules, "triton", _fake_triton_recording(calls, [2.0, 2.0, 2.0]))
    monkeypatch.setattr("profiling.profilers.timer._estimate_per_iter_ms", lambda fn: 2.0)

    assert Timer.do_bench(lambda: None, warmup=7) == 2.0
    assert calls == [(7, 500), (7, 500), (7, 500)]


def test_timer_do_bench_rep_count_converts_to_ms(monkeypatch: pytest.MonkeyPatch):
    # do_bench's Triton rep is a ms budget, so a rep COUNT is converted via the
    # estimate: 300 iters * 2.0 ms/iter = 600 ms.
    calls: list[tuple[int, int]] = []
    monkeypatch.setitem(sys.modules, "triton", _fake_triton_recording(calls, [1.0, 1.0, 1.0]))
    monkeypatch.setattr("profiling.profilers.timer._estimate_per_iter_ms", lambda fn: 2.0)

    assert Timer.do_bench(lambda: None, warmup=4, rep=300) == 1.0
    assert calls == [(4, 600), (4, 600), (4, 600)]


def test_timer_rep_is_mutually_exclusive_with_time_knobs():
    with pytest.raises(ValueError, match="mutually exclusive"):
        Timer.do_bench(lambda: None, warmup=0, rep=300, min_duration_ms=1000)
    with pytest.raises(ValueError, match="mutually exclusive"):
        Timer.cupti(lambda: None, rep=300, min_rep=5)
    with pytest.raises(ValueError, match="mutually exclusive"):
        Timer.cupti(lambda: None, rep=300, min_duration_ms=2_000)


def test_cupti_active_time_floor_and_convergence_are_both_required(
    monkeypatch: pytest.MonkeyPatch,
):
    from profiling.profilers import cupti_kernel_profiler as cupti

    monkeypatch.setattr(cupti, "_require_torch", lambda: SimpleNamespace())
    profiler = SimpleNamespace(clear_l2_bytes=0)

    def capture_once(fn, **kwargs):
        del fn, kwargs
        return [
            cupti.KernelRecord(
                name="gemm",
                device_id=0,
                stream_id=0,
                correlation_id=1,
                start_ns=0,
                end_ns=100_000_000,
                duration_ns=100_000_000,
            )
        ]

    profiler.capture_once = capture_once
    summary = cupti.CuptiKernelProfiler.profile_until_converged(
        profiler,
        lambda: None,
        batch=2,
        min_duration_ms=250,
        min_iter=2,
        max_iter=10,
        tol=0.01,
    )

    # Two identical samples have already converged, but contain only 200 ms.
    # The next complete batch takes active time to 400 ms before stopping.
    assert summary.num_iter == 4
    assert sum(summary.per_iter_ms) == pytest.approx(400.0)


def test_cupti_fails_instead_of_returning_a_short_duration(
    monkeypatch: pytest.MonkeyPatch,
):
    from profiling.profilers import cupti_kernel_profiler as cupti

    monkeypatch.setattr(cupti, "_require_torch", lambda: SimpleNamespace())
    profiler = SimpleNamespace(clear_l2_bytes=0)

    def capture_once(fn, **kwargs):
        del fn, kwargs
        return [
            cupti.KernelRecord(
                name="gemm",
                device_id=0,
                stream_id=0,
                correlation_id=1,
                start_ns=0,
                end_ns=100_000_000,
                duration_ns=100_000_000,
            )
        ]

    profiler.capture_once = capture_once
    with pytest.raises(RuntimeError, match="max_iter"):
        cupti.CuptiKernelProfiler.profile_until_converged(
            profiler,
            lambda: None,
            batch=1,
            min_duration_ms=500,
            min_iter=2,
            max_iter=3,
            tol=0.01,
        )


def test_cupti_multi_launch_unit_splits_target_and_l2_clear_records(
    monkeypatch: pytest.MonkeyPatch,
):
    from profiling.profilers import cupti_kernel_profiler as cupti

    # `_prepare_launch_pattern` warms the callable before probing, so the fake
    # torch has to model the synchronize that follows that warm-up call.
    synchronized: list[object] = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(synchronize=synchronized.append),
    )
    monkeypatch.setattr(cupti, "_require_torch", lambda: fake_torch)

    warm_up_calls: list[int] = []

    def target_fn():
        warm_up_calls.append(1)

    clear_buffer = SimpleNamespace(sum=lambda: None)
    profiler = SimpleNamespace(clear_l2_bytes=0, _clear_buffer=clear_buffer, device=0)

    def record(name: str, ordinal: int, duration_ns: int) -> cupti.KernelRecord:
        return cupti.KernelRecord(
            name=name,
            device_id=0,
            stream_id=0,
            correlation_id=ordinal,
            start_ns=ordinal * 10,
            end_ns=ordinal * 10 + duration_ns,
            duration_ns=duration_ns,
        )

    def capture_once(fn, *, launches_per_run: int, **kwargs):
        del kwargs
        if launches_per_run == 1 and fn is target_fn:
            return [record("target_a", 0, 1_000_000), record("target_b", 1, 2_000_000)]
        if launches_per_run == 1:
            return [record("l2_clear", 0, 500_000)]
        assert launches_per_run == 3
        names = [
            ("target_a", 1_000_000),
            ("target_b", 2_000_000),
            ("l2_clear", 500_000),
            ("target_a", 1_000_000),
            ("target_b", 2_000_000),
            ("l2_clear", 500_000),
            ("target_a", 1_000_000),
            ("target_b", 2_000_000),
        ]
        return [record(name, ordinal, duration) for ordinal, (name, duration) in enumerate(names)]

    profiler.capture_once = capture_once
    summary = cupti.CuptiKernelProfiler.profile_until_converged(
        profiler,
        target_fn,
        batch=1,
        min_duration_ms=9,
        min_iter=2,
        max_iter=3,
        tol=0.01,
        launches_per_run=3,
        clear_l2_between_launches=True,
    )

    assert summary.num_iter == 3
    assert summary.per_iter_ms == pytest.approx([3.0, 3.0, 3.0])
    assert summary.matched_kernel_count_per_run == [2, 2, 2]
    assert summary.matched_kernel_names == ["target_a", "target_b"]
    # The pattern probe warmed the callable outside CUPTI first, so the learned
    # pattern is the steady-state one rather than a cold first call's.
    assert warm_up_calls == [1]
    assert synchronized == [0]


class _FakeBoardWindow:
    power_limited = True
    limit_w = _POWER_LIMIT_W

    def __init__(self, device: int) -> None:
        assert device == 0

    def full_queue_w(self, busy_share: float) -> float:
        return 600.0 / busy_share


def test_cupti_duration_path_estimates_count_then_uses_one_formal_window(
    monkeypatch: pytest.MonkeyPatch,
):
    from profiling.profilers import cupti_kernel_profiler as cupti

    monkeypatch.setattr(cupti, "_require_torch", lambda: SimpleNamespace())
    pattern = cupti._LaunchPattern(callable_kernel_names=("gemm",), clear_kernel_names=())
    monkeypatch.setattr(cupti, "_prepare_launch_pattern", lambda *args, **kwargs: pattern)
    launches: list[tuple[int, bool, bool]] = []

    def capture_unit(
        profiler,
        fn,
        *,
        launches_per_run,
        clear_l2_before_run,
        clear_l2_between_launches,
        **kwargs,
    ):
        del profiler, fn, kwargs
        launches.append((launches_per_run, clear_l2_before_run, clear_l2_between_launches))
        value_ms = 100.0 if launches_per_run == 10 else 110.0
        return cupti._LaunchUnit(
            [value_ms] * launches_per_run, {"gemm"}, [1] * launches_per_run, [(0, 1)], 0.8
        )

    monkeypatch.setattr(cupti, "_capture_launch_unit", capture_unit)
    monkeypatch.setattr(cupti, "BoardWindow", _FakeBoardWindow)
    profiler = SimpleNamespace(clear_l2_bytes=0, device=SimpleNamespace(index=0))
    summary = cupti.CuptiKernelProfiler.profile_for_duration(
        profiler,
        lambda: None,
        estimate_iter=10,
        min_duration_ms=250,
        min_iter=2,
        max_iter=10,
    )

    # ceil(250 / 100) = 3; the formal measurement is one three-launch window.
    assert launches == [(10, True, True), (3, True, True)]
    assert summary.num_iter == 3
    assert summary.launches_per_run == 3
    assert summary.per_iter_ms == [110.0, 110.0, 110.0]
    assert (summary.busy_share, summary.power_limited) == (0.8, True)
    assert (summary.full_queue_w, summary.power_limit_w) == (750.0, _POWER_LIMIT_W)
    assert summary.mean_ms == 110.0


def test_cupti_duration_path_clamps_estimated_count_to_cap(
    monkeypatch: pytest.MonkeyPatch,
):
    from profiling.profilers import cupti_kernel_profiler as cupti

    monkeypatch.setattr(cupti, "_require_torch", lambda: SimpleNamespace())
    pattern = cupti._LaunchPattern(callable_kernel_names=("gemm",), clear_kernel_names=())
    monkeypatch.setattr(cupti, "_prepare_launch_pattern", lambda *args, **kwargs: pattern)
    launch_counts: list[int] = []

    def capture_unit(*args, launches_per_run, **kwargs):
        del args, kwargs
        launch_counts.append(launches_per_run)
        return cupti._LaunchUnit(
            [0.1] * launches_per_run, {"gemm"}, [1] * launches_per_run, [(0, 1)], 1.0
        )

    monkeypatch.setattr(cupti, "_capture_launch_unit", capture_unit)
    monkeypatch.setattr(cupti, "BoardWindow", _FakeBoardWindow)
    profiler = SimpleNamespace(clear_l2_bytes=0, device=SimpleNamespace(index=0))
    summary = cupti.CuptiKernelProfiler.profile_for_duration(
        profiler,
        lambda: None,
        estimate_iter=10,
        min_duration_ms=2_000,
        min_iter=20,
        max_iter=100,
    )

    assert launch_counts == [10, 100]
    assert summary.num_iter == 100
    assert summary.launches_per_run == 100


def test_timer_cupti_rep_uses_fixed_path(monkeypatch: pytest.MonkeyPatch):
    # rep => deterministic fixed-count path: profile_kernel with median-of-3.
    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules, "profiling.profilers.cupti_kernel_profiler", _fake_cupti_module(calls)
    )

    assert (
        Timer.cupti(
            lambda: None,
            warmup=2,
            rep=7,
            kernel_name="g",
            interval_union=True,
        )
        == 3.0
    )
    assert len(calls) == 3  # median of 3 aggregate runs
    assert all(c["_kind"] == "fixed" and c["num_iter"] == 7 for c in calls)
    assert all(c["clear_l2_before_run"] is True for c in calls)
    assert all(c["clear_l2_between_launches"] is True for c in calls)
    assert all(c["interval_union"] is True for c in calls)


def test_cupti_l2_displacement_reads_buffer_then_synchronizes(
    monkeypatch: pytest.MonkeyPatch,
):
    from profiling.profilers import cupti_kernel_profiler as cupti

    calls: list[object] = []
    buffer = SimpleNamespace(device="cuda:0", sum=lambda: calls.append("sum"))
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(synchronize=lambda device: calls.append(("sync", device)))
    )
    monkeypatch.setattr(cupti, "_require_torch", lambda: fake_torch)

    cupti.clear_l2_cache(buffer)

    assert calls == ["sum", ("sync", "cuda:0")]


def test_timer_cuda_event_default_runs_time_centric(monkeypatch: pytest.MonkeyPatch):
    # No knobs => default 500 ms; iteration timer keeps the count directly.
    # ceil(500 / 0.25) = 2000 iters, above the min_rep floor.
    monkeypatch.setattr("profiling.profilers.timer._estimate_per_iter_ms", lambda fn: 0.25)
    loop_iters: list[int] = []

    class FakeEvent:
        def __init__(self, *, enable_timing: bool) -> None:
            self.n = 0

        def record(self) -> None: ...
        def synchronize(self) -> None: ...

        def elapsed_time(self, end: FakeEvent) -> float:
            return 5000.0

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def synchronize() -> None: ...

        Event = FakeEvent

    def counting_fn() -> None:
        loop_iters.append(1)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=FakeCuda))

    # 5000 ms elapsed / 2000 iters = 2.5 ms; aggregate median of 3 == 2.5.
    assert Timer.cuda_event(counting_fn, warmup=0) == 2.5
    # 3 aggregate runs * 2000 iters each (warmup=0, estimate is monkeypatched out).
    assert len(loop_iters) == 6000


def test_timer_warns_multi_gpu_in_min_duration_mode(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "triton", _fake_triton_recording([], [1.0, 1.0, 1.0]))
    monkeypatch.setattr("profiling.profilers.timer._estimate_per_iter_ms", lambda fn: 1.0)
    fake_torch = SimpleNamespace(
        distributed=SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            get_world_size=lambda: 4,
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with pytest.warns(RuntimeWarning, match="non-deterministic across the 4 ranks"):
        Timer.do_bench(lambda: None, warmup=0, min_duration_ms=1000)


def test_local_cupti_profiler_points_at_csrc_extension():
    from profiling.profilers import cupti_kernel_profiler

    assert cupti_kernel_profiler.EXT_SOURCE.name == "cupti_activity_profiler.cpp"
    assert cupti_kernel_profiler.EXT_SOURCE.exists()


def test_timer_cupti_budget_env_pins_the_capture(monkeypatch: pytest.MonkeyPatch):
    """The A/B knob behaves exactly like an explicit budget: no probe, no drift
    verdict, one capture at the requested length."""

    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules,
        "profiling.profilers.cupti_kernel_profiler",
        _fake_cupti_module(calls, per_iter_ms=_DRIFTING_LAUNCHES),
    )
    monkeypatch.setenv("VIBESIM_PROFILE_CUPTI_BUDGET_MS", "2000")

    assert Timer.cupti(lambda: None) == 3.0
    assert [c["min_duration_ms"] for c in calls] == [2_000]


def test_timer_cupti_explicit_budget_outranks_the_env(monkeypatch: pytest.MonkeyPatch):
    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules, "profiling.profilers.cupti_kernel_profiler", _fake_cupti_module(calls)
    )
    monkeypatch.setenv("VIBESIM_PROFILE_CUPTI_BUDGET_MS", "2000")

    assert Timer.cupti(lambda: None, min_duration_ms=750) == 3.0
    assert [c["min_duration_ms"] for c in calls] == [750]


@pytest.mark.parametrize("value", ["2s", "", "-1"])
def test_timer_cupti_budget_env_rejects_a_value_it_cannot_honour(
    monkeypatch: pytest.MonkeyPatch, value: str
):
    """A typo must not quietly restore the adaptive default -- a comparison run
    under the wrong budget looks successful and measures nothing."""

    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules, "profiling.profilers.cupti_kernel_profiler", _fake_cupti_module(calls)
    )
    monkeypatch.setenv("VIBESIM_PROFILE_CUPTI_BUDGET_MS", value)

    if value == "":
        # Blank reads as "not set", which is the shape an unset shell var takes.
        assert Timer.cupti(lambda: None) == 3.0
        assert calls[0]["min_duration_ms"] == 300
        return
    with pytest.raises(ValueError, match="VIBESIM_PROFILE_CUPTI_BUDGET_MS"):
        Timer.cupti(lambda: None)


def test_timer_cupti_never_splits_the_budget_across_capture_windows(
    monkeypatch: pytest.MonkeyPatch,
):
    """The sized capture must stay one uninterrupted CUPTI window.

    ``profile_kernel`` with ``num_iter=N`` opens N windows, and the board
    recovers in the gaps: measured on batched_gemm and single_gemm, that read
    power-capped kernels 1-13% faster than they sustain, reproducibly. The
    fixed-count path exists precisely to avoid that, so a regression here is a
    silent accuracy loss rather than a failure.
    """

    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules,
        "profiling.profilers.cupti_kernel_profiler",
        _fake_cupti_module(calls, per_iter_ms=_DRIFTING_LAUNCHES),
    )

    Timer.cupti(lambda: None)
    assert not any(call["_kind"] == "fixed" for call in calls)


def test_timer_cupti_probe_may_run_as_many_launches_as_the_full_budget(
    monkeypatch: pytest.MonkeyPatch,
):
    """A 34 us GEMM downclocks only after 4,400 launches; a probe capped below that
    stores its full-clock time."""

    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules,
        "profiling.profilers.cupti_kernel_profiler",
        _fake_cupti_module(calls, per_iter_ms=_DRIFTING_LAUNCHES),
    )

    Timer.cupti(lambda: None)
    assert [call["max_iter"] for call in calls] == [10_000, 10_000]


@pytest.mark.parametrize("launches", [10, 40, 2_000])
def test_a_fall_early_in_the_probe_is_drift(launches: int):
    """The clock falls after an eighth of the probe: the first quarter is mostly past it."""
    before = max(1, launches // 8)
    assert timer._drifted([3.0] * before + [3.6] * (launches - before))
    assert not timer._drifted([3.0] * launches)


def test_timer_cupti_max_rep_also_bounds_the_probe(monkeypatch: pytest.MonkeyPatch):
    """``max_rep`` is a ceiling on every capture, the probe included."""

    calls: list[dict[str, object]] = []
    monkeypatch.setitem(
        sys.modules, "profiling.profilers.cupti_kernel_profiler", _fake_cupti_module(calls)
    )

    Timer.cupti(lambda: None, max_rep=200)
    assert calls[0]["max_iter"] == 200


def test_default_l2_flush_reads_torch_l2_cache_size(monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace

    from profiling.profilers import cupti_kernel_profiler as ckp

    mib = 1024 * 1024

    def fake_torch(props):
        cuda = SimpleNamespace(get_device_properties=lambda device: props)
        return SimpleNamespace(cuda=cuda)

    # B200 reports 126.5 MiB of L2: the flush is 2 x L2, not the 64 MiB floor.
    b200 = SimpleNamespace(L2_cache_size=132644864)
    monkeypatch.setattr(ckp, "_require_torch", lambda: fake_torch(b200))
    assert ckp.default_l2_flush_bytes(0) == 2 * 132644864

    # A small L2 keeps the 64 MiB floor, and a missing attribute falls back to it.
    monkeypatch.setattr(
        ckp, "_require_torch", lambda: fake_torch(SimpleNamespace(L2_cache_size=6 * mib))
    )
    assert ckp.default_l2_flush_bytes(0) == 64 * mib
    monkeypatch.setattr(ckp, "_require_torch", lambda: fake_torch(SimpleNamespace()))
    assert ckp.default_l2_flush_bytes(0) == 64 * mib
