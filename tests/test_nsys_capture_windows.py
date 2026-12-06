"""Multi-window NSYS capture: config, nsys argv, the window scheduler, and the
merge of per-window exports into one parseable SQLite."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import pytest

from alignment.profiler import nsys_capture
from alignment.profiler.config import NsysConfig
from alignment.profiler.nsys_capture import (
    CaptureWindowScheduler,
    ResolvedNsysExecutable,
    build_nsys_prefix,
    merge_window_sqlite,
    read_capture_windows,
    tag_capture_windows,
    window_report_path,
)


def _windows(*pairs):
    return [{"start_seconds": s, "duration_seconds": d} for s, d in pairs]


# -- config -----------------------------------------------------------------------


def test_capture_windows_validate_and_normalize():
    config = NsysConfig(capture_windows=_windows((0, 30), (120, 30.5), (600, 60)))
    config.validate()
    assert config.capture_window_spans() == [(0.0, 30.0), (120.0, 30.5), (600.0, 60.0)]
    assert NsysConfig().capture_window_spans() is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"capture_windows": []}, "non-empty list"),
        ({"capture_windows": _windows((10, 5), (12, 5))}, "non-overlapping"),
        ({"capture_windows": _windows((60, 5), (0, 5))}, "non-overlapping"),
        ({"capture_windows": _windows((0, 0))}, "duration_seconds must be positive"),
        ({"capture_windows": _windows((-1, 5))}, "must not be negative"),
        ({"capture_windows": _windows((True, 5))}, "must be a number"),
        ({"capture_windows": [{"start_seconds": 0}]}, "exactly start_seconds"),
        ({"capture_windows": [{"start": 0, "duration_seconds": 1}]}, "exactly start_seconds"),
        (
            {"capture_windows": _windows((0, 5)), "capture_duration_seconds": 5.0},
            "exclusive",
        ),
        (
            {"capture_windows": _windows((0, 5)), "capture_mode": "full"},
            "requires capture_mode=cuda_profiler_api",
        ),
    ],
)
def test_capture_windows_reject_bad_specs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        NsysConfig(**kwargs).validate()


def test_adjacent_windows_are_allowed():
    NsysConfig(capture_windows=_windows((0, 10), (10, 10))).validate()


# -- nsys argv --------------------------------------------------------------------


def _executable() -> ResolvedNsysExecutable:
    return ResolvedNsysExecutable(
        path=Path("/opt/nsys/bin/nsys"), version="2025.5.2", supports_cuda_event_trace=True
    )


def test_single_capture_prefix_is_unchanged():
    assert build_nsys_prefix(_executable(), NsysConfig(), Path("/x/run")) == [
        "/opt/nsys/bin/nsys",
        "profile",
        "--trace-fork-before-exec=true",
        "--trace=cuda,nvtx",
        "--sample=none",
        "--cpuctxsw=none",
        "--cuda-graph-trace=node",
        "--cuda-event-trace=false",
        "--force-overwrite=true",
        "-o",
        "/x/run",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
    ]


def test_windowed_prefix_repeats_once_per_window():
    config = NsysConfig(capture_windows=_windows((0, 10), (60, 10), (200, 10)))
    prefix = build_nsys_prefix(_executable(), config, Path("/x/run"))
    assert prefix[-2:] == ["--capture-range=cudaProfilerApi", "--capture-range-end=repeat:3"]
    assert "--capture-range-end=stop" not in prefix
    # Nsight numbers repeated ranges from 1 after the -o stem.
    assert window_report_path(Path("/x/run"), 0) == Path("/x/run.1.nsys-rep")
    assert window_report_path(Path("/x/run"), 2) == Path("/x/run.3.nsys-rep")


# -- scheduler --------------------------------------------------------------------


class _FakeTime:
    """A monotonic clock that jumps through waits until the replay 'ends'.

    A wait reaching past ``replay_end`` parks there until the scheduler is
    cancelled, as the real event wait does while the replay runs.
    """

    def __init__(self, replay_end: float, stop_cost: float = 0.0):
        self.now = 0.0
        self.replay_end = replay_end
        self.stop_cost = stop_cost
        self.calls: list[tuple[bool, float]] = []
        self.scheduler: CaptureWindowScheduler | None = None
        self.parked = threading.Event()

    def clock(self) -> int:
        return int(round(self.now * 1e9))

    def wait(self, seconds: float) -> bool:
        target = self.now + seconds
        if target <= self.replay_end:
            self.now = target
            return False
        self.now = max(self.now, self.replay_end)
        self.parked.set()
        self.scheduler._cancelled.wait()
        return True

    def set_active(self, active: bool) -> None:
        self.calls.append((active, self.now))
        if not active:
            self.now += self.stop_cost

    def make(self, spans) -> CaptureWindowScheduler:
        self.scheduler = CaptureWindowScheduler(
            spans, self.set_active, clock=self.clock, wait=self.wait
        )
        return self.scheduler

    def run(self, spans) -> dict:
        scheduler = self.make(spans)
        scheduler.start()
        while not self.parked.is_set() and scheduler._thread.is_alive():
            time.sleep(0.001)
        if self.replay_end > self.now:
            self.now = self.replay_end
        return scheduler.finish()


def test_scheduler_opens_and_closes_each_window_on_time():
    fake = _FakeTime(replay_end=1_000)
    summary = fake.run([(0, 10), (30, 10), (100, 20)])
    assert fake.calls == [
        (True, 0), (False, 10), (True, 30), (False, 40), (True, 100), (False, 120)
    ]
    assert summary["started_windows"] == 3
    assert [w["stopped_by"] for w in summary["windows"]] == ["schedule"] * 3
    assert [w["started_offset_seconds"] for w in summary["windows"]] == [0, 30, 100]


def test_scheduler_first_window_at_zero_opens_before_start_returns():
    fake = _FakeTime(replay_end=1_000)
    scheduler = fake.make([(0, 10)])
    scheduler.start()
    assert fake.calls[0] == (True, 0)
    scheduler.finish()


def test_scheduler_closes_an_open_window_at_replay_end_and_skips_later_ones():
    fake = _FakeTime(replay_end=105)
    summary = fake.run([(0, 10), (100, 20), (300, 10)])
    assert fake.calls == [(True, 0), (False, 10), (True, 100), (False, 105)]
    assert summary["started_windows"] == 2
    windows = summary["windows"]
    assert windows[1]["stopped_by"] == "replay_end"
    assert windows[2]["started_offset_seconds"] is None


def test_scheduler_opens_late_when_a_stop_overruns_the_next_start():
    # Each stop blocks for 25 s (Nsight flush); window 1 was due at 30 s.
    fake = _FakeTime(replay_end=1_000, stop_cost=25)
    summary = fake.run([(0, 10), (30, 10)])
    assert fake.calls[:3] == [(True, 0), (False, 10), (True, 35)]
    assert summary["windows"][1]["planned_start_seconds"] == 30
    assert summary["windows"][1]["started_offset_seconds"] == 35


def test_scheduler_reports_a_failed_start_or_stop():
    fake = _FakeTime(replay_end=1_000)

    def flaky(active):
        fake.calls.append((active, fake.now))
        if not active:
            raise RuntimeError("stop_profile returned 500")

    scheduler = CaptureWindowScheduler([(5, 10)], flaky, clock=fake.clock, wait=fake.wait)
    fake.scheduler = scheduler
    scheduler.start()
    scheduler._thread.join(5)
    with pytest.raises(RuntimeError, match="capture window start/stop failed"):
        scheduler.finish()
    scheduler.finish(raise_errors=False)


# -- merge ------------------------------------------------------------------------

_STRINGS_BY_WINDOW = [
    # Different id assignment per report, as each export interns its own.
    ["cudaLaunchKernel_v7000", "gemm_kernel", "attn_kernel"],
    ["attn_kernel", "gemm_kernel", "cudaLaunchKernel_v7000"],
]


def _window_export(path: Path, session_start: int, iterations: list[int], first_corr: int):
    """One window report's export: TP2 workers on devices 0/1, one forward per
    iteration and two kernels (gemm then attn) per device and forward."""
    con = sqlite3.connect(str(path))
    con.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER);
        CREATE TABLE PROCESSES (globalPid INTEGER, pid INTEGER, name TEXT);
        CREATE TABLE NVTX_EVENTS (
            id INTEGER PRIMARY KEY, start INTEGER, end INTEGER, globalTid INTEGER,
            text TEXT, textId INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            globalPid INTEGER, deviceId INTEGER, correlationId INTEGER, start INTEGER,
            end INTEGER, demangledName INTEGER, shortName INTEGER, streamId INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
            globalTid INTEGER, start INTEGER, end INTEGER, nameId INTEGER, correlationId INTEGER
        );
        """
    )
    strings = _STRINGS_BY_WINDOW[0 if first_corr == 1 else 1]
    sid = {value: index for index, value in enumerate(strings, start=1)}
    con.executemany("INSERT INTO StringIds VALUES (?, ?)", list(enumerate(strings, start=1)))
    con.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?)", (session_start,))
    pids = {0: (1 << 24, 7), 1: (2 << 24, 8)}
    for device, (global_pid, pid) in pids.items():
        con.execute("INSERT INTO PROCESSES VALUES (?, ?, ?)", (global_pid, pid, "Worker"))
    corr = first_corr
    for slot, iteration in enumerate(iterations):
        start = 1_000 + slot * 1_000  # relative to this report's session start
        for device, (global_pid, pid) in pids.items():
            tid = global_pid + pid
            con.execute(
                "INSERT INTO NVTX_EVENTS(start, end, globalTid, text) VALUES (?, ?, ?, ?)",
                (start, start + 500, tid, f"sglang_iteration({iteration}): forward"),
            )
            for offset, kernel in ((10, "gemm_kernel"), (200, "attn_kernel")):
                con.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)",
                    (tid, start + offset, start + offset + 5, sid["cudaLaunchKernel_v7000"], corr),
                )
                con.execute(
                    "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?, ?, 7)",
                    (
                        global_pid, device, corr, start + offset + 20, start + offset + 120,
                        sid[kernel], sid[kernel],
                    ),
                )
                corr += 1
    con.commit()
    con.close()


def _two_windows(tmp_path: Path) -> list[Path]:
    first, second = tmp_path / "run.1.sqlite", tmp_path / "run.2.sqlite"
    _window_export(first, 10**18, [4, 5], first_corr=1)
    # Second report starts 60 s later on the wall clock; correlation ids continue.
    _window_export(second, 10**18 + 60 * 10**9, [90, 91, 92], first_corr=100)
    return [first, second]


def test_merge_moves_later_windows_onto_the_first_timeline(tmp_path):
    merged = merge_window_sqlite(_two_windows(tmp_path), tmp_path / "run.sqlite")
    windows = read_capture_windows(merged)
    assert [(w["window"], w["time_shift_ns"], w["kernel_rows"]) for w in windows] == [
        (0, 0, 8),
        (1, 60 * 10**9, 12),
    ]
    assert windows[1]["start_ns"] == 60 * 10**9 + 1_000
    con = sqlite3.connect(merged)
    assert con.execute("SELECT COUNT(*) FROM PROCESSES").fetchone() == (2,)
    # Kernel names survive the string re-basing in both windows.
    names = con.execute(
        "SELECT s.value, COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN StringIds s ON s.id = k.demangledName GROUP BY s.value ORDER BY s.value"
    ).fetchall()
    assert names == [("attn_kernel", 10), ("gemm_kernel", 10)]
    con.close()
    assert read_capture_windows(tmp_path / "run.1.sqlite") is None


def test_merged_windows_parse_to_unique_ordered_tagged_iterations(tmp_path):
    from alignment.nsys.parse import parse_trace, write_kernel_sequences
    from alignment.nsys.parsed_io import read_parsed, write_parsed

    merged = merge_window_sqlite(_two_windows(tmp_path), tmp_path / "run.sqlite")
    parsed = parse_trace(merged, None, tp_size=2, dp_rank_by_device={0: 0, 1: 0})
    assert parsed["iterations"] == [4, 5, 90, 91, 92]
    tag_capture_windows(parsed, read_capture_windows(merged))
    assert [d["capture_window"] for d in parsed["iteration_details"]] == [0, 0, 1, 1, 1]
    assert [
        (w["iterations"], w["first_iteration"], w["last_iteration"])
        for w in parsed["capture_windows"]
    ] == [(2, 4, 5), (3, 90, 92)]
    for detail in parsed["iteration_details"]:
        for range_row in detail["ranges"]:
            names = [parsed["kernel_names"][k["name_id"]] for k in range_row["kernels"]]
            assert names == ["gemm_kernel", "attn_kernel"]
    # Downstream artifacts accept the merged result unchanged.
    write_parsed(tmp_path / "parsed.json", parsed)
    write_kernel_sequences(tmp_path / "kernel_sequences.json", parsed, tmp_path / "parsed.json")
    again = read_parsed(tmp_path / "parsed.json")
    assert again["capture_windows"] == parsed["capture_windows"]
    assert [d["capture_window"] for d in again["iteration_details"]] == [0, 0, 1, 1, 1]


def test_tag_rejects_iterations_out_of_window_order():
    windows = [
        {"window": 0, "start_ns": 0, "end_ns": 100, "kernel_rows": 1},
        {"window": 1, "start_ns": 1_000, "end_ns": 1_100, "kernel_rows": 1},
    ]
    parsed = {
        "iteration_details": [
            {"iteration": 9, "ranges": [{"start_ns": 1_010}]},
            {"iteration": 10, "ranges": [{"start_ns": 10}]},
        ]
    }
    with pytest.raises(ValueError, match="not in window order"):
        tag_capture_windows(parsed, windows)


# -- resume -----------------------------------------------------------------------


def test_resume_merges_copied_window_exports_without_nsight(tmp_path, monkeypatch):
    from alignment import runner

    monkeypatch.delenv("NSYS_BIN", raising=False)
    _two_windows(tmp_path)
    stem = tmp_path / "run"
    sqlite_path = runner._windowed_capture_sqlite(stem, 2, None)
    assert sqlite_path == tmp_path / "run.sqlite"
    assert len(read_capture_windows(sqlite_path)) == 2
    # A second resume reuses the merged export.
    assert runner._windowed_capture_sqlite(stem, 2, None) == sqlite_path


def test_resume_without_any_export_names_what_is_missing(tmp_path, monkeypatch):
    from alignment import runner

    monkeypatch.delenv("NSYS_BIN", raising=False)
    with pytest.raises(FileNotFoundError, match="NSYS_BIN is unset"):
        runner._windowed_capture_sqlite(tmp_path / "run", 2, None)


def test_window_count_comes_from_the_drive_summary():
    from alignment import runner

    assert runner._capture_window_count({}) is None
    assert runner._capture_window_count({"nsys_capture_windows": {"started_windows": 2}}) == 2
    with pytest.raises(RuntimeError, match="no NSYS capture window opened"):
        runner._capture_window_count({"nsys_capture_windows": {"started_windows": 0}})


def test_export_capture_requires_every_started_window(tmp_path):
    with pytest.raises(FileNotFoundError, match="capture window 0 has no report"):
        nsys_capture.export_capture(_executable(), tmp_path / "run", 1)


# -- runner wiring ----------------------------------------------------------------


def test_run_profile_opens_each_window_and_records_them(tmp_path, monkeypatch):
    """The replay outlives window 0 and ends inside window 1: both open, window 1
    closes at replay end, window 2 never opens, and the drive summary says so."""
    from types import SimpleNamespace

    from alignment import runner as alignment_runner
    from alignment.load_generator import runner as load_runner
    from alignment.load_generator.config import IndependentFrontendConfig, LoadGeneratorConfig
    from alignment.profiler.config import ProfileConfig, ServerConfig

    cfg = ProfileConfig(
        name="win", log_dir=str(tmp_path), gpu="B200",
        workload=LoadGeneratorConfig(
            frontend=IndependentFrontendConfig(path="trace.csv"),
            text_file="corpus.txt", tokenizer="tokenizer",
        ),
        server=ServerConfig(model_path="model"),
        nsys=NsysConfig(capture_windows=_windows((0, 0.05), (0.15, 5), (30, 5))),
    )
    events = []
    driver = alignment_runner.vllm_server
    monkeypatch.setattr(load_runner, "prepare_replay", lambda *_: None)
    monkeypatch.setattr(load_runner, "build_session_runner", lambda: None)
    monkeypatch.setattr(alignment_runner, "_resolve_fork_python", lambda _: "python")
    monkeypatch.setattr(alignment_runner, "_preflight_capture_environment", lambda *a, **k: None)
    monkeypatch.setattr(alignment_runner.capture_facts, "record", lambda *a: {})
    monkeypatch.setattr(alignment_runner, "_shutdown", lambda _proc, **_kwargs: None)
    monkeypatch.setattr(alignment_runner, "_finalize_profile", lambda _, **k: k["drive_summary"])
    monkeypatch.setattr(driver, "build_server_argv", lambda *a: ["python"])
    monkeypatch.setattr(driver, "build_server_env", lambda *a, **k: {})
    monkeypatch.setattr(driver, "write_launch_metadata", lambda *a: None)
    monkeypatch.setattr(driver, "wait_for_ready", lambda *a: None)
    monkeypatch.setattr(driver, "verify_server_started", lambda *a: None)
    monkeypatch.setattr(driver, "wait_for_idle", lambda *a: True)
    monkeypatch.setattr(driver, "speculative_decode_enabled", lambda _: False)
    monkeypatch.setattr(driver, "set_cuda_profile", lambda *a, active: events.append(active))
    monkeypatch.setattr(
        alignment_runner.runtime_artifacts, "prepare_python_runtime", lambda *a: None,
    )
    monkeypatch.setattr(
        alignment_runner.nsys_capture, "resolve_nsys_executable",
        lambda _: SimpleNamespace(provenance=lambda: {}),
    )
    monkeypatch.setattr(alignment_runner.nsys_capture, "build_nsys_prefix", lambda *a: [])
    monkeypatch.setattr(alignment_runner.subprocess, "Popen", lambda *a, **k: object())

    def replay(*args, measurement_ready, **kwargs):
        measurement_ready()
        assert events == [True]  # window 0 is open before any request is sent
        threading.Event().wait(0.4)
        return {}

    monkeypatch.setattr(load_runner, "run_replay", replay)
    summary = alignment_runner.run_profile(cfg)
    assert events == [True, False, True, False]
    windows = summary["nsys_capture_windows"]
    assert windows["started_windows"] == 2
    assert [w["stopped_by"] for w in windows["windows"]] == ["schedule", "replay_end", None]
    assert windows["windows"][1]["started_offset_seconds"] >= 0.15


def test_export_capture_exports_each_window_and_keeps_only_the_merge(tmp_path, monkeypatch):
    stem = tmp_path / "run"
    starts = {1: (10**18, [4, 5], 1), 2: (10**18 + 60 * 10**9, [90, 91, 92], 100)}
    for k in starts:
        Path(f"{stem}.{k}.nsys-rep").write_bytes(b"report")

    def fake_export(_executable, report):
        k = int(Path(report).name.split(".")[1])
        out = Path(report).with_suffix(".sqlite")
        _window_export(out, starts[k][0], starts[k][1], first_corr=starts[k][2])
        return out

    monkeypatch.setattr(nsys_capture, "export_sqlite", fake_export)
    merged = nsys_capture.export_capture(_executable(), stem, 2)
    assert merged == tmp_path / "run.sqlite"
    assert [w["kernel_rows"] for w in read_capture_windows(merged)] == [8, 12]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "run.1.nsys-rep", "run.2.nsys-rep", "run.sqlite",
    ]
