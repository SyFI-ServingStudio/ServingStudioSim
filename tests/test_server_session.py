"""One server, several profile passes: grouping, order, isolation and failures.

The engine is a stub that writes to the server log, so everything but the engine
and the load generator is the real capture path.
"""

import dataclasses
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from alignment import runner as alignment_runner
from alignment.load_generator import runner as load_runner
from alignment.load_generator.config import IndependentFrontendConfig, LoadGeneratorConfig
from alignment.profiler import server_session, vllm_server
from alignment.profiler.config import IdleWaitConfig, NsysConfig, ProfileConfig, ServerConfig


def _pass(root, name, kind="workload_metrics", *, server=None, **changes):
    return ProfileConfig(
        name=name,
        log_dir=str(root / name),
        gpu="B200",
        profile_kind=kind,
        workload=LoadGeneratorConfig(
            frontend=IndependentFrontendConfig(path=f"{name}.csv"),
            text_file="corpus.txt",
            tokenizer="tokenizer",
            warmup=True,
        ),
        server=ServerConfig(model_path="model", enable_server_load_tracking=True, **(server or {})),
        **changes,
    )


def _names(groups):
    return [[cfg.name for cfg in group] for group in groups]


def test_cases_share_a_server_only_when_it_is_launched_the_same_way(tmp_path):
    window = NsysConfig(capture_duration_seconds=5.0)
    longer = NsysConfig(capture_duration_seconds=90.0)
    graph = NsysConfig(cuda_graph_trace="graph")
    cfgs = [
        _pass(tmp_path, "a_nsys", "nsys", nsys=window),
        _pass(tmp_path, "a"),
        _pass(tmp_path, "b", server={"chunk_size": 4096}),
        _pass(tmp_path, "c_nsys", "nsys", nsys=longer),
        _pass(tmp_path, "c"),
        _pass(tmp_path, "d_nsys", "nsys", nsys=graph),
        _pass(tmp_path, "routing", "expert_popularity"),
        _pass(tmp_path, "other_build", engine_build="vllm-nightly"),
    ]
    assert _names(server_session.group_by_server(cfgs)) == [
        # Traces and window lengths may differ; what times the engine runs first.
        ["a", "c", "a_nsys", "c_nsys"],
        ["b"],
        ["d_nsys"],  # nsys itself is launched differently
        ["routing"],  # runs without the engine's timing instrumentation
        ["other_build"],  # the same engine from another image
    ]


def test_a_whole_process_report_and_a_multi_node_server_are_never_shared(tmp_path):
    whole = NsysConfig(capture_mode="full")
    cfgs = [
        _pass(tmp_path, "a", "nsys", nsys=whole),
        _pass(tmp_path, "b", "nsys", nsys=whole),
        _pass(tmp_path, "c", server={"nnodes": 2}),
        _pass(tmp_path, "d", server={"nnodes": 2}),
        # Nothing would show that the server drained before the next pass.
        _pass(tmp_path, "e", idle=IdleWaitConfig(enabled=False)),
        _pass(tmp_path, "f", idle=IdleWaitConfig(enabled=False)),
    ]
    assert _names(server_session.group_by_server(cfgs)) == [[name] for name in "abcdef"]


def test_a_pass_log_has_the_startup_and_its_own_span(tmp_path):
    session, target = tmp_path / "session.log", tmp_path / "pass.log"
    session.write_bytes(b"START|first pass|second:MEASURED|third")
    text = session.read_bytes()
    mark = server_session.write_pass_log(
        session,
        target,
        startup_end=6,
        start=text.index(b"second"),
        mark=text.index(b"MEASURED"),
        end=text.index(b"third"),
    )
    assert target.read_bytes() == b"START|second:MEASURED|"
    assert target.read_bytes()[mark:] == b"MEASURED|"
    with pytest.raises(ValueError, match="out of order"):
        server_session.write_pass_log(session, target, startup_end=6, start=9, mark=8, end=12)


def test_a_refused_prefix_reset_is_found_until_a_later_one_succeeds():
    refused = (
        "(EngineCore_DP1 pid=2) WARNING [block_pool.py:1] Failed to reset prefix cache "
        "because some blocks (3) are not freed yet\n"
    )
    done = "(EngineCore_DP{} pid={}) INFO [block_pool.py:2] Successfully reset prefix cache\n"
    assert vllm_server.prefix_reset_failure("") is None
    # Another rank's success does not cover for the one that refused.
    assert "blocks (3)" in vllm_server.prefix_reset_failure(refused + done.format(0, 1))
    assert vllm_server.prefix_reset_failure(refused + done.format(1, 2)) is None


class _Engine:
    """A started server: its log, its profiler and what was asked of it."""

    def __init__(self, monkeypatch, tmp_path):
        self.events = []
        self.launches = []
        self.log = None
        self.code = None
        self.refuse_reset = False
        self.replay = lambda cfg, stop: "complete"
        self.idle = lambda idle: True
        self._active = False
        self._reports = 0
        driver = vllm_server
        patch = monkeypatch.setattr
        patch(alignment_runner, "require_gpu", lambda *_: None)
        patch(load_runner, "prepare_replay", self._prepare)
        patch(load_runner, "build_session_runner", lambda: None)
        patch(load_runner, "run_replay", self._run_replay)
        patch(alignment_runner, "_resolve_fork_python", lambda _: "python")
        patch(
            alignment_runner.capture_facts,
            "record",
            lambda _cfg, _env, log_dir: (log_dir / "capture_facts.json").write_text("{}") and {},
        )
        patch(alignment_runner, "_shutdown", lambda *_a, **_k: self.events.append("shutdown"))
        patch(alignment_runner, "_spawn_server", self._spawn)
        patch(alignment_runner.time, "sleep", lambda _: None)
        patch(alignment_runner.runtime_artifacts, "prepare_python_runtime", lambda *_: None)
        patch(
            alignment_runner.nsys_capture,
            "resolve_nsys_executable",
            lambda _: SimpleNamespace(provenance=lambda: {}),
        )
        patch(alignment_runner.nsys_capture, "start_capture", lambda *_a, **_k: [])
        patch(alignment_runner.nsys_capture, "build_nsys_prefix", self._nsys_prefix)
        patch(driver, "build_server_argv", lambda *_: ["serve"])
        patch(driver, "build_server_env", lambda *_a, **_k: {})
        patch(driver, "validate_nsys_capture_environment", lambda *_a, **_k: None)
        patch(driver, "write_launch_metadata", lambda path, *_: path.write_text("{}"))
        patch(driver, "wait_for_ready", lambda *_: self.write("ready"))
        patch(driver, "verify_server_started", lambda *_: None)
        patch(driver, "wait_for_idle", lambda _url, idle, _server: self.idle(idle))
        patch(driver, "speculative_decode_enabled", lambda _: False)
        patch(driver, "set_cuda_profile", self._profile)
        patch(driver, "reset_prefix_cache", lambda _: self._reset())

    def write(self, line):
        self.log.write(line + "\n")
        self.log.flush()

    def _prepare(self, workload, log_dir):
        return SimpleNamespace(name=workload.frontend.path.removesuffix(".csv"), log_dir=log_dir)

    def _nsys_prefix(self, _executable, _nsys, _stem, *, windows):
        return ["nsys", str(windows)]

    def _spawn(self, argv, env, log_fh):
        self.log = log_fh
        self.launches.append((argv, env))
        self.nsys_tmp = env.get("TMPDIR")
        return SimpleNamespace(poll=lambda: self.code, pid=1)

    def _reset(self):
        self.events.append("reset")
        verdict = "Failed to" if self.refuse_reset else "Successfully"
        self.write(f"(EngineCore pid=1) {verdict} reset prefix cache")

    def _profile(self, _url, *, active):
        self.events.append("open" if active else "close")
        if self._active and not active:
            self._reports += 1
            raw = alignment_runner.Path(self.nsys_tmp) / f"nsys-report-{self._reports}.qdstrm"
            raw.write_text(self.current)
        self._active = active

    def _run_replay(self, _workload, prepared, *, measurement_ready, stop=None, **_):
        self.current = prepared.name
        self.write(f"warm-up of {prepared.name}")
        measurement_ready()
        self.events.append(prepared.name)
        self.write(f"requests of {prepared.name}")
        return {"replay_outcome": self.replay(prepared.name, stop)}


@pytest.fixture
def engine(monkeypatch, tmp_path):
    return _Engine(monkeypatch, tmp_path)


def _log(cfg):
    return (alignment_runner.Path(cfg.log_dir) / "vllm" / f"{cfg.name}_server.log").read_text()


def test_every_pass_on_a_server_has_its_own_evidence(tmp_path, engine):
    cfgs = [_pass(tmp_path, name) for name in ("one", "two")]
    alignment_runner.capture_profiles(cfgs)

    ((argv, env),) = engine.launches
    assert argv == ["serve"] and env["VLLM_SERVER_DEV_MODE"] == "1"
    # Reset before every pass but the first.
    assert engine.events == ["one", "reset", "two", "shutdown"]
    for position, cfg in enumerate(cfgs):
        log_dir = alignment_runner.Path(cfg.log_dir)
        log = _log(cfg)
        assert log.startswith("ready\n") and log.count("requests of") == 1
        summary = json.loads((log_dir / "vllm" / f"{cfg.name}_drive_summary.json").read_text())
        assert log[summary["measurement_log_offset"] :] == f"requests of {cfg.name}\n"
        record = json.loads((log_dir / "capture.json").read_text())
        assert record["session"] == {"position": position, "passes": ["one", "two"]}
        assert (log_dir / "capture_facts.json").is_file()
    assert not (tmp_path / "one" / "session").exists()


def test_an_nsys_server_writes_one_report_per_window_and_ends_the_replay_with_it(tmp_path, engine):
    kernels = [
        _pass(tmp_path, name, "nsys", nsys=NsysConfig(capture_duration_seconds=0.01))
        for name in ("one", "two")
    ]

    def replay(_name, stop):
        if stop is None:
            return "complete"
        assert stop.wait(10)  # the closed window ends the replay
        return "stopped"

    engine.replay = replay
    alignment_runner.capture_profiles([*kernels, _pass(tmp_path, "timed")])

    ((argv, env),) = engine.launches
    # nsys keeps its raw reports apart; the server's own TMPDIR is untouched.
    assert argv[:3] == ["nsys", "2", "--env-var=TMPDIR=/tmp"]
    assert not alignment_runner.Path(env["TMPDIR"]).exists()
    assert engine.events == [
        "timed", "reset", "open", "one", "close", "reset", "open", "two", "close", "shutdown",
    ]
    for cfg in kernels:
        report = alignment_runner.Path(cfg.log_dir) / "nsys" / f"{cfg.name}.qdstrm"
        assert report.read_text() == cfg.name


def test_a_report_nsys_still_writes_is_not_taken(tmp_path):
    raw = tmp_path / "x.qdstrm"
    with raw.open("w"):
        assert alignment_runner._is_open(raw)
    assert not alignment_runner._is_open(raw)


def test_a_failed_pass_costs_only_itself_while_the_server_lives(tmp_path, engine):
    cfgs = [_pass(tmp_path, name) for name in ("one", "two", "three")]
    stale = tmp_path / "two" / "capture.json"
    stale.parent.mkdir()
    stale.write_text("{}")

    def replay(name, _stop):
        if name == "two":
            raise RuntimeError("bad trace")
        return "complete"

    engine.replay = replay
    with pytest.raises(alignment_runner.CaptureError, match="two: RuntimeError: bad trace"):
        alignment_runner.capture_profiles(cfgs)
    assert [server_session.is_captured(tmp_path / cfg.name) for cfg in cfgs] == [True, False, True]
    assert (tmp_path / "one" / "session" / "server.log").is_file()  # kept to look into
    # Nor can the older files in its directory be finished in its place.
    with pytest.raises(RuntimeError, match="did not complete.*capture it again"):
        alignment_runner.finalize_profile(cfgs[1])


def test_no_window_opens_while_an_earlier_one_owes_its_report(tmp_path, engine):
    cfgs = [_pass(tmp_path, "timed")]
    cfgs += [_pass(tmp_path, name, "nsys") for name in ("one", "two")]

    def replay(name, _stop):
        if name == "one":
            raise RuntimeError("bad trace")
        return "complete"

    engine.replay = replay
    with pytest.raises(alignment_runner.CaptureError, match="two: not run .*report of one"):
        alignment_runner.capture_profiles(cfgs)
    assert engine.events.count("open") == 1
    assert [server_session.is_captured(tmp_path / cfg.name) for cfg in cfgs] == [True, False, False]


@pytest.mark.parametrize("idle", [False, None], ids=["busy", "cannot_tell"])
def test_a_server_not_seen_to_drain_runs_no_further_pass(tmp_path, engine, idle):
    cfgs = [_pass(tmp_path, name) for name in ("one", "two")]
    engine.idle = lambda _: idle if "one" in engine.events else True
    with pytest.raises(alignment_runner.CaptureError, match="two: not run"):
        alignment_runner.capture_profiles(cfgs)
    # Every request of a complete replay was answered, so only a busy server spoils it.
    assert server_session.is_captured(tmp_path / "one") is (idle is None)
    assert "two" not in engine.events


def test_a_last_pass_is_captured_only_drained_and_alive_by_its_own_idle_wait(tmp_path, engine):
    waits = []
    engine.idle = lambda idle: waits.append(idle.timeout) or True
    slow = dataclasses.replace(_pass(tmp_path, "slow"), idle=IdleWaitConfig(timeout=7.0))
    alignment_runner.capture_profiles([_pass(tmp_path, "one"), slow])
    assert waits[-2:] == [7.0, 7.0]

    def dies(_name, _stop):
        engine.code = -9
        return "complete"

    engine.replay = dies
    with pytest.raises(alignment_runner.CaptureError, match="failed after the replay: .*code -9"):
        alignment_runner.capture_profiles([_pass(tmp_path, "last")])
    assert not server_session.is_captured(tmp_path / "last")


def test_a_dead_server_ends_the_session(tmp_path, engine):
    cfgs = [_pass(tmp_path, name) for name in ("one", "two", "three")]

    def replay(name, _stop):
        if name == "two":
            engine.code = -9
            raise RuntimeError("connection refused")
        return "complete"

    engine.replay = replay
    with pytest.raises(alignment_runner.CaptureError, match="three: not run .*code -9"):
        alignment_runner.capture_profiles(cfgs)
    assert [server_session.is_captured(tmp_path / cfg.name) for cfg in cfgs] == [True, False, False]


def test_a_pass_never_starts_on_the_previous_ones_prefix_cache(tmp_path, engine):
    engine.refuse_reset = True
    with pytest.raises(alignment_runner.CaptureError, match="two: .*kept its prefix cache"):
        alignment_runner.capture_profiles([_pass(tmp_path, "one"), _pass(tmp_path, "two")])
    assert "two" not in engine.events


def test_passes_of_different_servers_are_refused_before_anything_starts(tmp_path, engine):
    other = _pass(tmp_path, "two", server={"chunk_size": 99})
    with pytest.raises(ValueError, match="different servers: one; two"):
        alignment_runner.capture_profiles([_pass(tmp_path, "one"), other])
    assert engine.launches == []


@pytest.mark.parametrize("sleeps", [True, False], ids=["running", "already_done"])
def test_stop_ends_a_running_replay_and_never_relabels_a_finished_one(
    tmp_path, monkeypatch, sleeps
):
    config = dataclasses.replace(_pass(tmp_path, "x").workload)
    prepared = load_runner.PreparedReplay(
        tmp_path / "trace.csv", tmp_path / "corpus.txt", "tokenizer",
        tmp_path / "replay.jsonl", tmp_path / "summary.json",
    )
    program = (
        "import time\nprint('REQ_FRONTEND_MEASUREMENT_READY_V1', flush=True)\ninput()\n"
        + ("time.sleep(60)\n" if sleeps else "")
    )
    popen = subprocess.Popen
    monkeypatch.setattr(
        load_runner.subprocess, "Popen",
        lambda argv, **kwargs: popen([sys.executable, "-c", program], **kwargs),
    )
    stop = threading.Event()
    started = time.monotonic()
    result = load_runner.run_replay(
        config, prepared, base_url="http://localhost:1", model="m",
        measurement_ready=stop.set if sleeps else lambda: None, stop=stop,
    )
    assert result["replay_outcome"] == ("stopped" if sleeps else "complete")
    assert time.monotonic() - started < 30


def test_a_numbered_excerpt_counts_from_the_first_measured_iteration(tmp_path):
    metrics = tmp_path / "metrics.jsonl"
    rows = [(1, 7), (0, None), (0, 512), (0, 513)]
    metrics.write_text(
        "".join(json.dumps({"dp_rank": r, "iteration_index": i}) + "\n" for r, i in rows)
    )
    nsys = NsysConfig(analyze_iteration_start=0, analyze_iteration_end=239)
    cfg = _pass(tmp_path, "x", "nsys", nsys=nsys)
    window = alignment_runner._analysis_window
    assert window(cfg, metrics, {0: 0, 1: 1}, measured_from_mark=True) == (512, 751, 0)
    assert window(cfg, metrics, {4: 1, 5: 0}, measured_from_mark=True) == (7, 246, 1)
    assert window(cfg, metrics, {}, measured_from_mark=False) == (0, 239, None)
    whole = _pass(tmp_path, "x", "nsys")
    assert window(whole, metrics, {}, measured_from_mark=True) == (None, None, None)


def _sglang_config(tmp_path, build, **server):
    return ProfileConfig(
        name="x",
        gpu="nvidia_b200",
        log_dir=str(tmp_path),
        engine="sglang",
        engine_build=build,
        profile_kind="nsys",
        workload=LoadGeneratorConfig(
            frontend=IndependentFrontendConfig(path="x.csv"), text_file="t", tokenizer="t"
        ),
        server=ServerConfig(model_path="m", **server),
    )


def test_sglang_control_requests_carry_the_key_their_server_was_given(tmp_path):
    """A build that guards /start_profile answers 403 without the same key on both sides."""
    import http.server
    import stat
    import threading

    import yaml

    from alignment.profiler import sglang_server

    flag, path = sglang_server.cuda_profiler_server_args(_sglang_config(tmp_path, "sglang-hy41"))
    assert flag == "--config"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    (key,) = yaml.safe_load(Path(path).read_text()).values()
    accepted = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            ok = self.headers.get("Authorization") == f"Bearer {key}"
            accepted.append((self.path, ok))
            self.send_response(200 if ok else 403)
            self.end_headers()

        def log_message(self, *_args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        sglang_server.reset_prefix_cache(url)
        sglang_server.set_cuda_profile(url, active=True)
        sglang_server.set_cuda_profile(url, active=False)
    finally:
        server.shutdown()
        server.server_close()
    assert accepted == [("/flush_cache", True), ("/start_profile", True), ("/stop_profile", True)]


def test_only_the_sglang_build_that_guards_its_profiler_gets_a_key(tmp_path):
    from alignment.credentials import is_credential_name
    from alignment.profiler import sglang_server

    assert sglang_server.cuda_profiler_server_args(_sglang_config(tmp_path, "")) == []
    guarded = _sglang_config(tmp_path, "sglang-hy41", extra_args=["--config=mine.yaml"])
    with pytest.raises(ValueError, match="--config"):
        sglang_server.cuda_profiler_server_args(guarded)
    # nsys writes the server's environment into its report.
    env = sglang_server.build_server_env(str(tmp_path / "venv/bin/python"), "0")
    assert not [name for name in env if is_credential_name(name)]


def test_a_server_does_not_get_the_key_of_the_one_before_it(tmp_path, monkeypatch):
    """A launch without an nsys pass asks for no profiler, and still resets the prefix cache."""
    from alignment.profiler import sglang_server

    patch = monkeypatch.setattr
    patch(alignment_runner, "_resolve_fork_python", lambda _: str(tmp_path / "venv/bin/python"))
    patch(alignment_runner.runtime_artifacts, "prepare_python_runtime", lambda *_: None)
    patch(sglang_server, "validate_nsys_capture_environment", lambda *_a, **_k: None)
    guarded = _sglang_config(tmp_path, "sglang-hy41")
    nsys = NsysConfig(capture_mode="cuda_profiler_api")
    launch = alignment_runner._server_launch
    assert "--config" in launch([dataclasses.replace(guarded, nsys=nsys)])[2]
    assert sglang_server._admin_headers()
    plain = dataclasses.replace(_sglang_config(tmp_path, ""), profile_kind="workload_metrics")
    assert "--config" not in launch([plain, plain])[2]
    assert sglang_server._admin_headers() == {}
