"""`--remote` building blocks that need no remote: source identity, job scripts,
status parsing, ssh arguments, and the node-side job runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest

from launcher.remote import launch, node, source
from launcher.remote.config import Remote, Slurm, Ssh
from launcher.remote.transport import Transport


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    frontend = repo / source.REQ_FRONTEND
    frontend.mkdir(parents=True)
    _git(repo.parent, "init", "-q", repo.name)
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    (repo / ".gitignore").write_text("logs/\ntrace/big.csv\nCargo.lock\n")
    (repo / "Cargo.lock").write_text("# lock\n")
    (repo / "a.py").write_text("A = 1\n")
    (repo / "trace").mkdir()
    (repo / "trace" / "big.csv").write_text("x\n")
    (repo / "logs").mkdir()
    (repo / "logs" / "run.txt").write_text("out\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    _git(frontend, "init", "-q")
    (frontend / "Cargo.toml").write_text("[package]\n")
    return repo


def test_the_shipped_tree_has_code_req_frontend_and_trace_data_but_not_logs(repo):
    (repo / "new.py").write_text("B = 2\n")
    files = source.shipped_files(repo)
    assert "a.py" in files and "new.py" in files and ".gitignore" in files
    assert f"{source.REQ_FRONTEND}/Cargo.toml" in files
    assert "trace/big.csv" in files and "Cargo.lock" in files
    assert not any(name.startswith("logs/") for name in files)


def test_the_version_follows_content_and_commit(repo):
    files = source.shipped_files(repo)
    first = source.tree_version(repo, files, "h1")
    assert source.tree_version(repo, files, "h1") == first
    assert source.tree_version(repo, files, "h2") != first
    (repo / "a.py").write_text("A = 2\n")
    assert source.tree_version(repo, files, "h1") != first


def test_trace_data_is_versioned_by_size_and_mtime_not_content(repo):
    files = source.shipped_files(repo)
    trace = repo / "trace" / "big.csv"
    first = source.tree_version(repo, files, "h1")
    stat = trace.stat()
    # Same size, mtime put back: the content is not read.
    trace.write_text("y\n")
    os.utime(trace, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert source.tree_version(repo, files, "h1") == first
    # A regenerated trace has a new mtime.
    os.utime(trace, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert source.tree_version(repo, files, "h1") != first


def test_the_venv_key_ignores_code_and_follows_the_lock(repo):
    (repo / "uv.lock").write_text("v1\n")
    key = source.venv_key(repo, source.CPU_GROUPS)
    (repo / "a.py").write_text("A = 3\n")
    assert source.venv_key(repo, source.CPU_GROUPS) == key
    assert source.venv_key(repo, ("launcher",)) != key
    (repo / "uv.lock").write_text("v2\n")
    assert source.venv_key(repo, source.CPU_GROUPS) != key


def test_a_missing_req_frontend_checkout_is_named(repo):
    (repo / source.REQ_FRONTEND / "Cargo.toml").unlink()
    with pytest.raises(source.SourceError, match="git submodule update --init"):
        source.shipped_files(repo)


def _remote(**fields) -> Remote:
    defaults = dict(name="r", workdir=PurePosixPath("/w"), ssh=None, slurm=None, files="rsync")
    return Remote(**{**defaults, **fields})


def test_ssh_never_prompts_and_pins_host_keys_beside_remote_yaml(tmp_path):
    (tmp_path / ".remote").mkdir()
    (tmp_path / ".remote" / "known_hosts").write_text("")
    transport = Transport(
        _remote(ssh=Ssh("me@h", port=2222, identity_file="/k"), config_dir=tmp_path)
    )
    argv = transport.command_argv("echo 'hi there'")
    assert argv[:3] == ["ssh", "-o", "BatchMode=yes"]
    assert f"UserKnownHostsFile={tmp_path}/.remote/known_hosts" in argv
    assert "StrictHostKeyChecking=yes" in argv
    assert argv[argv.index("-p") + 1] == "2222" and argv[argv.index("-i") + 1] == "/k"
    assert argv[-2:] == ["me@h", "bash -lc 'echo '\"'\"'hi there'\"'\"''"]
    assert transport.remote_spec("/w/x", directory=True) == "me@h:/w/x/"
    assert Transport(_remote()).command_argv("true") == ["bash", "-lc", "true"]


def test_the_ssh_control_socket_fits_a_deep_tmpdir_or_is_named(monkeypatch):
    import tempfile

    from launcher.remote.transport import CONTROL_PATH_LIMIT, TransportError

    # As deep as an agent turn's task directory: ssh's own %C would not fit.
    deep = "/" + "d" * (CONTROL_PATH_LIMIT - len("/vssh-") - 16 - 1)
    monkeypatch.setattr(tempfile, "tempdir", deep)
    transport = Transport(_remote(ssh=Ssh("me@h")))
    control = transport.control_path()
    assert str(control.parent) == deep and len(str(control)) <= CONTROL_PATH_LIMIT
    assert f"ControlPath={control}" in transport.ssh_argv()
    assert Transport(_remote(ssh=Ssh("me@other"))).control_path() != control

    monkeypatch.setattr(tempfile, "tempdir", deep + "e")
    with pytest.raises(TransportError, match="point TMPDIR at a shorter directory"):
        transport.ssh_argv()


def test_the_sbatch_script_clears_the_managed_context_and_states_a_time_limit():
    script = launch.sbatch_script(
        Slurm(time="01:00:00", partition="cpu", cpus_per_task=8, extra=("--qos=low",)),
        name="vibesim-j",
        jobdir=PurePosixPath("/w/jobs/j"),
        cwd=PurePosixPath("/w/src/v"),
        command="python -m launcher.remote.node run-job /w/jobs/j",
    )
    assert "#SBATCH --time=01:00:00" in script
    assert "#SBATCH --partition=cpu" in script and "#SBATCH --cpus-per-task=8" in script
    assert "#SBATCH --qos=low" in script and "#SBATCH --chdir=/w/src/v" in script
    unset = script.index("unset VIBESIM_MANAGED_JOB_CONTEXT VIBESIM_MANAGED_RUN_CONTEXT")
    assert unset < script.index("exec python -m launcher.remote.node")
    assert "--gres" not in script


def test_a_gpu_job_asks_slurm_for_its_cards():
    script = launch.sbatch_script(
        Slurm(time="01:00:00", gpus=2),
        name="vibesim-j",
        jobdir=PurePosixPath("/w/jobs/j"),
        cwd=PurePosixPath("/w/src/v"),
        command="true",
    )
    assert "#SBATCH --gres=gpu:2" in script


def test_status_reports_the_next_log_offset_in_bytes():
    running = launch.parse_status("alive=1\ndetail=RUNNING\nsize=10\n---\n0123456789", 0)
    assert (running.exit_code, running.lost, running.log_size, running.log_total) == (
        None,
        False,
        10,
        10,
    )
    assert running.log_chunk == "0123456789" and running.detail == "RUNNING"
    done = launch.parse_status("exit=3\nsize=10\n---\n", 10)
    assert (done.exit_code, done.lost, done.log_size) == (3, False, 10)
    lost = launch.parse_status("alive=0\nsize=0\n---\n", 0)
    assert lost.lost and lost.exit_code is None
    big = launch.parse_status(f"alive=1\nsize={launch.LOG_CHUNK_BYTES * 3}\n---\nx", 5)
    assert big.log_size == 5 + launch.LOG_CHUNK_BYTES


def test_a_direct_submit_returns_while_the_job_still_runs(tmp_path):
    import time

    jobdir = PurePosixPath(tmp_path / "jobs" / "j")
    fake_python = tmp_path / "python"
    fake_python.write_text(
        '#!/bin/bash\nj="${@: -1}"; echo $$ > "$j/pid"; '
        "trap 'echo 143 > \"$j/exit_code\"; exit 143' TERM; sleep 30 & wait\n"
    )
    fake_python.chmod(0o755)
    transport = Transport(_remote())
    began = time.monotonic()
    submitted = launch.submit(
        transport,
        _remote(),
        job_id="j",
        jobdir=jobdir,
        cwd=PurePosixPath(tmp_path),
        remote_python=PurePosixPath(fake_python),
    )
    assert time.monotonic() - began < 10
    for _ in range(100):
        if (tmp_path / "jobs" / "j" / "pid").is_file():
            break
        time.sleep(0.05)
    assert launch.poll(transport, submitted, 0).exit_code is None
    launch.cancel(transport, submitted)
    for _ in range(100):
        status = launch.poll(transport, submitted, 0)
        if status.exit_code is not None:
            break
        time.sleep(0.05)
    assert status.exit_code == 143


def test_a_direct_job_runs_detached_and_is_polled_to_its_exit(tmp_path, monkeypatch):
    jobdir = PurePosixPath(tmp_path / "jobs" / "j")
    fake_python = tmp_path / "python"
    # Stands in for `python -m launcher.remote.node run-job JOBDIR`.
    fake_python.write_text(
        '#!/bin/bash\nj="${@: -1}"; echo $$ > "$j/pid"; echo hello > "$j/stdout.log"; '
        'echo 4 > "$j/exit_code"\n'
    )
    fake_python.chmod(0o755)
    transport = Transport(_remote())
    submitted = launch.submit(
        transport,
        _remote(),
        job_id="j",
        jobdir=jobdir,
        cwd=PurePosixPath(tmp_path),
        remote_python=PurePosixPath(fake_python),
    )
    assert not submitted.slurm and submitted.handle.isdigit()
    for _ in range(100):
        status = launch.poll(transport, submitted, 0)
        if status.exit_code is not None:
            break
        import time

        time.sleep(0.05)
    assert status.exit_code == 4 and status.log_chunk == "hello\n"


def test_run_job_isolates_the_database_and_drops_the_managed_context(tmp_path, monkeypatch):
    src = tmp_path / "src"
    (src / "profiling" / "profile_db").mkdir(parents=True)
    (src / "profiling" / "profile_db" / "single_gemm.db").write_bytes(b"db")
    (src / ".venv" / "bin").mkdir(parents=True)
    # A fake interpreter that records the environment the job sees.
    (src / ".venv" / "bin" / "python").write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "keys = ('TMPDIR', 'VIBESIM_BIN_DIR', 'VIBESIM_PROFILE_DB', "
        "'VIBESIM_MANAGED_JOB_CONTEXT', 'HF_HOME', 'UV_NO_SYNC')\n"
        "print(json.dumps({'argv': sys.argv[1:], **{k: os.environ.get(k) for k in keys}}))\n"
        "db = os.path.join(os.environ['VIBESIM_PROFILE_DB'], 'single_gemm.db')\n"
        "print(open(db, 'rb').read().decode())\n"
        "sys.exit(5)\n"
    )
    (src / ".venv" / "bin" / "python").chmod(0o755)
    jobdir = tmp_path / "jobs" / "j"
    jobdir.mkdir(parents=True)
    job = {
        "job_id": "j",
        "src": str(src),
        "argv": ["p.yaml", "--no-gpu"],
        "env": {"HF_HOME": "/hf"},
        "node_local": str(tmp_path / "local"),
        "bin_dir": "/w/bin/h",
    }
    (jobdir / "job.json").write_text(json.dumps(job))
    monkeypatch.setenv("VIBESIM_MANAGED_JOB_CONTEXT", "/secret")

    assert node.run_job(jobdir) == 5

    first, second = (jobdir / "stdout.log").read_text().splitlines()
    seen = json.loads(first)
    scratch = tmp_path / "local" / "vibesim-job-j"
    assert seen["argv"] == ["-m", "launcher", "p.yaml", "--no-gpu"]
    assert seen["VIBESIM_PROFILE_DB"] == str(scratch / "profile_db") and second == "db"
    assert seen["TMPDIR"] == str(scratch / "tmp") and seen["VIBESIM_BIN_DIR"] == "/w/bin/h"
    assert seen["VIBESIM_MANAGED_JOB_CONTEXT"] is None and seen["HF_HOME"] == "/hf"
    assert seen["UV_NO_SYNC"] == "1"
    assert (jobdir / "exit_code").read_text() == "5\n"
    assert not scratch.exists()


def test_a_job_with_its_own_venv_runs_and_keeps_its_database(tmp_path):
    src = tmp_path / "src"
    (src / "profiling" / "profile_db").mkdir(parents=True)
    (src / "profiling" / "profile_db" / "single_gemm.db").write_bytes(b"db")
    venv = tmp_path / "venvs" / "gpu"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text(
        f"#!{sys.executable}\n"
        "import json, os\n"
        "keys = ('VIRTUAL_ENV', 'UV_PROJECT_ENVIRONMENT')\n"
        "print(json.dumps({k: os.environ.get(k) for k in keys}))\n"
        "db = os.path.join(os.environ['VIBESIM_PROFILE_DB'], 'single_gemm.db')\n"
        "open(db, 'ab').write(b'+row')\n"
    )
    (venv / "bin" / "python").chmod(0o755)
    jobdir = tmp_path / "jobs" / "j"
    jobdir.mkdir(parents=True)
    job = {
        "job_id": "j",
        "src": str(src),
        "venv": str(venv),
        "argv": ["kernel-profile", "run"],
        "node_local": str(tmp_path / "local"),
        "bin_dir": "/w/bin/h",
        "keep_db": True,
    }
    (jobdir / "job.json").write_text(json.dumps(job))

    assert node.run_job(jobdir) == 0

    seen = json.loads((jobdir / "stdout.log").read_text())
    assert seen == {"VIRTUAL_ENV": str(venv), "UV_PROJECT_ENVIRONMENT": str(venv)}
    assert (jobdir / "profile_db" / "single_gemm.db").read_bytes() == b"db+row"


def test_prune_keeps_recent_and_busy_versions_and_their_binaries(tmp_path):
    import os
    import time

    for index, version in enumerate(("old", "busy", "mid", "new")):
        src = tmp_path / "src" / version
        src.mkdir(parents=True)
        (tmp_path / "bin" / version).mkdir(parents=True)
        (src / "bin").symlink_to(tmp_path / "bin" / version)
        marker = src / node.SHIPPED_MARKER
        marker.touch()
        os.utime(marker, (time.time() + index, time.time() + index))
    job = tmp_path / "jobs" / "j"
    job.mkdir(parents=True)
    (job / "job.json").write_text(json.dumps({"version": "busy"}))

    # The caller's own version is kept however old: it is about to run.
    node.prune(tmp_path, keep=2, protect="old", node_local=tmp_path / "node")
    assert sorted(p.name for p in (tmp_path / "src").iterdir()) == [
        "busy",
        "mid",
        "new",
        "old",
    ]

    node.prune(tmp_path, keep=2, protect="new", node_local=tmp_path / "node")
    assert sorted(p.name for p in (tmp_path / "src").iterdir()) == ["busy", "mid", "new"]
    assert sorted(p.name for p in (tmp_path / "bin").iterdir()) == ["busy", "mid", "new"]


def _copy_db_with_new_gemm_row(source_db: Path, target: Path, *, time_ms: float) -> None:
    """A copy of the profile DB directory ``source_db`` with one more single_gemm row."""
    import shutil
    import sqlite3
    from contextlib import closing

    from profiling.db import layout

    shutil.copytree(source_db, target)
    with closing(sqlite3.connect(layout.kind_file(target, "single_gemm"))) as conn, conn:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(single_gemm)")]
        row = dict(
            zip(columns, conn.execute("SELECT * FROM single_gemm LIMIT 1").fetchone(), strict=True)
        )
        row.pop("id")
        row["m"], row["args_hash"], row["time_ms"] = 999_983, "remote-merge-test", time_ms
        conn.execute(
            f"INSERT INTO single_gemm ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
            list(row.values()),
        )


def _snapshot(root: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(root.iterdir())}


def test_a_remote_jobs_rows_merge_into_the_local_database(tmp_path, monkeypatch):
    import shutil

    from launcher.remote import run
    from profiling.db import layout

    # Three kinds of the repository's DB: the merge works kind by kind, and all of them take minutes
    # of copying and merging on a busy host.
    repo_db = tmp_path / "repo_db"
    repo_db.mkdir()
    for kind in ("single_gemm", "rms_norm", "elementwise"):
        shutil.copy(layout.kind_file(source.REPO_ROOT / "profiling" / "profile_db", kind), repo_db)
    local = tmp_path / "profile_db"
    shutil.copytree(repo_db, local)
    local.chmod(0o775)
    job_db = tmp_path / "job_db"
    _copy_db_with_new_gemm_row(repo_db, job_db, time_ms=1.0)
    monkeypatch.setenv("VIBESIM_PROFILE_DB", str(local))
    monkeypatch.setattr(run, "REPO_ROOT", tmp_path)

    message = run._merge_profile_db(job_db, tmp_path / "report.json")

    assert message.startswith("1 new row(s) merged")
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(layout.kind_file(local, "single_gemm"))) as conn:
        assert conn.execute("SELECT time_ms FROM single_gemm WHERE m = 999983").fetchall() == [
            (1.0,)
        ]
    # Every kind the checkout had is still there, and the directory keeps its mode.
    assert sorted(p.name for p in local.iterdir()) == sorted(p.name for p in repo_db.iterdir())
    assert local.stat().st_mode & 0o777 == 0o775

    # The same key with another value is a conflict: nothing changes here.
    before = _snapshot(local)
    conflicting = tmp_path / "conflict_db"
    _copy_db_with_new_gemm_row(repo_db, conflicting, time_ms=2.0)
    with pytest.raises(run.RemoteRunError, match="conflict"):
        run._merge_profile_db(conflicting, tmp_path / "report2.json")
    assert _snapshot(local) == before


def test_an_in_image_remote_runs_on_the_images_interpreter_only_if_it_is_the_image(
    tmp_path, monkeypatch
):
    import types

    import profiling.exec.env as profile_env
    from launcher.remote.run import RemoteRunError, Session

    manifest = tmp_path / "manifest.json"
    monkeypatch.setattr(profile_env, "IMAGE_MANIFEST", manifest)
    session = Session(_remote(workdir=PurePosixPath(tmp_path / "w"), profile_runtime="in-image"))
    session.source = types.SimpleNamespace(version="v1")
    (tmp_path / "w" / "src" / "v1").mkdir(parents=True)
    tag = "vibesim-profiler-vllm:abc123"
    with pytest.raises(RemoteRunError, match="no profiler image manifest"):
        session.prepare_image_job("vllm_env", tag)

    manifest.write_text(
        json.dumps({"inputs": "abc123", "envs": ["vllm_env"], "python": "/opt/v/.venv/bin/python"})
    )
    with pytest.raises(RemoteRunError, match="serves \\['vllm_env'\\]"):
        session.prepare_image_job("default_env", tag)
    with pytest.raises(RemoteRunError, match="with inputs abc123"):
        session.prepare_image_job("vllm_env", "vibesim-profiler-vllm:newer")
    assert session.image_python is None

    assert session.prepare_image_job("vllm_env", tag) == "abc123"
    # The job runs on the image's interpreter as it is; nothing is linked as a venv.
    assert session.image_python == PurePosixPath("/opt/v/.venv/bin/python")
    assert not (tmp_path / "w" / "src" / "v1" / ".venv").exists()


def test_an_in_image_remote_runs_gpu_work_only(monkeypatch, capsys):
    import dataclasses

    from launcher.cli import GlobalOptions
    from launcher.remote import run as remote_run

    pod = dataclasses.replace(_remote(), profile_runtime="in-image")
    monkeypatch.setattr(remote_run, "_require_repo_cwd", lambda: None)
    monkeypatch.setattr(remote_run, "load_remote", lambda name, sets: pod)
    assert remote_run.run(None, ["presets/x.yaml"], GlobalOptions(remote="r")) == 2
    assert "runs only GPU work" in capsys.readouterr().err


def test_a_forwarding_call_opens_its_own_connection():
    transport = Transport(_remote(ssh=Ssh("me@h", port=2222)))
    argv = transport.forward_argv("docker pull x", remote_port=40001, local_port=5001)
    assert "ControlPath=none" in argv and not any(a.startswith("ControlMaster") for a in argv)
    assert argv[argv.index("-R") + 1] == "127.0.0.1:40001:127.0.0.1:5001"
    assert "ExitOnForwardFailure=yes" in argv
    assert argv[-2:] == ["me@h", "bash -lc 'docker pull x'"]


def test_a_wait_survives_a_dropped_poll_but_not_a_lost_remote(monkeypatch):
    from launcher.remote import run as remote_run
    from launcher.remote.transport import TransportError

    session = remote_run.Session(_remote())
    submitted = launch.Submitted(jobdir=PurePosixPath("/w/jobs/j"), handle="1", slurm=False)
    monkeypatch.setattr(remote_run.time, "sleep", lambda _s: None)
    answers = iter([TransportError("ssh: timeout"), launch.Status(0, False, 0, 0, "")])

    def poll(_transport, _submitted, _offset):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(remote_run.launch, "poll", poll)
    assert session._wait(submitted, "j").exit_code == 0

    def unreachable(_transport, _submitted, _offset):
        raise TransportError("ssh: no route to host")

    monkeypatch.setattr(remote_run.launch, "poll", unreachable)
    monkeypatch.setattr(remote_run, "UNREACHABLE_SECONDS", 0.0)
    with pytest.raises(remote_run.RemoteRunError, match="lost contact .* may still be running"):
        session._wait(submitted, "j")


def test_a_run_that_stops_early_leaves_no_managed_job_running(monkeypatch, capsys):
    from launcher.cli import GlobalOptions
    from launcher.remote import run as remote_run

    class Job:
        def __init__(self):
            self.statuses = []

        def report(self, status, **_kwargs):
            self.statuses.append(status)

    finished, stopped = Job(), Job()

    def command(session, _argv):
        session.report(session.track(finished), "ready")
        session.report(session.track(stopped), "running")
        session.track(None)
        raise remote_run.RemoteRunError("the copy back failed")

    monkeypatch.setattr(remote_run, "_require_repo_cwd", lambda: None)
    monkeypatch.setattr(remote_run, "load_remote", lambda name, sets: _remote())
    monkeypatch.setitem(remote_run.COMMANDS, None, command)
    assert remote_run.run(None, [], GlobalOptions(remote="r")) == 2
    assert finished.statuses == ["ready"]
    assert stopped.statuses == ["running", "failed"]
    assert "the copy back failed" in capsys.readouterr().err


def test_a_job_database_that_does_not_come_back_is_reported_and_cleaned_up(tmp_path, monkeypatch):
    from launcher.remote import run as remote_run
    from launcher.remote.transport import TransportError

    held = tmp_path / "held"
    monkeypatch.setattr(remote_run.tempfile, "mkdtemp", lambda **_kw: str(held.mkdir() or held))
    session = remote_run.Session(_remote())

    def missing(_job_id, _name, _local):
        raise TransportError("rsync: No such file or directory")

    monkeypatch.setattr(session, "fetch_job_directory", missing)
    message, merged = remote_run._fold_job_db(session, "j", tmp_path)
    assert not merged and "not copied back" in message
    assert not held.exists()

    # A conflict keeps the job's DB where the message says it is.
    def conflict(_job_db, _report):
        raise remote_run.RemoteRunError(f"conflict; the job's DB is kept at {held}")

    monkeypatch.setattr(session, "fetch_job_directory", lambda *_a: None)
    monkeypatch.setattr(remote_run, "_merge_profile_db", conflict)
    message, merged = remote_run._fold_job_db(session, "j", tmp_path)
    assert not merged and "conflict" in message
    assert held.exists()


def test_only_the_scripts_own_output_is_parsed_after_a_chatty_login(tmp_path, monkeypatch):
    # An HPC profile that prints on login must not corrupt a pid or a path.
    (tmp_path / ".bash_profile").write_text("echo 'Loading modules...'\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    transport = Transport(_remote())
    assert transport.run("echo 4242").stdout == "4242\n"
    assert transport.read_text(PurePosixPath(tmp_path / ".bash_profile")).startswith("echo")


def test_a_stop_before_the_job_starts_still_records_an_exit_code(tmp_path, monkeypatch):
    import os
    import signal

    src = tmp_path / "src"
    (src / "profiling" / "profile_db").mkdir(parents=True)
    (src / "profiling" / "profile_db" / "single_gemm.db").write_bytes(b"db")
    jobdir = tmp_path / "job"
    jobdir.mkdir()
    job = {"job_id": "j", "src": str(src), "argv": [], "env": {}, "venv": sys.prefix}
    job.update(node_local=str(tmp_path / "node"), bin_dir="")
    (jobdir / "job.json").write_text(json.dumps(job))
    copy = node.shutil.copytree

    def copy_then_stopped(source, destination, **kwargs):
        copy(source, destination, **kwargs)
        os.kill(os.getpid(), signal.SIGTERM)  # `scancel` while the DB is copied

    monkeypatch.setattr(node.shutil, "copytree", copy_then_stopped)
    previous = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        assert node.run_job(jobdir) == 128 + signal.SIGTERM
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    assert (jobdir / "exit_code").read_text() == f"{128 + signal.SIGTERM}\n"
    assert not (tmp_path / "node" / "vibesim-job-j").exists()


@pytest.mark.parametrize(
    ("local", "remote", "zstd"),
    [("3.2.7", "3.4.1", True), ("3.2.7", "3.1.3", False), ("3.1.3", "3.2.7", False)],
)
def test_rsync_compresses_with_zstd_only_when_both_ends_take_it(monkeypatch, local, remote, zstd):
    from launcher.remote import transport as transport_module

    transport = Transport(_remote(ssh=Ssh(f"me@zstd-{local}-{remote}")))
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        asks_version = argv[:2] == ["rsync", "--version"]
        out = f"rsync  version {local}  protocol version 31\n" if asks_version else ""
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    monkeypatch.setattr(transport_module.subprocess, "run", fake_run)
    monkeypatch.setattr(
        Transport,
        "run",
        lambda self, script, **kwargs: subprocess.CompletedProcess(
            script, 0, stdout=f"rsync  version v{remote}  protocol version 31\n", stderr=""
        ),
    )
    transport.rsync("a/", transport.remote_spec("/w/a", directory=True))
    transport.rsync("b/", transport.remote_spec("/w/b", directory=True))
    copies = [argv for argv in calls if "-a" in argv]
    assert len(copies) == 2
    assert all(("--compress-choice=zstd" in argv) == zstd for argv in copies)
    # The versions are asked once per connection.
    assert sum(argv[:2] == ["rsync", "--version"] for argv in calls) == 1


def test_rsync_version_reads_the_first_line():
    from launcher.remote.transport import rsync_version

    assert rsync_version("rsync  version 3.2.7  protocol version 31\n") == (3, 2)
    assert rsync_version("rsync  version v3.4.1  protocol version 32\n") == (3, 4)
    assert rsync_version("bash: rsync: command not found\n") is None
