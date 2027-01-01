"""Build and invoke req-frontend's typed trace frontend for a profiling run."""

from __future__ import annotations

import contextlib
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .config import LoadGeneratorConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
REQ_FRONTEND_ROOT = Path(__file__).resolve().parent / "req-frontend"
REPLAY_MANIFEST = REQ_FRONTEND_ROOT / "Cargo.toml"
SESSION_RUNNER = REQ_FRONTEND_ROOT / "target" / "release" / "session_runner"
# In an engine image the binary sits at the image's own path
# (`reference_engines/*/Dockerfile`), wherever the running code was mounted from:
# a remote job runs its shipped tree, not the image's /opt/vibesim copy.
IMAGE_SESSION_RUNNER = Path(
    "/opt/vibesim/alignment/load_generator/req-frontend/target/release/session_runner"
)
# Draws or materializes a canonical trace (`tracegen describe` lists its knobs).
TRACEGEN = REQ_FRONTEND_ROOT / "target" / "release" / "tracegen"


@dataclass(frozen=True)
class PreparedReplay:
    """Resolved req-frontend invocation inputs prepared before vLLM starts."""

    trace_path: Path
    text_file: Path
    tokenizer: str
    log_path: Path
    summary_path: Path


def _repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def build_session_runner() -> Path:
    """Build req-frontend before starting vLLM so compilation is outside nsys.

    In an engine image the binary was built at the gitlink when the image was
    (`reference_engines/*/Dockerfile`), and nothing is built at run time.
    """
    from ..image_runtime import in_image

    if in_image():
        if not IMAGE_SESSION_RUNNER.is_file():
            raise FileNotFoundError(
                f"the image carries no req-frontend binary at {IMAGE_SESSION_RUNNER}"
            )
        return IMAGE_SESSION_RUNNER
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--manifest-path",
            str(REPLAY_MANIFEST),
            "--bin",
            "session_runner",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return SESSION_RUNNER


def prepare_replay(config: LoadGeneratorConfig, log_dir: Path) -> PreparedReplay:
    """Resolve frontend inputs before launching the server."""
    trace_path = _repo_path(config.frontend.path)
    if not trace_path.is_file():
        raise FileNotFoundError(f"profiling trace not found: {trace_path}")
    text_file = _repo_path(config.text_file)
    if not text_file.is_file():
        raise FileNotFoundError(f"replay text corpus not found: {text_file}")
    return PreparedReplay(
        trace_path=trace_path,
        text_file=text_file,
        tokenizer=config.tokenizer,
        log_path=replay_log_path(log_dir),
        summary_path=replay_summary_path(log_dir),
    )


def replay_log_path(log_dir: Path) -> Path:
    return log_dir / "load_generator" / "replay.jsonl"


def replay_summary_path(log_dir: Path) -> Path:
    return log_dir / "load_generator" / "summary.json"


def run_replay(
    config: LoadGeneratorConfig,
    prepared: PreparedReplay,
    *,
    base_url: str,
    model: str,
    measurement_ready: Callable[[], None] | None = None,
    routed_experts_dir: Path | None = None,
    server_failure: Callable[[], str | None] | None = None,
    stop: threading.Event | None = None,
) -> dict:
    """Replay the shared trace through its explicitly selected wire backend.

    `routed_experts_dir` turns the replay non-streaming and collects the routes
    the server took per request. The caller decides when that trade is worth
    making; this layer only knows that it costs the per-event timeline.

    `server_failure`, polled every second while the replay runs, returns why the
    server can no longer answer (or None). A dead engine leaves its requests
    open until the stream idle timeout; this stops the replay at once instead.

    `stop`, once set, ends the replay early: the caller has what it came for
    (a bounded kernel window). The requests still running are dropped with
    their connections and `replay_outcome` says `stopped`; no request-level
    result of such a replay is complete.
    """
    prepared.log_path.parent.mkdir(parents=True, exist_ok=True)
    protocol_base_url = (
        f"{base_url.rstrip('/')}/v1"
        if config.backend.type == "openai"
        else base_url.rstrip("/")
    )
    from ..image_runtime import in_image

    argv = [
        str(IMAGE_SESSION_RUNNER if in_image() else SESSION_RUNNER),
        "--trace",
        str(prepared.trace_path),
        "--input-file-format",
        config.frontend.input_file_format,
        "--text-file",
        str(prepared.text_file),
        "--tokenizer",
        prepared.tokenizer,
        "--base-url",
        protocol_base_url,
        "--backend",
        config.backend.cli_value,
        "--model",
        model,
        "--log-path",
        str(prepared.log_path),
        "--summary-path",
        str(prepared.summary_path),
        "--stream-idle-timeout-secs",
        str(config.stream_idle_timeout_secs),
    ]
    optional_args = (
        ("--max-items", config.max_items),
        ("--rate", config.rate),
        ("--arrival-mode", config.arrival_mode),
        ("--token-pool-limit", config.token_pool_limit),
        ("--max-concurrency", config.max_concurrency),
        ("--max-model-len", config.max_model_len),
    )
    for flag, value in optional_args:
        if value is not None:
            argv.extend([flag, str(value)])
    if config.context_limit_skip_enabled:
        argv.append("--skip-when-reaching-limit")
    if config.warmup:
        argv.append("--warmup")
    if measurement_ready is not None:
        argv.append("--measurement-gate")
    if routed_experts_dir is not None:
        argv.extend(["--routed-experts-dir", str(routed_experts_dir)])
    argv.extend(config.extra_args)

    watch = _Watch(server_failure, stop)
    if measurement_ready is None and server_failure is None and stop is None:
        subprocess.run(argv, cwd=REPO_ROOT, check=True)
        returncode = 0
    elif measurement_ready is None:
        with subprocess.Popen(argv, cwd=REPO_ROOT) as proc, watch.over(proc):
            returncode = proc.wait()
        watch.raise_failure()
        if returncode and not watch.stopped:
            raise subprocess.CalledProcessError(returncode, argv)
    else:
        with subprocess.Popen(
            argv, cwd=REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        ) as proc, watch.over(proc):
            released = False
            try:
                for line in proc.stdout:
                    if line.rstrip("\n") == "REQ_FRONTEND_MEASUREMENT_READY_V1":
                        if released:
                            raise RuntimeError("duplicate frontend measurement boundary")
                        measurement_ready()
                        proc.stdin.write("continue\n")
                        proc.stdin.flush()
                        released = True
                    else:
                        print(line, end="", flush=True)
                returncode = proc.wait()
                watch.raise_failure()
                if returncode and not watch.stopped:
                    raise subprocess.CalledProcessError(returncode, argv)
                if not released:
                    raise RuntimeError("frontend exited without a measurement boundary")
            except BaseException as error:
                proc.kill()
                proc.wait()
                if watch.failure and not isinstance(error, ServerFailedDuringReplay):
                    raise ServerFailedDuringReplay(watch.failure) from error
                raise
    if returncode == 0:
        watch.stopped = False  # it had finished when the stop reached it
    return {
        "source_trace": str(prepared.trace_path.resolve()),
        "frontend_type": config.frontend.type,
        "backend_type": config.backend.type,
        "log_path": str(prepared.log_path),
        "summary_path": str(prepared.summary_path),
        "warmup": config.warmup,
        "replay_outcome": "stopped" if watch.stopped else "complete",
        "routed_experts_dir": str(routed_experts_dir) if routed_experts_dir else None,
    }


class ServerFailedDuringReplay(RuntimeError):
    """The serving engine died or stopped while the replay was running."""


class _Watch:
    """Kills a running replay when the server fails or the caller asks to stop."""

    def __init__(
        self, server_failure: Callable[[], str | None] | None, stop: threading.Event | None
    ) -> None:
        self._server_failure = server_failure
        self._stop = stop
        self.failure: str | None = None
        self.stopped = False

    @contextlib.contextmanager
    def over(self, proc: subprocess.Popen) -> Iterator[None]:
        ended = threading.Event()
        thread = threading.Thread(
            target=self._watch, args=(proc, ended), name="replay-watch", daemon=True
        )
        thread.start()
        try:
            yield
        finally:
            ended.set()
            thread.join()

    def raise_failure(self) -> None:
        if self.failure is not None:
            raise ServerFailedDuringReplay(f"server failed during replay: {self.failure}")

    def _watch(self, proc: subprocess.Popen, ended: threading.Event) -> None:
        warned = False
        while not ended.wait(1.0):
            reason = None
            if self._server_failure is not None:
                try:
                    reason = self._server_failure()
                except Exception as exc:  # noqa: BLE001 - a broken check must not end the watch
                    # Not a server failure: the replay goes on, still watched (the
                    # check may be reading a log that is mid-rotation, say).
                    if not warned:
                        print(
                            f"[replay] server check failed, still watching: "
                            f"{type(exc).__name__}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                        warned = True
            if reason:
                self.failure = reason
                proc.kill()
                return
            if self._stop is not None and self._stop.is_set():
                # Unless it ended by itself in the meantime: then it is complete.
                if proc.poll() is None:
                    self.stopped = True
                    proc.kill()
                return
