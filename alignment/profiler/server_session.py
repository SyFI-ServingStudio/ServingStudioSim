"""Which profile passes one server can capture, and what each keeps of it.

A server start costs minutes and a pass often less, so one server captures
several passes in turn: a case's workload and nsys passes, and those of every
other case whose server is launched the same way. This module holds the parts of
that which need no process: which passes may share a server (`group_by_server`),
in which order it runs them (`session_order`), and how the one server log becomes
each pass's own (`write_pass_log`). `alignment/runner.py` runs the session.

What a pass may not inherit from the ones before it on the same server:

- **Prefix cache**: reset, on a drained server, before every pass; an engine that
  refuses the reset fails the pass (`driver.prefix_reset_failure`).
- **Log records**: a pass keeps the start-up lines and its own span, nothing of
  another pass.
- **Counters** (speculative acceptance): read before and after a pass; only the
  difference is used.
- **Requests**: a pass whose server does not drain ends the session.

Iteration numbers keep counting across passes. The NVTX ranges and the log
records carry the same number, which is all their join needs, and a numbered
excerpt (`analyze_iteration_start/end`) counts from the pass's first measured one.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import ROUTING_PROFILE_KINDS, NsysConfig, ProfileConfig

#: A pass's capture state in its `log_dir`. Written incomplete when a capture
#: starts and complete last, once the raw evidence is all there: the GPU work of
#: the pass is done, and `finalize_profile` can turn it into results on any
#: machine that reads the directory. A capture older than the record has none.
CAPTURE_RECORD_NAME = "capture.json"

# What of `NsysConfig` is per pass rather than part of the `nsys profile` launch.
_NSYS_PER_PASS = ("analyze_iteration_start", "analyze_iteration_end", "capture_duration_seconds")


def _nsys_launch(nsys: NsysConfig) -> dict[str, Any]:
    launch = dataclasses.asdict(nsys)
    for name in _NSYS_PER_PASS:
        launch.pop(name)
    return launch


def server_identity(cfg: ProfileConfig) -> dict[str, Any]:
    """Everything of a pass that reaches the server launch, nsys aside.

    Two passes share a server only when this is equal, so a case that differs in
    `max_model_len`, chunk size or any other server setting always gets its own.
    """
    from ..runner import pass_server_options

    return {
        "engine": cfg.engine,
        "image_engine": cfg.image_engine,
        "gpu": cfg.gpu,
        "fork_python": cfg.fork_python,
        "driver_compat_lib_dir": cfg.driver_compat_lib_dir,
        "python_runtime": (
            dataclasses.asdict(cfg.python_runtime) if cfg.python_runtime is not None else None
        ),
        "cuda_visible_devices": cfg.cuda_visible_devices,
        "server": dataclasses.asdict(cfg.server),
        "backend_server_args": list(cfg.workload.backend.required_server_args),
        "pass_server_options": [list(option) for option in pass_server_options(cfg)],
        # A routing pass turns the engine's timing instrumentation off.
        "timing_instrumentation": cfg.profile_kind not in ROUTING_PROFILE_KINDS,
        "prewarm": dataclasses.asdict(cfg.prewarm) if cfg.prewarm is not None else None,
    }


def needs_own_server(cfg: ProfileConfig) -> bool:
    # A whole-process or NVTX-triggered report has no per-pass boundary; a
    # multi-node server's logs and reports are merged per server.
    whole_process = cfg.profile_kind == "nsys" and cfg.nsys.capture_mode != "cuda_profiler_api"
    return whole_process or cfg.server.nnodes > 1


def _shows_idle(cfg: ProfileConfig) -> bool:
    """Whether the server can be seen to drain after the pass, before the next one."""
    tracked = cfg.engine != "vllm" or cfg.server.enable_server_load_tracking
    return cfg.idle.enabled and tracked


def _can_join(cfg: ProfileConfig, group: Sequence[ProfileConfig]) -> bool:
    first = group[0]
    if any(needs_own_server(item) or not _shows_idle(item) for item in (cfg, first)):
        return False
    if server_identity(cfg) != server_identity(first):
        return False
    profiled = next((item for item in group if item.profile_kind == "nsys"), None)
    return (
        cfg.profile_kind != "nsys"
        or profiled is None
        or _nsys_launch(cfg.nsys) == _nsys_launch(profiled.nsys)
    )


def session_order(cfgs: Sequence[ProfileConfig]) -> list[ProfileConfig]:
    """The order a server runs its passes in: nsys passes last.

    A server under nsys is not measurably slower while no window is open
    (`alignment/profiler/README.md`), but the first window attaches CUPTI to the
    engine for good. Passes that time the engine therefore run before any.
    """
    return sorted(cfgs, key=lambda cfg: cfg.profile_kind == "nsys")


def group_by_server(cfgs: Sequence[ProfileConfig]) -> list[list[ProfileConfig]]:
    """Split passes into the fewest servers, each group in `session_order`."""
    groups: list[list[ProfileConfig]] = []
    for cfg in cfgs:
        for group in groups:
            if _can_join(cfg, group):
                group.append(cfg)
                break
        else:
            groups.append([cfg])
    return [session_order(group) for group in groups]


def write_pass_log(
    session_log: Path, target: Path, *, startup_end: int, start: int, mark: int, end: int
) -> int:
    """One pass's own server log: the start-up lines, then its span of the session.

    `start`..`end` is the pass in `session_log` and `mark` where its measurement
    began. Returns the mark's offset in `target`.
    """
    if not 0 <= startup_end <= start <= mark <= end:
        raise ValueError(f"pass log span out of order: {startup_end}, {start}, {mark}, {end}")
    with session_log.open("rb") as source, target.open("wb") as out:
        for low, high in ((0, startup_end), (start, end)):
            source.seek(low)
            remaining = high - low
            while remaining:
                chunk = source.read(min(remaining, 16 << 20))
                if not chunk:
                    raise ValueError(f"{session_log} ends before byte {high}")
                out.write(chunk)
                remaining -= len(chunk)
    return startup_end + mark - start


def begin_capture(log_dir: Path) -> None:
    """Start over in this directory: what an earlier capture left no longer counts,
    even if this one never gets to replace it."""
    _write_record(log_dir, {"complete": False, "started_at": time.time()})
    for name in ("profile_result.json", ".complete"):
        (log_dir / name).unlink(missing_ok=True)
    if (log_dir / "nsys").exists():
        shutil.rmtree(log_dir / "nsys")


def write_capture_record(log_dir: Path, record: dict[str, Any]) -> None:
    _write_record(log_dir, {"complete": True, "captured_at": time.time(), **record})


def reject_capture(log_dir: Path, reason: str) -> None:
    """Take back a record whose capture process turned out not to be sound. The
    evidence stays to look into; the pass has to be captured again."""
    record = read_capture_record(log_dir)
    _write_record(log_dir, {**record, "complete": False, "rejected": reason})


def _write_record(log_dir: Path, record: dict[str, Any]) -> None:
    path = log_dir / CAPTURE_RECORD_NAME
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"schema_version": 1, **record}, indent=2) + "\n")
    temporary.replace(path)


def read_capture_record(log_dir: Path) -> dict[str, Any] | None:
    path = Path(log_dir) / CAPTURE_RECORD_NAME
    return json.loads(path.read_text()) if path.is_file() else None


def is_captured(log_dir: Path) -> bool:
    """Whether the pass's raw evidence is all there (its results may not be)."""
    record = read_capture_record(log_dir)
    return record is not None and record["complete"]
