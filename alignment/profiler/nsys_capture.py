"""Wrap a vLLM launch under Nsight Systems and export the trace to SQLite.

`nsys profile [flags] <server argv>` runs the server *inside* the profiler; the
NVTX iteration scopes emitted by the fork mark iteration/phase boundaries that
`alignment/nsys/parse.py` attributes kernels to. Three capture modes:

- **cuda_profiler_api** (default for the OpenAI server): the launcher calls
  vLLM's `/start_profile` and `/stop_profile` endpoints, so the CUDA-owning
  worker arms and stops CUPTI itself.
- **nvtx**: start capturing when the trigger
  NVTX range `vllm_iteration(<trigger>): forward` is pushed, and keep going to
  process end (`--capture-range-end=none`). Skips the noisy model-load prologue.
- **full**: capture the whole process. Simplest for a tiny controlled workload;
  the parser's iteration window filters out warmup anyway.

`--cuda-graph-trace=node` is mandatory: without it, decode/graph-replay
iterations have NVTX ranges but no overlapping CUDA kernel rows in the export.
`--trace-fork-before-exec=true` is equally important for the OpenAI server:
vLLM starts the CUDA-owning EngineCore in a child interpreter, so Nsight must
instrument that child before its `exec` rather than only tracing the API server.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .config import NsysConfig


@dataclass(frozen=True)
class ResolvedNsysExecutable:
    """One verified profiler binary shared by capture and export."""

    path: Path
    version: str
    supports_cuda_event_trace: bool

    def provenance(self) -> dict[str, str]:
        return {"executable": str(self.path), "version": self.version}


def resolve_nsys_executable(configured_path: str | None) -> ResolvedNsysExecutable:
    """Resolve and verify the exact profiler selected by config or ``NSYS_BIN``."""
    selected_path = configured_path or os.environ.get("NSYS_BIN")
    if not selected_path:
        raise ValueError(
            "NSYS executable is not configured; set nsys.executable or NSYS_BIN "
            "to the exact Nsight Systems executable"
        )
    executable_path = Path(selected_path).expanduser()
    if not executable_path.is_absolute():
        raise ValueError(f"NSYS executable must be an absolute path: {selected_path}")
    try:
        executable_path = executable_path.resolve(strict=True)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"NSYS executable does not exist: {selected_path}") from error
    if not executable_path.is_file() or not os.access(executable_path, os.X_OK):
        raise PermissionError(f"NSYS executable is not executable: {executable_path}")
    version_result = subprocess.run(
        [str(executable_path), "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    version = (version_result.stdout or version_result.stderr).strip()
    if not version:
        raise RuntimeError(f"NSYS returned an empty version string: {executable_path}")
    profile_help_result = subprocess.run(
        [str(executable_path), "profile", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    profile_help = profile_help_result.stdout + profile_help_result.stderr
    return ResolvedNsysExecutable(
        path=executable_path,
        version=version,
        supports_cuda_event_trace="--cuda-event-trace" in profile_help,
    )


def build_nsys_prefix(
    executable: ResolvedNsysExecutable,
    config: NsysConfig,
    report_stem: Path,
) -> list[str]:
    """The `nsys profile ...` argv that prefixes the server command."""
    if config.cuda_event_trace and not executable.supports_cuda_event_trace:
        raise ValueError(
            f"NSYS executable {executable.path} ({executable.version}) does not support "
            "--cuda-event-trace; cannot enable nsys.cuda_event_trace"
        )

    prefix = [
        str(executable.path),
        "profile",
        # Required by vLLM's own Nsight profiling guide. Without this, a trace
        # can contain EngineCore NVTX and graph-creation metadata yet omit every
        # graph-replay kernel from the spawned CUDA worker.
        "--trace-fork-before-exec=true",
        "--trace=cuda,nvtx",
        f"--sample={config.sample}",
        f"--cpuctxsw={config.cpuctxsw}",
        f"--cuda-graph-trace={config.cuda_graph_trace}",
    ]
    if executable.supports_cuda_event_trace:
        prefix.append(f"--cuda-event-trace={str(config.cuda_event_trace).lower()}")
    if config.cuda_flush_interval_ms is not None:
        prefix.append(f"--cuda-flush-interval={config.cuda_flush_interval_ms}")
    prefix += ["--force-overwrite=true", "-o", str(report_stem)]
    if config.capture_mode == "nvtx":
        prefix += [
            "--capture-range=nvtx",
            "--capture-range-end=none",
            # range@domain; '*' matches any NVTX domain (PyTorch/vLLM vary).
            f"--nvtx-capture={config.nvtx_trigger}@*",
        ]
    elif config.capture_mode == "cuda_profiler_api":
        spans = config.capture_window_spans()
        prefix += [
            "--capture-range=cudaProfilerApi",
            # One launcher run owns one capture. The target server remains alive
            # after stop so the runner can flush logs and shut it down cleanly.
            # Windowed: one report `<stem>.<k>.nsys-rep` (k from 1) per
            # start/stop pair, at most one per configured window.
            (
                "--capture-range-end=stop"
                if spans is None
                else f"--capture-range-end=repeat:{len(spans)}"
            ),
        ]
    return prefix


def window_report_path(report_stem: Path, index: int) -> Path:
    """Nsight's report for capture range ``index`` (0-based) under ``repeat``.

    Nsight numbers repeated ranges from 1 after the ``-o`` stem
    (``cap.1.nsys-rep``, ``cap.2.nsys-rep``; observed with 2025.5.2).
    """
    return Path(f"{report_stem}.{index + 1}.nsys-rep")


def export_capture(
    executable: ResolvedNsysExecutable, report_stem: Path, window_count: int | None
) -> Path:
    """Export a finished capture to ``<stem>.sqlite``.

    ``window_count=None`` is the single-report capture (``<stem>.nsys-rep``).
    Otherwise each window report is exported beside itself and the windows are
    merged onto the first one's timeline (`merge_window_sqlite`).
    """
    report_stem = Path(report_stem)
    if window_count is None:
        return export_sqlite(executable, report_stem.with_suffix(".nsys-rep"))
    window_sqlite = []
    for index in range(window_count):
        report = window_report_path(report_stem, index)
        if not report.exists():
            raise FileNotFoundError(
                f"capture window {index} has no report {report}; {window_count} window(s) "
                "were started"
            )
        window_sqlite.append(export_sqlite(executable, report))
    merged = merge_window_sqlite(window_sqlite, Path(f"{report_stem}.sqlite"))
    # The merged export holds every row of the per-window ones (multi-GB on a
    # long TP capture); the `.nsys-rep` reports stay as the immutable capture.
    for path in window_sqlite:
        path.unlink()
    return merged


#: Per-window provenance written into a merged export, so the SQLite alone
#: tells a parse (or a resume on another host) where its windows are.
CAPTURE_WINDOWS_TABLE = "VIBESIM_CAPTURE_WINDOWS"


def merge_window_sqlite(window_sqlite: list[Path], out: Path) -> Path:
    """Fold the exports of one process tree's capture windows into one SQLite.

    Every window report of a ``repeat`` capture comes from the same processes:
    ``globalPid``/``globalTid`` and CUDA correlation ids continue across windows,
    and the NVTX iteration index is the engine's own counter, so rows are copied
    unchanged except that

    - times move onto the first window's session timeline by the difference of
      the reports' UTC session-start stamps (each report counts from its own
      start; the stamps match the application's CLOCK_REALTIME to ~10 us),
    - string ids are re-based past the merged table, and
    - a process already present is not repeated.

    Writes `CAPTURE_WINDOWS_TABLE` with each window's span on that timeline.
    """
    from .multinode import (
        _STRING_COLUMNS,
        _TIME_COLUMNS,
        MERGED_TABLES,
        _columns,
        _session_start_ns,
    )

    if not window_sqlite:
        raise ValueError("no capture windows to merge")
    out = Path(out)
    tmp = out.with_name(out.name + ".partial")
    shutil.copyfile(window_sqlite[0], tmp)
    con = sqlite3.connect(str(tmp))
    try:
        base_start = _session_start_ns(con)
        if base_start is None:
            raise ValueError(f"{window_sqlite[0]} has no TARGET_INFO_SESSION_START_TIME")
        windows = [_window_row(con, "main", 0, window_sqlite[0], base_start, 0)]
        for index, path in enumerate(window_sqlite[1:], start=1):
            con.execute("ATTACH DATABASE ? AS win", (str(path),))
            start = _session_start_ns(con, "win")
            if start is None:
                raise ValueError(f"{path} has no TARGET_INFO_SESSION_START_TIME")
            shift = start - base_start
            (string_base,) = con.execute(
                "SELECT COALESCE(MAX(id), 0) + 1 FROM main.StringIds"
            ).fetchone()
            con.execute(
                "INSERT INTO main.StringIds(id, value) SELECT id + ?, value FROM win.StringIds",
                (string_base,),
            )
            window_tables = {
                r[0] for r in con.execute("SELECT name FROM win.sqlite_master WHERE type='table'")
            }
            for table in MERGED_TABLES:
                if table not in window_tables:
                    continue
                if not _columns(con, table):
                    con.execute(f"CREATE TABLE main.{table} AS SELECT * FROM win.{table} WHERE 0")
                main_cols = set(_columns(con, table))
                cols = [c for c in _columns(con, table, "win") if c in main_cols]
                select = []
                for c in cols:
                    if c in _STRING_COLUMNS:
                        select.append(
                            f"CASE WHEN {c} IS NULL THEN NULL ELSE {c} + {string_base} END"
                        )
                    elif c in _TIME_COLUMNS:
                        select.append(f"CASE WHEN {c} IS NULL THEN NULL ELSE {c} + {shift} END")
                    elif c == "id" and table == "NVTX_EVENTS":
                        select.append("NULL")
                    else:
                        select.append(c)
                where = (
                    " WHERE globalPid NOT IN (SELECT globalPid FROM main.PROCESSES)"
                    if table == "PROCESSES"
                    else ""
                )
                con.execute(
                    f"INSERT INTO main.{table}({', '.join(cols)}) "
                    f"SELECT {', '.join(select)} FROM win.{table}{where}"
                )
            windows.append(_window_row(con, "win", index, path, start, shift))
            con.commit()
            con.execute("DETACH DATABASE win")
        con.execute(f"DROP TABLE IF EXISTS {CAPTURE_WINDOWS_TABLE}")
        con.execute(
            f"CREATE TABLE {CAPTURE_WINDOWS_TABLE} (window INTEGER PRIMARY KEY, source TEXT, "
            "session_start_utc_ns INTEGER, time_shift_ns INTEGER, start_ns INTEGER, "
            "end_ns INTEGER, kernel_rows INTEGER)"
        )
        con.executemany(
            f"INSERT INTO {CAPTURE_WINDOWS_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    w["window"],
                    w["source"],
                    w["session_start_utc_ns"],
                    w["time_shift_ns"],
                    w["start_ns"],
                    w["end_ns"],
                    w["kernel_rows"],
                )
                for w in windows
            ],
        )
        con.commit()
    finally:
        con.close()
    os.replace(tmp, out)
    return out


def _window_row(
    con: sqlite3.Connection, schema: str, index: int, path: Path, start: int, shift: int
) -> dict:
    """One window's span (merged timeline) from its own rows, before any shift."""
    bounds = []
    kernel_rows = 0
    for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "NVTX_EVENTS"):
        exists = con.execute(
            f"SELECT 1 FROM {schema}.sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        if not exists:
            continue
        lo, hi, n = con.execute(
            f'SELECT MIN(start), MAX(COALESCE("end", start)), COUNT(*) FROM {schema}.{table}'
        ).fetchone()
        if lo is not None:
            bounds.append((lo, hi))
        if table == "CUPTI_ACTIVITY_KIND_KERNEL":
            kernel_rows = int(n or 0)
    return {
        "window": index,
        "source": str(path),
        "session_start_utc_ns": int(start),
        "time_shift_ns": int(shift),
        "start_ns": (min(b[0] for b in bounds) + shift) if bounds else None,
        "end_ns": (max(b[1] for b in bounds) + shift) if bounds else None,
        "kernel_rows": kernel_rows,
    }


def read_capture_windows(sqlite_path: Path) -> list[dict] | None:
    """The merged export's `CAPTURE_WINDOWS_TABLE`, or None for a single capture."""
    con = sqlite3.connect(str(sqlite_path))
    try:
        if not _table_exists(con, CAPTURE_WINDOWS_TABLE):
            return None
        cursor = con.execute(f"SELECT * FROM {CAPTURE_WINDOWS_TABLE} ORDER BY window")
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]
    finally:
        con.close()


def tag_capture_windows(parsed: dict, windows: list[dict]) -> dict:
    """Mark each parsed iteration with the capture window it ran in.

    Adds ``capture_window`` to every ``iteration_details`` entry and a top-level
    ``capture_windows`` summary (span on the merged timeline, iteration count
    and first/last iteration). An iteration belongs to the window whose span
    contains its first range, or the nearest one: a multi-node capture's spans
    come from node 0, and a peer's ranges can sit just outside them.
    """
    counts = [0] * len(windows)
    first: list[int | None] = [None] * len(windows)
    last: list[int | None] = [None] * len(windows)
    previous = -1
    for detail in parsed["iteration_details"]:
        begin = min((r["start_ns"] for r in detail["ranges"]), default=None)
        window = 0 if begin is None else _nearest_window(windows, begin)
        if window < previous:
            raise ValueError(
                f"iteration {detail['iteration']} falls in capture window {window} after an "
                f"iteration of window {previous}; parsed iterations are not in window order"
            )
        previous = window
        detail["capture_window"] = window
        counts[window] += 1
        if first[window] is None:
            first[window] = detail["iteration"]
        last[window] = detail["iteration"]
    parsed["capture_windows"] = [
        {
            "window": w["window"],
            "start_ns": w["start_ns"],
            "end_ns": w["end_ns"],
            "kernel_rows": w["kernel_rows"],
            "iterations": counts[i],
            "first_iteration": first[i],
            "last_iteration": last[i],
        }
        for i, w in enumerate(windows)
    ]
    return parsed


def _nearest_window(windows: list[dict], at_ns: int) -> int:
    def distance(window: dict) -> int:
        start, end = window["start_ns"], window["end_ns"]
        if start is None:
            return 1 << 62
        if start <= at_ns <= end:
            return 0
        return min(abs(at_ns - start), abs(at_ns - end))

    return min(range(len(windows)), key=lambda i: distance(windows[i]))


class CaptureWindowScheduler:
    """Open and close CUDA-profiler ranges at fixed offsets from measurement begin.

    ``set_active(True/False)`` is the engine's start/stop-profile call; it can
    block (Nsight flushes at stop). A window whose start was delayed by the
    previous stop opens late and is recorded as such; a window not yet started
    when the replay ends is skipped. `finish` closes an open window and reports
    every window's planned and actual offsets.

    ``clock`` (monotonic ns) and ``wait`` (seconds -> True when cancelled) are
    injectable for tests.
    """

    def __init__(
        self,
        spans: list[tuple[float, float]],
        set_active,
        *,
        clock=time.monotonic_ns,
        wait=None,
    ) -> None:
        self.spans = list(spans)
        self._set_active = set_active
        self._clock = clock
        self._cancelled = threading.Event()
        self._wait = wait if wait is not None else self._cancelled.wait
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._active: int | None = None
        self._t0: int | None = None
        self.records: list[dict] = [
            {
                "window": i,
                "planned_start_seconds": start,
                "planned_duration_seconds": duration,
                "started_offset_seconds": None,
                "stopped_offset_seconds": None,
                "stopped_by": None,
            }
            for i, (start, duration) in enumerate(self.spans)
        ]
        self.errors: list[BaseException] = []

    @property
    def started_windows(self) -> int:
        return sum(1 for r in self.records if r["started_offset_seconds"] is not None)

    def _offset(self) -> float:
        return (self._clock() - self._t0) / 1e9

    def _open(self, index: int) -> None:
        with self._lock:
            self._set_active(True)
            self._active = index
            self.records[index]["started_offset_seconds"] = self._offset()

    def _close(self, stopped_by: str) -> None:
        with self._lock:
            if self._active is None:
                return
            index = self._active
            self._set_active(False)
            self._active = None
            self.records[index]["stopped_offset_seconds"] = self._offset()
            self.records[index]["stopped_by"] = stopped_by

    def _sleep_until(self, offset_seconds: float) -> bool:
        """Wait until ``offset_seconds`` after start; True when cancelled first."""
        remaining = offset_seconds - self._offset()
        if remaining > 0:
            return bool(self._wait(remaining))
        return self._cancelled.is_set()

    def start(self) -> None:
        """Mark measurement begin; a window at offset 0 opens before this returns."""
        self._t0 = self._clock()
        if self.spans[0][0] == 0:
            self._open(0)
        self._thread = threading.Thread(
            target=self._run, name="alignment-nsys-capture-windows", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            for index in range(len(self.spans)):
                start, duration = self.spans[index]
                if self.records[index]["started_offset_seconds"] is None:
                    if self._sleep_until(start):
                        return
                    self._open(index)
                if self._sleep_until(start + duration):
                    return
                self._close("schedule")
        except BaseException as error:  # reported by finish()
            self.errors.append(error)

    def finish(self, *, raise_errors: bool = True) -> dict:
        """Cancel the schedule, close an open window, and summarize the windows."""
        self._cancelled.set()
        if self._thread is not None:
            self._thread.join()
        try:
            self._close("replay_end")
        except BaseException as error:
            self.errors.append(error)
        if raise_errors and self.errors:
            raise RuntimeError("NSYS capture window start/stop failed") from self.errors[0]
        return {
            "windows": self.records,
            "started_windows": self.started_windows,
        }


def export_sqlite(executable: ResolvedNsysExecutable, report_path: Path) -> Path:
    """`nsys export --type sqlite` → sibling `.sqlite`; returns its path."""
    report_path = Path(report_path)
    if not report_path.exists():
        # nsys may append .nsys-rep to the -o stem.
        alternate_report_path = report_path.with_suffix(".nsys-rep")
        if alternate_report_path.exists():
            report_path = alternate_report_path
        else:
            raise FileNotFoundError(f"nsys report not found: {report_path}")
    sqlite_path = report_path.with_suffix(".sqlite")
    subprocess.run(
        [
            str(executable.path),
            "export",
            "--type",
            "sqlite",
            "--force-overwrite",
            "true",
            "-o",
            str(sqlite_path),
            str(report_path),
        ],
        check=True,
    )
    return sqlite_path


def _table_exists(con: sqlite3.Connection, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def validate_export(sqlite_path: Path) -> dict:
    """Sanity-check a fresh export against the indexed-marker contract.

    Two failure modes this catches before a confusing empty gap table:
    - No forward NVTX ranges → the scopes weren't emitted (missing
      `VLLM_NVTX_SCOPES_FOR_PROFILING`) or the capture window missed them.
    - No `CUPTI_ACTIVITY_KIND_KERNEL` table/rows → GPU tracing never recorded
      kernels, usually because the targeted capture never armed or graph-node
      tracing was omitted.

    Only indexed `vllm_iteration(N)` / `sglang_iteration(N)` ranges are valid.
    Nsight may intern their text into `StringIds`, so validation resolves both
    SQLite storage representations without accepting unindexed aliases.
    """
    con = sqlite3.connect(str(sqlite_path))
    try:
        (n_forward,) = con.execute(
            """
            SELECT COUNT(*) FROM NVTX_EVENTS n
            LEFT JOIN StringIds s ON n.textId = s.id
            WHERE COALESCE(n.text, s.value) LIKE 'vllm_iteration(%): forward'
               OR COALESCE(n.text, s.value) LIKE 'sglang_iteration(%): forward'
            """
        ).fetchone()
        if _table_exists(con, "CUPTI_ACTIVITY_KIND_KERNEL"):
            kmin, kmax, krows = con.execute(
                "SELECT MIN(start), MAX(end), COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL"
            ).fetchone()
        else:
            kmin, kmax, krows = None, None, 0
    finally:
        con.close()
    return {
        "nvtx_forward_ranges": int(n_forward or 0),
        "kernel_rows": int(krows or 0),
        "kernel_span_ms": ((kmax - kmin) / 1e6) if (kmin and kmax) else 0.0,
        "ok": bool(n_forward) and bool(krows),
    }
