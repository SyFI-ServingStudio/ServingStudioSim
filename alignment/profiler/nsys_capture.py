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

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from alignment.credentials import readable_credentials
from alignment.image_runtime import OUT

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


#: Inode of the kernel's first namespace of each kind (`include/linux/proc_ns.h`).
_HOST_NAMESPACES = {"uts": 0xEFFFFFFE, "pid": 0xEFFFFFFC}


def shares_host(kind: str) -> bool:
    """Whether this process sees the host's own processes (`pid`) or host name (`uts`).

    True on a host, and in a container started without a namespace of its own
    (enroot) or with the host's `/proc`, whatever started it.
    """
    if kind == "pid" and os.readlink("/proc/self") != str(os.getpid()):
        return True
    return os.stat(f"/proc/self/ns/{kind}").st_ino == _HOST_NAMESPACES[kind]


def private_processes() -> list[str]:
    """The argv prefix that shows nsys no process of the host's but its own.

    nsys copies the environment of every process it can read under `/proc` into
    the report: on a host, all of this user's shells, editors and agents, with
    the API keys they hold. It therefore gets a process namespace of its own,
    unless this already is a container's. Where that is forbidden the capture
    fails: the report would hold live keys. `sh` is the namespace's first
    process because nsys does not reap the orphans which that process inherits.
    """
    if not shares_host("pid"):
        return []
    return [
        *("unshare", "--map-current-user", "--pid", "--mount-proc", "--fork", "--kill-child"),
        *("sh", "-c", '"$@"; exit $?', "sh"),
    ]


def start_capture(reports: Sequence[Path], *, converted_in: Path | None = None) -> list[str]:
    """The argv prefix for nsys on this machine, which is about to capture `reports`.

    Called where nsys will run, a peer node included. It records beside each
    report what speaks against publishing it: `alignment-campaign bundle` takes
    only a report with nothing against it. Searching the report afterwards is no
    substitute: parts of it are compressed, and another machine does not know
    this one's name. `converted_in` is the directory in which nsys converts the
    report itself, if it does.
    """
    reasons = []
    if shares_host("uts"):
        reasons.append("captured under this host's name")
    if not shares_host("pid") and (names := readable_credentials()):
        reasons.append(f"nsys could read {', '.join(names)} of a process in this container")
    if converted_in is not None and not _in_image_output(converted_in):
        reasons.append("converted under this machine's path")
    for report in reports:
        report.parent.mkdir(parents=True, exist_ok=True)
        _write_privacy(report, {"private": reasons})
    return private_processes()


def build_nsys_prefix(
    executable: ResolvedNsysExecutable,
    config: NsysConfig,
    report_stem: Path,
    *,
    windows: int | None = None,
) -> list[str]:
    """The `nsys profile ...` argv that prefixes the server command.

    `windows` is how many capture windows the server will open and close. nsys
    keeps one raw `.qdstrm` of each and converts them only after the last window
    it was promised, which blocks the server for minutes. It is therefore
    promised one more than it gets: the caller takes the raw files away and
    `import_report` converts them later, without the GPUs. None is one window
    that nsys converts itself into the report at `report_stem`.
    """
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
        prefix += [
            "--capture-range=cudaProfilerApi",
            # The target server remains alive after the last stop, so the runner
            # can flush logs and shut it down cleanly.
            "--capture-range-end=" + ("stop" if windows is None else f"repeat:{windows + 1}"),
        ]
    return prefix


RAW_REPORT_SUFFIX = ".qdstrm"
PRIVACY_SUFFIX = ".privacy.json"


def privacy_record(report: Path) -> Path:
    """The record beside a report (raw or converted) of why it must stay private."""
    return report.with_suffix(PRIVACY_SUFFIX)


def _read_privacy(report: Path) -> dict | None:
    path = privacy_record(report)
    return json.loads(path.read_text()) if path.is_file() else None


def _write_privacy(report: Path, record: dict) -> None:
    """Write `record`; the directory of a report that must stay private is this user's alone."""
    privacy_record(report).write_text(json.dumps(record, indent=2) + "\n")
    if record["private"]:
        report.parent.chmod(0o700)
        reasons = "; ".join(record["private"])
        print(f"[profile] {report.stem}: nsys report for local use only: {reasons}")


def seal_reports(nsys_dir: Path) -> None:
    """Bind each new record in `nsys_dir` to its finished report, by checksum.

    Until then the record vouches for nothing: the capture may have failed and
    left another report under that name.
    """
    for report in sorted(nsys_dir.glob("*.nsys-rep")):
        record = _read_privacy(report)
        if record is not None and "report_sha256" not in record:
            with report.open("rb") as handle:
                record["report_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
            _write_privacy(report, record)


def importer_of(executable: ResolvedNsysExecutable) -> Path:
    """The `QdstrmImporter` shipped beside this `nsys`, which `nsys` itself runs."""
    found = sorted(executable.path.parent.parent.glob("host-linux-*/QdstrmImporter"))
    if not found:
        raise FileNotFoundError(f"no host-linux-*/QdstrmImporter beside {executable.path}")
    return found[0]


#: Runs "$@" where the host is called `capture` and directory $1 is /mnt.
_NEUTRAL = 'hostname capture; mount --bind "$1" /mnt; shift; cd /; exec "$@"'


def _in_image_output(directory: Path) -> bool:
    """Whether `directory` is a pass directory as an engine image mounts it."""
    return not shares_host("uts") and directory.resolve().is_relative_to(OUT)


def import_argv(importer: Path, raw_path: Path, partial_path: Path) -> list[str]:
    """The importer's argv, so that the report names neither this host nor its paths.

    The importer records the absolute input path and the host name in the
    report. Outside an engine image's own output directory it therefore runs in
    its own user, host-name and mount namespaces. Where those are forbidden it
    still converts: the report is as good for local use, and is recorded as
    private.
    """
    plain = [str(importer), "-i", str(raw_path), "-o", str(partial_path), "-f"]
    if _in_image_output(raw_path.parent):
        return plain
    namespaces = ["unshare", "--map-root-user", "--uts", "--mount"]
    if (
        shutil.which("unshare") is None
        or subprocess.run([*namespaces, "hostname", "capture"], capture_output=True).returncode
    ):
        record = _read_privacy(raw_path) or {"private": []}
        record["private"].append("converted under this machine's name and path")
        _write_privacy(raw_path, record)
        return plain
    return [
        *namespaces,
        *("sh", "-ec", _NEUTRAL, "sh", str(raw_path.parent.resolve())),
        *(str(importer), "-i", f"/mnt/{raw_path.name}", "-o", f"/mnt/{partial_path.name}", "-f"),
    ]


def import_report(executable: ResolvedNsysExecutable, raw_path: Path) -> Path:
    """Convert a raw `.qdstrm` into its sibling `.nsys-rep`, as `nsys` would have.

    The raw file goes once the report is whole: the report holds all of it.
    """
    report_path = raw_path.with_suffix(".nsys-rep")
    partial_path = raw_path.with_suffix(".partial.nsys-rep")
    subprocess.run(
        import_argv(importer_of(executable), raw_path, partial_path),
        check=True,
        stdout=subprocess.DEVNULL,
    )
    os.replace(partial_path, report_path)
    raw_path.unlink()
    return report_path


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
    # Under another name until it is whole: an existing export is reused.
    partial_path = report_path.with_suffix(".partial.sqlite")
    subprocess.run(
        [
            str(executable.path),
            "export",
            "--type",
            "sqlite",
            "--force-overwrite",
            "true",
            "-o",
            str(partial_path),
            str(report_path),
        ],
        check=True,
    )
    os.replace(partial_path, sqlite_path)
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
