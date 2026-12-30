"""Profile.db cache prebuild — the SQLite / GPU-contention fix (design §1.2.2).

A cache-miss `run` JIT-profiles the missing kernel on the GPU and writes it to
`profile.db` (SQLite). If N concurrent sweep runs share a cache key and the
kernel is missing, they (a) launch real CUDA kernels at once → wrong timing
from contention, and (b) open profile.db for write at once → SQLite lock
errors. So before any parallel launch we prebuild each unique `cache_key`
**sequentially** with `build-cache-only` (INV-3). A single distinct key is a
no-op of one prebuild. The read-only `dry-run` coverage probes that decide
which keys need a build open profile.db with `mode=ro`, so they run in parallel;
only the writes are serialized.

**Which params form the key is Rust-authoritative.** The set of
kernel-determining params is L1 knowledge (only Rust knows which params flow
into `*KernelInput` / profile.db lookup keys), so it is NOT hardcoded here:
`cache_key` walks the config tree and collects every leaf whose ParamDef the
Rust schema tags with `affects_cache` (keyed by dotted path). When Rust adds a
kernel-shaping param it
tags it, and the launcher picks it up with no Python edit. See `param_def.rs`
for the safe-direction rule (when unsure, tag it — over-tagging only costs extra
prebuild passes; under-tagging reintroduces the contention bug). The
exceptions are the provider tags (the deployment, and each group's arch and worker
`type`) and the `backends` override, which picks the backend whose rows each
kernel reads: they are no ParamDefs, so `cache_key` keys them itself.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from profiling.gpu_policy import GpuDisabledError, require_gpu

from .exec import REPO_ROOT, _build_subprocess_env, binary_path
from .process import ProcessSpec, ProcessSupervisor
from .process.journal import RunJournal, StageState
from .process.leases import LauncherLeases
from .schema import build_cli_command, log_dir_of
from .schema.loader import Registry, iter_slots

_PROCESS_SUPERVISOR = ProcessSupervisor()
_LAUNCHER_LEASES = LauncherLeases(REPO_ROOT)


def cache_key(config: dict, registry: Registry) -> tuple:
    """The kernel-determining subset of a config tree, hashable for dedup. Walks
    the tree and collects every leaf whose ParamDef is tagged `affects_cache`
    (Rust-authoritative), keyed by its dotted path so two configs that differ
    only in non-kernel params (rate, replicas, log_dir, ...) collapse.

    The deployment and each group's arch and worker `type` are keyed too: they
    are provider tags, not ParamDefs, and they pick the kernels the params feed
    (two Qwen arch tags take the same params and build different kernels). So is
    the `backends` override: two choices for one kernel read different rows."""
    items: list[tuple[str, object]] = [("deployment", config.get("deployment"))]
    for slot in iter_slots(registry, config):
        if slot.pdef.get("affects_cache") and slot.present:
            value = slot.value
            if isinstance(value, list):
                value = tuple(value)
            items.append((".".join(slot.path), value))
    for role, pool in (config.get("pools") or {}).items():
        for gi, group in enumerate(pool.get("groups") or () if isinstance(pool, dict) else ()):
            for block in ("arch", "worker"):
                provider = group.get(block) if isinstance(group, dict) else None
                if isinstance(provider, dict) and "type" in provider:
                    items.append((f"pools.{role}.groups.{gi}.{block}.type", provider["type"]))
    if config.get("backends"):
        items.append(("backends", json.dumps(config["backends"], sort_keys=True)))
    return tuple(sorted(items))


def _unique_by_cache_key(param_sets: list[dict], registry: Registry) -> list[dict]:
    """One representative config per distinct cache key — the dedup shared by the
    cache prebuild and the coverage report. Key leaves are Rust-tagged
    (`affects_cache`), so runs differing only in non-kernel params collapse."""
    seen_keys: set[tuple] = set()
    representatives: list[dict] = []
    for config in param_sets:
        key = cache_key(config, registry)
        if key not in seen_keys:
            seen_keys.add(key)
            representatives.append(config)
    return representatives


def report_cache_coverage(
    param_sets: list[dict], registry: Registry, build_type: str = "debug"
) -> int:
    """Run the Rust `dry-run` subcommand once per unique cache key and stream its
    per-kernel missing-spec report to the console (no caches built, no sim run).
    Mirrors `prebuild_caches`'s cache-key dedup so a sweep reports each distinct
    kernel set once. Returns a process exit code (0 iff every probe succeeded)."""
    binary = binary_path(build_type)
    env = _build_subprocess_env()
    rc = 0
    with _LAUNCHER_LEASES.profile_database(write=False):
        for config in _unique_by_cache_key(param_sets, registry):
            cfg_dir = _prebuild_log_dir(_cache_report_base(param_sets), config)
            argv = build_cli_command(
                config, binary, cfg_dir / "run_config.yaml", subcommand="dry-run"
            )
            result = _PROCESS_SUPERVISOR.run_sync(
                ProcessSpec(
                    argv=argv,
                    cwd=REPO_ROOT,
                    env=env,
                    capture_output=True,
                    name="cache-report",
                )
            )
            print(result.output, end="" if result.output.endswith("\n") else "\n")
            if not result.succeeded:
                rc = result.exit_code if result.exit_code != 0 else 1
    return rc


def export_missing_work(
    param_sets: list[dict], registry: Registry, out: Path, build_type: str = "debug"
) -> int:
    """Write the specs a cache build would measure to ``out``, measuring nothing.

    Runs `build-cache-only` once per unique cache key, as `prebuild_caches`
    does, with `issue_collected` told to write its work list instead of issuing
    it (`profiling.perf_api.COLLECT_EXPORT_ENV`), so no GPU is needed here.
    `kernel-profile fill --work OUT` measures the list, e.g. on a remote GPU
    host (`--remote`), and its rows merge back into this profile.db.
    """
    from profiling.perf_api import COLLECT_EXPORT_ENV

    binary = binary_path(build_type)
    out = out.resolve()
    out.unlink(missing_ok=True)
    env = {**_build_subprocess_env(), COLLECT_EXPORT_ENV: str(out)}
    rc = 0
    with _LAUNCHER_LEASES.profile_database(write=False):
        for config in _unique_by_cache_key(param_sets, registry):
            cfg_dir = _prebuild_log_dir(_cache_report_base(param_sets), config)
            argv = build_cli_command(
                config, binary, cfg_dir / "run_config.yaml", subcommand="build-cache-only"
            )
            result = _PROCESS_SUPERVISOR.run_sync(
                ProcessSpec(
                    argv=argv,
                    cwd=REPO_ROOT,
                    env=env,
                    capture_output=True,
                    name="export-missing",
                )
            )
            print(result.output, end="" if result.output.endswith("\n") else "\n")
            if not result.succeeded:
                rc = result.exit_code if result.exit_code != 0 else 1
    if rc == 0:
        if not out.is_file():
            # Nothing was missing: an empty list still says so explicitly.
            from profiling.plan import WorkCollector, write_units

            write_units(WorkCollector(), out)
        units = json.loads(out.read_text("utf-8"))["units"]
        print(
            f"[export-missing] {sum(len(unit['specs']) for unit in units)} spec(s) "
            f"in {len(units)} unit(s) -> {out}"
        )
    return rc


def _cache_report_base(param_sets: list[dict]) -> Path:
    first = Path(log_dir_of(param_sets[0])) if param_sets else Path("logs")
    return first.parent


def _prebuild_log_dir(base_dir: Path, params: dict) -> Path:
    """Where a prebuild's stdout lands — under a `.cache_build/` subdir of the
    experiment's base logging directory (`base_dir`), named after the run's log
    folder (its path relative to `base_dir`, with separators flattened) instead
    of an opaque hash. This keeps prebuild output human-readable and grouped
    under `base_dir` while staying unique per run (sweep log_dirs are unique by
    INV) and not colliding with the real run output. `base_dir` is the run's
    log_dir for a single run and the sweep's `_experiment_root` for a sweep."""
    log_dir = Path(log_dir_of(params))
    try:
        rel = log_dir.resolve().relative_to(base_dir.resolve())
        label = "_".join(rel.parts)
    except ValueError:
        label = ""
    label = label or log_dir.name or "run"
    return base_dir / ".cache_build" / label


async def prebuild_caches(
    param_sets: list[dict],
    registry: Registry,
    build_type: str = "debug",
    base_dir: Path | None = None,
    parallelism: int = 1,
) -> bool:
    """The kernel caches (`_prebuild_kernel_caches`), then the trace caches
    (`prebuild_trace_caches`). Returns False iff a kernel prebuild failed; a
    trace cache that cannot be built is only reported, as each run then
    parses its trace itself."""
    if not await _prebuild_kernel_caches(
        param_sets, registry, build_type, base_dir=base_dir, parallelism=parallelism
    ):
        return False
    if base_dir is None:
        first = Path(log_dir_of(param_sets[0])) if param_sets else Path("logs")
        base_dir = first.parent
    await prebuild_trace_caches(param_sets, build_type, base_dir)
    return True


TRACE_CACHE_REBUILD_ENV = "VIBESIM_TRACE_CACHE_REBUILD"


def _trace_key(params: dict) -> str:
    """What a trace cache depends on in a run's config: its trace files and
    declared schema (the simulator keys the file by their size and mtime)."""
    workload = params.get("workload") or {}
    return json.dumps(
        [
            workload.get("trace_files"),
            workload.get("input_file_format"),
            workload.get("input_file_tags"),
        ],
        sort_keys=True,
    )


async def prebuild_trace_caches(
    param_sets: list[dict], build_type: str, base_dir: Path, parallelism: int = 4
) -> None:
    """Run one `build-trace-cache` per distinct trace (files + schema), up to
    `parallelism` at once, so a sweep's runs map the parsed trace instead of
    each parsing it (~25 s and ~6 GB per run for the 1.5 GB v3.1 PD trace).
    A trace already cached costs one mapping. Skipped with
    `VIBESIM_TRACE_CACHE=off`."""
    import os

    if os.environ.get("VIBESIM_TRACE_CACHE", "").strip().lower() in ("off", "0", "false", "no"):
        return
    # `--rebuild-trace-cache`: rewrite each trace's cache even if one matches.
    rebuild = os.environ.get(TRACE_CACHE_REBUILD_ENV) == "1"
    unique: dict[str, dict] = {}
    for params in param_sets:
        if (params.get("workload") or {}).get("trace_files"):
            unique.setdefault(_trace_key(params), params)
    if not unique:
        return
    binary = binary_path(build_type)
    env = _build_subprocess_env()
    gate = asyncio.Semaphore(max(1, parallelism))

    async def build(params: dict) -> None:
        async with gate:
            cfg_dir = _prebuild_log_dir(base_dir, params)
            cfg_dir.mkdir(parents=True, exist_ok=True)
            argv = build_cli_command(
                params,
                binary,
                cfg_dir / "trace_cache_config.yaml",
                subcommand="build-trace-cache",
            )
            if rebuild:
                argv.append("--rebuild")
            log_path = cfg_dir / "trace_cache.log"
            try:
                with log_path.open("ab") as log:
                    process = await asyncio.create_subprocess_exec(
                        *argv, cwd=REPO_ROOT, env=env, stdout=log, stderr=log
                    )
                    code = await process.wait()
            except OSError as error:
                code = f"{error}"
            if code != 0:
                print(
                    f"[trace-cache] build failed (exit {code}); runs will parse the "
                    f"trace themselves: {log_path}",
                    file=sys.stderr,
                )

    await asyncio.gather(*(build(params) for params in unique.values()))


async def _prebuild_kernel_caches(
    param_sets: list[dict],
    registry: Registry,
    build_type: str = "debug",
    base_dir: Path | None = None,
    parallelism: int = 1,
) -> bool:
    """Run one `build-cache-only` per unique cache key, sequentially (the
    read-only coverage probes before it run up to `parallelism` at once). Returns
    True iff every prebuild succeeded. The key leaves come from the Rust schema
    (`affects_cache`), so two runs differing only in non-kernel params (rate,
    server count, log_dir, ...) share a single prebuild.

    `base_dir` is the experiment's base logging directory under which prebuild
    output subdirs are placed; the caller passes the single run's log_dir or the
    sweep's `_experiment_root`. If omitted it falls back to the parent of the
    first param set's log_dir."""
    if base_dir is None:
        first = Path(log_dir_of(param_sets[0])) if param_sets else Path("logs")
        base_dir = first.parent
    binary = binary_path(build_type)
    env = _build_subprocess_env()

    # Probe under a shared lease first: a warm cache needs no exclusive lock, so
    # a launcher never waits behind another launcher's running simulations. The
    # probes only read profile.db (`mode=ro`), so they run concurrently, bounded
    # by `parallelism`; only the fill below is sequential (INV-3).
    gate = asyncio.Semaphore(max(1, parallelism))

    async def probe(config: dict) -> int | None:
        async with gate:
            cfg_dir = _prebuild_log_dir(base_dir, config)
            config_path = cfg_dir / "run_config.yaml"
            build_cli_command(config, binary, config_path, subcommand="build-cache-only")
            report = cfg_dir / "dry_run_report.json"
            probe_argv = [str(binary), "dry-run", str(config_path), "--report-json", str(report)]
            journal = RunJournal(cfg_dir)
            missing = await _probe_missing(
                probe_argv, report, cfg_dir, env, journal, "cache_probe_shared"
            )
            if missing == 0:
                journal.update(
                    "ensure_cache",
                    StageState.SUCCEEDED,
                    resources=["profile-db:shared"],
                )
            return missing

    unique = _unique_by_cache_key(param_sets, registry)
    async with _LAUNCHER_LEASES.profile_database(write=False):
        results = await asyncio.gather(*(probe(config) for config in unique))
    if any(missing is None for missing in results):
        return False
    pending = [config for config, missing in zip(unique, results) if missing]
    if not pending:
        return True

    async with _LAUNCHER_LEASES.profile_database(write=True):
        for config in pending:
            cfg_dir = _prebuild_log_dir(base_dir, config)
            config_path = cfg_dir / "run_config.yaml"
            build_argv = build_cli_command(
                config, binary, config_path, subcommand="build-cache-only"
            )
            report = cfg_dir / "dry_run_report.json"
            probe_argv = [str(binary), "dry-run", str(config_path), "--report-json", str(report)]
            journal = RunJournal(cfg_dir)

            # Recheck under the exclusive cross-launcher lease. A second launcher
            # waiting on the same cache observes the first launcher's committed DB
            # rows and skips the GPU/JIT stage entirely.
            missing_before = await _probe_missing(
                probe_argv,
                report,
                cfg_dir,
                env,
                journal,
                "cache_probe_before",
            )
            if missing_before is None:
                return False
            if missing_before == 0:
                journal.update(
                    "ensure_cache",
                    StageState.SUCCEEDED,
                    resources=["profile-db:exclusive"],
                )
                continue
            try:
                require_gpu(f"filling {missing_before} missing profile.db spec(s)")
            except GpuDisabledError as error:
                # Say so here rather than start a cache builder that can only fail.
                print(f"[no-gpu] {cfg_dir}: {error}", file=sys.stderr)
                journal.update("ensure_cache", StageState.FAILED, error=str(error))
                return False

            build_spec = ProcessSpec(
                argv=build_argv,
                cwd=REPO_ROOT,
                env=env,
                log_path=cfg_dir / "stdout.log",
                append_log=True,
                name="ensure_cache",
            )
            journal.update(
                "ensure_cache",
                StageState.RUNNING,
                spec=build_spec,
                resources=["profile-db:exclusive"],
            )
            try:
                build_result = await _PROCESS_SUPERVISOR.run(build_spec)
            except asyncio.CancelledError:
                journal.update(
                    "ensure_cache",
                    StageState.CANCELLED,
                    spec=build_spec,
                )
                raise
            journal.update(
                "ensure_cache",
                StageState.EXITED,
                spec=build_spec,
                result=build_result,
            )
            if not build_result.succeeded:
                journal.update(
                    "ensure_cache",
                    StageState.FAILED,
                    spec=build_spec,
                    result=build_result,
                    error="cache builder failed or left process-group descendants",
                )
                return False

            missing_after = await _probe_missing(
                probe_argv,
                report,
                cfg_dir,
                env,
                journal,
                "cache_probe_after",
            )
            if missing_after != 0:
                journal.update(
                    "ensure_cache",
                    StageState.FAILED,
                    spec=build_spec,
                    result=build_result,
                    error=f"cache verification still reports {missing_after} missing specs",
                )
                return False
            journal.update(
                "ensure_cache",
                StageState.SUCCEEDED,
                spec=build_spec,
                result=build_result,
                resources=["profile-db:exclusive"],
            )
    return True


async def _probe_missing(
    argv: list[str],
    report: Path,
    log_dir: Path,
    env: dict[str, str],
    journal: RunJournal,
    stage: str,
) -> int | None:
    spec = ProcessSpec(
        argv=argv,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        name=stage,
    )
    journal.update(stage, StageState.RUNNING, spec=spec)
    try:
        result = await _PROCESS_SUPERVISOR.run(spec)
    except asyncio.CancelledError:
        journal.update(stage, StageState.CANCELLED, spec=spec)
        raise
    with (log_dir / "stdout.log").open("a", encoding="utf-8") as stream:
        stream.write(f"\n=== {stage} ===\n")
        stream.write(result.output)
        if result.output and not result.output.endswith("\n"):
            stream.write("\n")
    if not result.succeeded:
        journal.update(
            stage,
            StageState.FAILED,
            spec=spec,
            result=result,
            error="cache coverage probe failed or left process-group descendants",
        )
        return None
    missing = json.loads(report.read_text())["missing"]
    journal.update(stage, StageState.SUCCEEDED, spec=spec, result=result)
    return missing
