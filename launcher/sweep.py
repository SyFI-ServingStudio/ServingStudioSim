"""Sweep orchestration — the top-level run/sweep flow (design §1.2.5).

`run_single` is the plan-then-build flow for one param set: prebuild its cache,
write metadata BEFORE spawn (INV-2), then run. `run_sweep` expands that across
many param sets: reject log_dir collisions, prebuild all unique cache keys
sequentially (INV-3), launch the runs in parallel under a semaphore, persist
the shared preset at the experiment root, and best-effort aggregate.

File layout: shared helpers, then the single-run flow, the sweep flow, and the
aggregator contract — each public entry point (`run_single` / `run_sweep`) sits
at the top of its section, with its private async machinery below it.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from . import metadata
from .artifact_kind import ArtifactKind, write_artifact_kind
from .cache_build import prebuild_caches
from .exec import (
    DEFAULT_PARALLELISM,
    ERROR_JSON,
    _build_subprocess_env,
    _profile_env,
    binary_path,
    run_analysis,
    run_logged_process,
    run_sweep_analysis,
    wrap_with_perf,
)
from .managed_run import ManagedRun, managed_analysis_subjects, prepare_experiment
from .process import ProcessSpec
from .process.artifacts import (
    ArtifactValidationError,
    validate_render_artifacts,
    validate_simulation_artifacts,
)
from .process.journal import RunJournal, StageState
from .process.leases import LauncherLeases
from .process.markers import COMPLETE_MARKER, has_marker, mark_complete
from .schema import build_cli_command, log_dir_of, validate_unique_log_dirs
from .schema.loader import Registry
from .workflow import ResourceScheduler, StageKind, WorkflowPlan, simulation_workflow
from .workflow.memory import MemoryGate

# Resume marker (INV-5) — `COMPLETE_MARKER` / `has_marker` / `mark_complete` now
# live in `process/markers.py` so `alignment-campaign run` skips completed phases
# by the same rule. Re-exported here: this module is where the marker's contract
# was written down, and callers already import it from `launcher.sweep`.
_LAUNCHER_LEASES = LauncherLeases(Path(__file__).resolve().parents[1])


# ── shared helpers (resume markers) ─────────────────────────────────────────


def _is_complete(log_dir: Path) -> bool:
    """The marker is a claim about the exit status; the artifact validator is
    what makes it a claim about the run. Both must hold to skip."""
    if not has_marker(log_dir):
        return False
    try:
        validate_simulation_artifacts(log_dir)
    except ArtifactValidationError:
        return False
    return True


_mark_complete = mark_complete


@asynccontextmanager
async def _run_directory_lease(
    log_dir: Path, already_held: bool
) -> AsyncIterator[None]:
    if already_held:
        yield
        return
    async with _LAUNCHER_LEASES.run_directory(log_dir):
        yield


def _has_plots(log_dir: Path) -> bool:
    """Whether a finished run passes the renderer's own artifact contract."""
    try:
        validate_render_artifacts(log_dir)
    except ArtifactValidationError:
        return False
    return True


async def _launch_one(
    params: dict,
    build_type: str,
    refresh: bool = False,
    profile: bool = False,
    profile_freq: int = 499,
    analyze: bool = True,
    analyze_subjects: list[str] | None = None,
    managed_run: ManagedRun | None = None,
    scheduler: ResourceScheduler | None = None,
    run_directory_lease_held: bool = False,
    *,
    render: bool = True,
) -> bool:
    """Metadata-then-spawn for a single (already normalized) param set. On resume
    (the default) a run whose log_dir already has a `.complete` marker is skipped;
    `refresh=True` forces a re-run. The marker is written only on a zero exit.
    Shared by both the single-run and sweep flows.

    `profile=True` wraps the run argv with `perf record` (output `<log_dir>/
    perf.data`) under a single-threaded BLAS/OMP env — the launcher's wallclock
    profiling mode (skill `operate-profile-sim-speed`).

    `analyze=True` runs the post-run analyzer (Rust compute → Python plots) after
    a successful run; best-effort, so analysis failures never fail the run.
    `analyze_subjects` narrows which subjects run (None/empty = all applicable).
    `render=False` keeps the analysis but skips its PNGs."""
    log_dir = Path(log_dir_of(params))
    scheduler = scheduler or ResourceScheduler(1)
    workflow = simulation_workflow(analyze=analyze, render=render)
    journal = RunJournal(log_dir)

    # Every file operation below runs in a worker thread: on a busy disk one
    # takes seconds, and on the event loop a sweep's writes queue behind each
    # other, so exited simulators are noticed late and freed slots sit idle.
    async def record(*args, **kwargs) -> None:
        await asyncio.to_thread(journal.update, *args, **kwargs)

    # A finished run is settled without a slot, so a resumed sweep never holds
    # slots for the runs it skips.
    if not refresh and await asyncio.to_thread(_is_complete, log_dir):
        async with _run_directory_lease(log_dir, run_directory_lease_held):
            if await asyncio.to_thread(_is_complete, log_dir):
                return await _settle_complete(
                    log_dir, workflow, scheduler, build_type, analyze_subjects
                )

    async with contextlib.AsyncExitStack() as held:
        # The slot (and with the memory gate, room for the run) comes first: a
        # run takes its directory lease, an open file, and writes its setup
        # only once it can start, so a sweep holds about `parallelism` leases
        # instead of one per pending run.
        async with scheduler.simulation_slot(memory_key(params)) as memory_ticket:
            await held.enter_async_context(
                _run_directory_lease(log_dir, run_directory_lease_held)
            )
            settled = not refresh and await asyncio.to_thread(_is_complete, log_dir)
            if not settled:
                argv, env, simulate_spec = await asyncio.to_thread(
                    _prepare_simulation,
                    log_dir,
                    params,
                    build_type,
                    workflow,
                    journal,
                    profile,
                    profile_freq,
                )
                await record(
                    StageKind.SIMULATE.value,
                    StageState.WAITING_RESOURCE,
                    spec=simulate_spec,
                    resources=["simulation-slot", "profile-db:shared"],
                )
                async with _LAUNCHER_LEASES.profile_database(write=False):
                    await record(
                        StageKind.SIMULATE.value,
                        StageState.RUNNING,
                        spec=simulate_spec,
                        resources=["simulation-slot", "profile-db:shared"],
                    )
                    try:
                        result = await run_logged_process(
                            argv,
                            log_dir,
                            env=env,
                            name=StageKind.SIMULATE.value,
                            on_start=memory_ticket.started if memory_ticket else None,
                        )
                        if memory_ticket is not None:
                            memory_ticket.succeeded = result.succeeded
                    except asyncio.CancelledError:
                        journal.update(
                            StageKind.SIMULATE.value,
                            StageState.CANCELLED,
                            spec=simulate_spec,
                        )
                        raise
        # The slot is free again; the directory lease is held to the end.
        if settled:
            return await _settle_complete(
                log_dir, workflow, scheduler, build_type, analyze_subjects
            )
        await record(
            StageKind.SIMULATE.value,
            StageState.EXITED,
            spec=simulate_spec,
            result=result,
        )
        if not result.succeeded:
            await record(
                StageKind.SIMULATE.value,
                StageState.FAILED,
                spec=simulate_spec,
                result=result,
                error="simulator failed or left process-group descendants",
            )
            return False
        await record(
            StageKind.SIMULATE.value,
            StageState.SUCCEEDED,
            spec=simulate_spec,
            result=result,
        )

        validation_stage = StageKind.VALIDATE_RAW_ARTIFACTS.value
        await record(validation_stage, StageState.VALIDATING)
        try:
            validation = await asyncio.to_thread(validate_simulation_artifacts, log_dir)
        except ArtifactValidationError as error:
            await record(validation_stage, StageState.FAILED, error=str(error))
            with (log_dir / "stdout.log").open("a", encoding="utf-8") as stream:
                stream.write(f"\n=== artifact validation failed ===\n{error}\n")
            return False
        await record(
            validation_stage,
            StageState.SUCCEEDED,
            artifacts=validation.paths,
        )

        if profile:
            print(
                f"[profile] wrote {log_dir.resolve() / 'perf.data'} — read with "
                f"`perf report -i {log_dir.resolve() / 'perf.data'} --stdio` (not cat)"
            )
        if workflow.contains(StageKind.ANALYZE_COMPUTE):
            if managed_run is not None:
                managed_run.report("analysis_running")
            async with scheduler.analysis_slot():
                await run_analysis(
                    log_dir,
                    build_type,
                    analyze_subjects,
                    render=workflow.contains(StageKind.RENDER),
                )

        await asyncio.to_thread(_mark_complete, log_dir)
        await record(
            StageKind.FINALIZE.value,
            StageState.SUCCEEDED,
            artifacts=[log_dir / COMPLETE_MARKER],
        )
        return True


async def _settle_complete(
    log_dir: Path,
    workflow: WorkflowPlan,
    scheduler: ResourceScheduler,
    build_type: str,
    analyze_subjects: list[str] | None,
) -> bool:
    """A run already complete, under its directory lease: skip it, or draw the
    PNGs a `--no-plot` run left out."""
    if workflow.contains(StageKind.RENDER) and not await asyncio.to_thread(
        _has_plots, log_dir
    ):
        # Finished with `--no-plot`, resumed without it: draw the PNGs from
        # the analysis already on disk instead of skipping them.
        print(f"[render] {log_dir} complete without plots; rendering them")
        async with scheduler.analysis_slot():
            await run_analysis(log_dir, build_type, analyze_subjects, render_only=True)
        return True
    print(f"[skip] {log_dir} already complete (use --refresh to re-run)")
    return True


def _prepare_simulation(
    log_dir: Path,
    params: dict,
    build_type: str,
    workflow: WorkflowPlan,
    journal: RunJournal,
    profile: bool,
    profile_freq: int,
) -> tuple[list[str], dict[str, str], ProcessSpec]:
    """The run's journal attempts, config and metadata, written before it
    spawns (INV-2): blocking file work, run off the event loop."""
    journal.begin_attempts(
        [node.kind.value for node in workflow.nodes if node.kind != StageKind.ENSURE_CACHE]
    )
    write_artifact_kind(log_dir, ArtifactKind.SIMULATION_RUN)
    binary = binary_path(build_type)
    # The concrete config the binary reads lives alongside the run's metadata.
    argv = build_cli_command(
        params,
        binary,
        metadata.raw_dir(log_dir) / "run_config.yaml",
        subcommand="run",
        error_json=metadata.raw_dir(log_dir) / ERROR_JSON,
    )
    # INV-2: all metadata lands before the subprocess starts (record the bare
    # run argv, before any perf wrapping).
    metadata.write_run_metadata(log_dir, params, argv)
    (log_dir / COMPLETE_MARKER).unlink(missing_ok=True)
    # Written only on failure; one left by an earlier run here would be read
    # back as this run's cause.
    (metadata.raw_dir(log_dir) / ERROR_JSON).unlink(missing_ok=True)

    env = _build_subprocess_env()
    if profile:
        perf_data = log_dir.resolve() / "perf.data"
        argv = wrap_with_perf(argv, perf_data, profile_freq)
        env = _profile_env()
    simulate_spec = ProcessSpec(
        argv=argv,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        log_path=log_dir / "stdout.log",
        name=StageKind.SIMULATE.value,
    )
    return argv, env, simulate_spec


# ── single-run flow ──────────────────────────────────────────────────────────


def run_single(
    params: dict,
    preset: dict | None,
    schema: Registry,
    build_type: str = "debug",
    refresh: bool = False,
    profile: bool = False,
    profile_freq: int = 499,
    analyze: bool = True,
    analyze_subjects: list[str] | None = None,
    *,
    plot: bool = True,
) -> bool:
    """Prebuild → metadata → run, for one param set. Synchronous entry. The
    caller must pass the already-loaded Rust schema from `load_schema()`; the
    sweep layer never loads a schema implicitly. Resumes by default (skips a run
    already marked `.complete`); `refresh=True` re-runs. `profile=True` wraps the
    run with `perf record` (skill `operate-profile-sim-speed`). `analyze=True` runs the
    post-run analyzer (best-effort); `analyze_subjects` narrows which subjects;
    `plot=False` (`--no-plot`) keeps the analysis but renders no PNGs."""
    if schema is None:
        raise TypeError("run_single requires a loaded Schema; call load_schema() first")
    return asyncio.run(
        _run_single_async(
            params,
            preset,
            schema,
            build_type,
            refresh,
            profile,
            profile_freq,
            analyze,
            analyze_subjects,
            plot,
        )
    )


async def _run_single_async(
    params: dict,
    preset: dict | None,
    schema: Registry,
    build_type: str,
    refresh: bool = False,
    profile: bool = False,
    profile_freq: int = 499,
    analyze: bool = True,
    analyze_subjects: list[str] | None = None,
    plot: bool = True,
) -> bool:
    log_dir = Path(log_dir_of(params))
    run_directory_lease = _LAUNCHER_LEASES.run_directory(log_dir)
    managed_run = None
    await run_directory_lease.acquire()
    try:
        managed_run = prepare_experiment(log_dir, run_count=1, axes=[])
        analyze_subjects = managed_analysis_subjects(managed_run, analyze_subjects)
        if not refresh and _is_complete(log_dir):
            if analyze and plot and not _has_plots(log_dir):
                print(f"[render] {log_dir} complete without plots; rendering them")
                await run_analysis(log_dir, build_type, analyze_subjects, render_only=True)
            else:
                print(f"[skip] {log_dir} already complete (use --refresh to re-run)")
            if managed_run is not None:
                managed_run.report("ready")
            return True
        if managed_run is not None:
            managed_run.report("running")
        metadata.write_shared_metadata(log_dir, preset or params)
        if not await prebuild_caches([params], schema, build_type, base_dir=log_dir):
            if managed_run is not None:
                managed_run.report("failed")
            return False
        RunJournal(log_dir).update(
            StageKind.ENSURE_CACHE.value,
            StageState.SUCCEEDED,
            resources=["profile-db:exclusive"],
        )
        ok = await _launch_one(
            params,
            build_type,
            refresh,
            profile,
            profile_freq,
            analyze,
            analyze_subjects,
            managed_run,
            ResourceScheduler(1),
            True,
            render=plot,
        )
        if managed_run is not None:
            managed_run.report("ready" if ok else "failed")
        return ok
    except BaseException:
        if managed_run is not None:
            managed_run.report("interrupted")
        raise
    finally:
        run_directory_lease.release()


# ── sweep flow ─────────────────────────────────────────────────────────────


def run_sweep(
    param_sets: list[dict],
    original_preset: dict,
    schema: Registry,
    build_type: str = "debug",
    parallelism: int = DEFAULT_PARALLELISM,
    refresh: bool = False,
    analyze: bool = True,
    analyze_subjects: list[str] | None = None,
    *,
    plot: bool = True,
    order: str = "longest-first",
) -> int:
    """Expand-then-launch a full sweep. Returns a process exit code. The caller
    must pass the already-loaded Rust schema from `load_schema()`; the sweep
    layer never loads a schema implicitly. Resumes by default (skips runs marked
    `.complete`); `refresh=True` re-runs all. `analyze=True` runs the per-run
    analyzer after each successful run (best-effort); `analyze_subjects` narrows
    which subjects. `plot=False` (`--no-plot`) keeps all of that analysis but
    renders no PNGs, per run or for the sweep. `order` is the launch order:
    `longest-first` (`launch_longest_first`) or `given` (expansion order);
    outputs and the sweep manifest do not depend on it."""
    if schema is None:
        raise TypeError("run_sweep requires a loaded Schema; call load_schema() first")
    return asyncio.run(
        _run_sweep_async(
            param_sets,
            original_preset,
            schema,
            build_type,
            parallelism,
            refresh,
            analyze,
            analyze_subjects,
            plot,
            order,
        )
    )


async def _run_sweep_async(
    param_sets: list[dict],
    original_preset: dict,
    schema: Registry,
    build_type: str,
    parallelism: int,
    refresh: bool = False,
    analyze: bool = True,
    analyze_subjects: list[str] | None = None,
    plot: bool = True,
    order: str = "longest-first",
) -> int:
    if not validate_unique_log_dirs(param_sets):
        return 2

    base_dir = _experiment_root(param_sets)
    axes = _sweep_axes(param_sets)
    experiment_directory_lease = _LAUNCHER_LEASES.run_directory(base_dir)
    await experiment_directory_lease.acquire()
    try:
        managed_run = prepare_experiment(
            base_dir,
            run_count=len(param_sets),
            axes=axes,
        )
        analyze_subjects = managed_analysis_subjects(managed_run, analyze_subjects)
        if managed_run is not None:
            managed_run.report("running")
        sweep_manifest_path = _write_sweep_manifest(param_sets, base_dir)
        metadata.write_shared_metadata(base_dir, original_preset)

        # Resume (default): only prebuild + launch runs that are not complete.
        # Aggregation still spans the full explicit manifest.
        if refresh:
            pending = param_sets
        else:
            pending = [
                params
                for params in param_sets
                if not _is_complete(Path(log_dir_of(params)))
            ]
        skipped = len(param_sets) - len(pending)
        if skipped:
            print(
                f"[resume] {skipped} run(s) already complete; {len(pending)} to run "
                "(use --refresh to force all)"
            )

        if pending:
            if not await prebuild_caches(
                pending, schema, build_type, base_dir=base_dir, parallelism=parallelism
            ):
                print("[error] cache prebuild failed; aborting sweep")
                return 1

            if order == "longest-first":
                pending = launch_longest_first(pending)
            # Memory-aware admission (`workflow.memory`): --parallelism bounds
            # the runs in flight, the gate keeps them within the host's RAM.
            scheduler = ResourceScheduler(parallelism, memory=MemoryGate.from_env())
            # Each run's journal, metadata and validation file work runs in
            # this pool (`_launch_one`); sized so a wave of runs finishing
            # together is set up again at once, not a few at a time.
            asyncio.get_running_loop().set_default_executor(
                concurrent.futures.ThreadPoolExecutor(
                    max_workers=max(32, min(parallelism, 256)),
                    thread_name_prefix="launcher-io",
                )
            )

            def record_caches_ensured() -> None:
                for params in pending:
                    RunJournal(Path(log_dir_of(params))).update(
                        StageKind.ENSURE_CACHE.value,
                        StageState.SUCCEEDED,
                        resources=["profile-db:exclusive"],
                    )

            await asyncio.to_thread(record_caches_ensured)

            async def launch_bounded(params: dict) -> bool:
                return await _launch_one(
                    params,
                    build_type,
                    refresh,
                    analyze=analyze,
                    analyze_subjects=analyze_subjects,
                    managed_run=managed_run,
                    scheduler=scheduler,
                    render=plot,
                )

            results = await asyncio.gather(
                *(launch_bounded(params) for params in pending)
            )
        else:
            results = []

        if analyze and sweep_manifest_path is not None:
            if managed_run is not None:
                managed_run.report("analysis_running")
            _aggregate(base_dir, build_type, plot=plot)

        succeeded = all(results)
        if managed_run is not None:
            managed_run.report("ready" if succeeded else "failed")
        return 0 if succeeded else 1
    finally:
        experiment_directory_lease.release()


def estimated_run_cost(params: dict) -> float:
    """A run's relative wall-time estimate: simulated duration x concurrency,
    as sim wall grows about linearly with the requests a run completes; `0.0`
    when either is unknown. It does not see the deployment's size."""
    workload = params.get("workload") or {}
    try:
        duration = float(workload.get("duration_ms") or 0.0)
        concurrency = float(workload.get("max_concurrency") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return duration * concurrency


def launch_longest_first(pending: list[dict]) -> list[dict]:
    """`pending` by `estimated_run_cost`, largest first (stable: equal
    estimates keep their expansion order). With more runs than slots, a batch
    then ends on short runs instead of on the largest ones started last."""
    return sorted(pending, key=lambda params: -estimated_run_cost(params))


def memory_key(params: dict) -> tuple:
    """Runs whose memory the gate estimates together: same deployment over the
    same trace files (the trace's size drives a run's private memory)."""
    workload = params.get("workload") or {}
    traces = tuple(str(path) for path in workload.get("trace_files") or ())
    return (params.get("deployment"), traces)


def _experiment_root(param_sets: list[dict]) -> Path:
    """Common parent of all run log_dirs — the sweep base_dir."""
    dirs = [Path(log_dir_of(p)).resolve() for p in param_sets]
    if not dirs:
        return Path("logs").resolve()
    common = dirs[0].parent
    for d in dirs[1:]:
        # Walk up until `common` is a prefix of d's parent.
        while common not in d.parents and common != d.parent:
            common = common.parent
    return common


# ── aggregator contract (sweep axes) ────────────────────────────────────────


def _axis_value_key(value):
    """Hashable representation for distinct-value detection (lists → tuples)."""
    return tuple(value) if isinstance(value, list) else value


def _sweep_axes(param_sets: list[dict]) -> list[str]:
    """Sweep/derived/compound-group names that take more than one distinct value
    across the runs — the sweep axes. Read from each run's resolved `_env` (the
    bindings stashed by expansion), so list / dict sweeps, varying `derived`, and
    `compound` groups all surface uniformly. Constant bindings are excluded.

    `compound` *members* are folded out: a group's members co-vary, so the group
    name (also in `_env`, valued by the row label) is the single axis — listing the
    members as independent axes would imply a cross-product that does not exist."""
    members: set[str] = set()
    for p in param_sets:
        members |= set(p.get("_compound_members", ()))
    # Dict insertion order is the DSL order established by expansion: independent
    # sweep dimensions, compound groups, then derived names. Preserve it because
    # the analyzer assigns the first two axes to x/y and later axes to facets.
    keys: list[str] = []
    seen_keys: set[str] = set()
    for p in param_sets:
        for key in p.get("_env", {}):
            if key not in seen_keys:
                seen_keys.add(key)
                keys.append(key)
    axes = []
    for k in keys:
        if k in members:
            continue
        if len({_axis_value_key(p.get("_env", {}).get(k)) for p in param_sets}) > 1:
            axes.append(k)
    return axes


def _manifest_member(params: dict, base_dir: Path, axes: list[str]) -> dict:
    """One explicit experiment-relative member row for `sweep_manifest.json`."""
    resolved_log_dir = Path(log_dir_of(params)).resolve()
    try:
        relative_log_dir = resolved_log_dir.relative_to(base_dir.resolve())
    except ValueError as error:
        raise ValueError(
            f"sweep run {resolved_log_dir} is outside experiment root {base_dir.resolve()}"
        ) from error
    return {
        "path": relative_log_dir.as_posix(),
        "coordinates": {axis: params.get("_env", {}).get(axis) for axis in axes},
        "labels": {
            axis: label for axis, label in params.get("_sweep_labels", {}).items() if axis in axes
        },
    }


def _write_sweep_manifest(param_sets: list[dict], base_dir: Path) -> Path | None:
    """Persist exact sweep membership before launch.

    Repeated compatible invocations in one experiment upsert by relative run
    path. Nothing is discovered from the filesystem, so stale sibling folders
    never become accidental members.
    """
    axes = _sweep_axes(param_sets)
    if not axes:
        # `run_sweep` is also the execution path for a batch of independent
        # preset files. With no launcher coordinate there is no honest aggregate
        # geometry, so keep the batch behavior and emit no sweep artifact.
        return None
    manifest_path = base_dir / "sweep_manifest.json"
    write_artifact_kind(base_dir, ArtifactKind.SIMULATION_SWEEP)
    new_members = [_manifest_member(params, base_dir, axes) for params in param_sets]
    members_by_path: dict[str, dict] = {}
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text())
        if existing.get("schema_version") != 1:
            raise ValueError(
                f"{manifest_path} has unsupported schema_version {existing.get('schema_version')!r}"
            )
        if existing.get("axes") != axes:
            raise ValueError(
                f"{manifest_path} axes {existing.get('axes')!r} do not match "
                f"this invocation's ordered axes {axes!r}; use another experiment folder"
            )
        members_by_path.update((member["path"], member) for member in existing.get("runs", []))
    members_by_path.update((member["path"], member) for member in new_members)
    manifest = {
        "schema_version": 1,
        "axes": axes,
        "runs": list(members_by_path.values()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return manifest_path


def _aggregate(base_dir: Path, build_type: str = "debug", *, plot: bool = True) -> None:
    """Best-effort Rust sweep collection + Python payload rendering.

    Membership was already persisted before launch. Keep this post-run boundary
    thin: the analyzer reads that manifest and the member reports.
    """
    try:
        run_sweep_analysis(base_dir, build_type, render=plot)
    except Exception as exc:  # aggregation failure must not fail the sweep
        print(f"[aggregate] skipped: {exc}")
