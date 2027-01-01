"""`alignment-campaign run --phase P` — one phase across every ready case.

## The batch dimension is a phase, never a pipeline

`alignment/README.md` states the invariant: "No phase implicitly launches the
next one." That forbids **chaining phases**, not running one phase across many
cases — and `skills/operate-run-alignment` positively requires the latter
("complete shared prerequisites once, then fan the cases out and collect their
exit codes separately; do not serialize the campaign for attribution's sake").

So there is a `--phase` and there is no `--all`. Every arrow between phases stays
a human checkpoint; what gets automated is typing the same command fifteen times.
Profile passes have no arrow between them (each reads only its rendered config),
so `--phase` may name several of them at once.

## Captures share servers

A profile pass is two steps. The **capture** needs the GPUs: the ready passes are
grouped by the server they need (`alignment/profiler/server_session.py`) and each
server is one `alignment profile <configs> --capture-only` process, started once
for all its cases. The **finish** (`alignment profile <config> --resume`) needs
only a CPU: record extraction, NSYS export and parsing, the result manifest. It
runs after the last capture, so parsing never competes with an engine that is
being timed. `--capture-only` stops before it: a GPU job ends there, and the same
command without the flag, outside the job, finds the captured passes and
finishes them.

Simulation reads its worker settings directly from the rendered preset.
A case with `from_capture` inputs gets that preset written by `run` itself, from
its workload pass, right before `timing_predict` or `simulation` launches
(`render.materialize`); until that pass has run, both phases are blocked with
the reason.

## Readiness before spend

A phase's inputs are checked before it is launched, and a case that is missing
one is reported with what it lacks rather than being allowed to fail inside an
expensive subprocess. Completion is `.complete` (INV-5, `process/markers.py`)
**and** the artifacts the phase is supposed to have produced — a marker left by
an interrupted phase must not suppress the re-run. Per-phase markers are also
what implements "never re-run an expensive GPU profile because labeling or
analysis failed afterwards": a later failure cannot clear an earlier marker.

Scheduling is delegated, per the same skill: `ResourceScheduler` for in-process
budgets (GPU-exclusive phases take the simulation slot, analysis phases the
analysis slot), `LauncherLeases` for cross-process exclusion, `RunJournal` for
per-case stage state and exit codes.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shlex
import sys
from collections.abc import Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path

from alignment.profiler.server_session import (
    group_by_server,
    is_captured,
    read_capture_record,
    reject_capture,
)

from ..alignment_config import load_profile_config
from ..process import ProcessResult, ProcessSpec, ProcessSupervisor
from ..process.journal import RunJournal, StageState
from ..process.leases import LauncherLeases
from ..process.markers import clear_marker, has_marker, mark_complete
from . import calibration
from .pack import REPO_ROOT, Case, Pack, PackError, Variant
from .render import (
    ANALYSIS_E2E_PHASE,
    ANALYSIS_KERNEL_PHASE,
    SIMULATION_PHASE,
    TIMING_PREDICT_PHASE,
    config_stem,
    materialize,
    phase_names,
)

STALE_SIMULATION = (
    "re-run: simulation.yaml or calibration.json changed since this simulation ran"
)

#: Phases that read `simulation.yaml`, so they wait for a case's from_capture
#: inputs and get that preset written right before they launch.
CAPTURE_DEPENDENT_PHASES = frozenset({TIMING_PREDICT_PHASE, SIMULATION_PHASE})

LABELED_SEQUENCES_NAME = "kernel_sequences_labeled.json"
_PROCESS_SUPERVISOR = ProcessSupervisor()

#: Which concurrency budget a phase draws from. GPU-exclusive work takes the
#: simulation slot, a capture (`_run_session`) too: the distinction the budget
#: encodes is "owns a device" versus "reads artifacts".
GPU_PHASES = frozenset({SIMULATION_PHASE})

#: Artifacts that prove a phase ran, keyed by phase kind. Checked alongside the
#: marker so an interrupted phase is re-run rather than skipped.
_PROFILE_ARTIFACTS = {
    "nsys": ("profile_result.json", "parsed.json", "kernel_sequences.json"),
    "workload_metrics": ("profile_result.json",),
    "expert_popularity": ("profile_result.json",),
    "token_corpus": ("profile_result.json", "token_corpus/manifest.json"),
}
_PIPELINE_ARTIFACTS = {
    TIMING_PREDICT_PHASE: ("timing_predict_input_manifest.json", "prediction.cases.json"),
    ANALYSIS_KERNEL_PHASE: ("alignment_manifest.json", "reports"),
    SIMULATION_PHASE: ("summary.json",),
    ANALYSIS_E2E_PHASE: ("alignment_manifest.json", "reports"),
}


@dataclass(frozen=True)
class PhasePlan:
    """One case's disposition for the requested phase."""

    case_slug: str
    phase: str
    directory: Path
    # "ready" | "captured" (a profile pass with its raw evidence, not finished)
    # | "complete" | "blocked" | "missing"
    state: str
    reasons: tuple[str, ...] = ()
    command: tuple[str, ...] = ()

    @property
    def selected(self) -> bool:
        return self.state in ("ready", "captured")

    def describe(self) -> str:
        if self.state == "captured":
            return f"  [finish]   {self.case_slug}  {shlex.join(self.command)}"
        if self.state == "ready" and not self.command:
            return f"  [capture]  {self.case_slug}  {self.phase}"
        if self.state == "ready":
            note = f"  ({'; '.join(self.reasons)})" if self.reasons else ""
            return f"  [run]      {self.case_slug}  {shlex.join(self.command)}{note}"
        if self.state == "complete":
            return f"  [skip]     {self.case_slug}  already complete (--refresh to re-run)"
        detail = "; ".join(self.reasons) or "unknown"
        label = "missing" if self.state == "missing" else "blocked"
        return f"  [{label}]{'':<{max(0, 4 - len(label))}} {self.case_slug}  {detail}"


@dataclass(frozen=True)
class ServerSession:
    """The passes one server captures, and the command that captures them."""

    plans: tuple[PhasePlan, ...]
    command: tuple[str, ...]


@dataclass
class PhaseResult:
    plan: PhasePlan
    returncode: int | None = None
    skipped: bool = False


@dataclass
class RunReport:
    plans: tuple[PhasePlan, ...]
    results: list[PhaseResult] = field(default_factory=list)

    @property
    def failures(self) -> list[PhaseResult]:
        return [item for item in self.results if item.returncode not in (0, None)]

    @property
    def blocked(self) -> list[PhasePlan]:
        return [item for item in self.plans if item.state in ("blocked", "missing")]


# ── completion + readiness ───────────────────────────────────────────────────


def _artifacts_for(variant: Variant, phase: str) -> tuple[str, ...]:
    profile_pass = variant.pass_named(phase)
    if profile_pass is not None:
        return _PROFILE_ARTIFACTS[profile_pass.kind]
    return _PIPELINE_ARTIFACTS.get(phase, ())


#: Artifacts a profile names in its `profile_result.json` only when it wrote
#: them. A schema-6 NSYS parse keeps its kernel rows beside `parsed.json`,
#: which is unreadable without them; an older capture has no such sibling and
#: names none, so it is still complete.
_RECORDED_PROFILE_ARTIFACTS = {"nsys": ("parsed_kernel_rows",)}


def _recorded_artifacts_exist(directory: Path, kind: str) -> bool:
    keys = _RECORDED_PROFILE_ARTIFACTS.get(kind, ())
    if not keys:
        return True
    try:
        result = json.loads((directory / "profile_result.json").read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(result, dict):
        return False
    # Inside this phase directory: a moved or copied campaign must not look
    # incomplete and re-profile. Older results record absolute paths, read by name.
    return all(
        isinstance(result[key], str)
        and (
            (directory / result[key]).is_file()
            if not Path(result[key]).is_absolute()
            else (directory / Path(result[key]).name).is_file()
        )
        for key in keys
        if result.get(key) is not None
    )


#: Written into the simulation directory when a campaign-launched simulation
#: succeeds: the sha256 of the preset and of `calibration.json` it ran with,
#: and a copy of that calibration. Re-rendering after a new workload pass
#: rewrites both inputs, and a simulation that read the old ones must neither
#: count as complete nor lend its report the new calibration.
SIMULATION_INPUTS_NAME = "campaign_inputs.json"


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def simulation_inputs(case_dir: Path, variant: Variant) -> dict:
    """The inputs a simulation of this case would run with right now."""
    case_dir = Path(case_dir)
    preset = case_dir / f"{config_stem(variant, SIMULATION_PHASE)}.yaml"
    calibration_path = case_dir / calibration.CALIBRATION_NAME
    return {
        "schema_version": 1,
        "simulation_yaml_sha256": _sha256(preset),
        "calibration_sha256": _sha256(calibration_path),
    }


def recorded_simulation_inputs(case_dir: Path) -> dict | None:
    """What the campaign recorded when this case's simulation succeeded."""
    path = Path(case_dir) / SIMULATION_PHASE / SIMULATION_INPUTS_NAME
    if not path.is_file():
        return None
    try:
        document = json.loads(path.read_text())
    except ValueError:
        return None
    return document if isinstance(document, dict) else None


def simulation_inputs_current(case_dir: Path, variant: Variant) -> bool:
    """Whether the simulation on disk ran with today's preset and calibration.

    A case with a `calibration.json` has a preset only the campaign writes, so
    its simulation needs the record. Any other case may have been simulated
    before the record existed; the marker alone still speaks for it then.
    """
    recorded = recorded_simulation_inputs(case_dir)
    current = simulation_inputs(case_dir, variant)
    if recorded is None:
        return current["calibration_sha256"] is None
    return all(recorded.get(key) == current[key] for key in
               ("simulation_yaml_sha256", "calibration_sha256"))


def _record_simulation_inputs(case_dir: Path, inputs: dict) -> None:
    document = dict(inputs)
    calibration_path = Path(case_dir) / calibration.CALIBRATION_NAME
    if inputs["calibration_sha256"] is not None and calibration_path.is_file():
        snapshot = json.loads(calibration_path.read_text())
        # Only if it is still the file that was hashed before launch.
        if _sha256(calibration_path) == inputs["calibration_sha256"]:
            document["calibration"] = snapshot
    (Path(case_dir) / SIMULATION_PHASE / SIMULATION_INPUTS_NAME).write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n"
    )


def phase_complete(case_dir: Path, variant: Variant, phase: str) -> bool:
    """Exit status *and* artifacts. `simulation` already carries a marker written
    by the ordinary launcher, so the campaign reads it rather than writing it;
    it is complete only while its preset and calibration are the ones it ran
    with (`simulation_inputs_current`)."""
    directory = case_dir / phase
    if not directory.is_dir():
        return False
    artifacts = _artifacts_for(variant, phase)
    if artifacts and not all((directory / name).exists() for name in artifacts):
        return False
    profile_pass = variant.pass_named(phase)
    if profile_pass is not None and not _recorded_artifacts_exist(directory, profile_pass.kind):
        return False
    if phase == SIMULATION_PHASE:
        return has_marker(directory) and simulation_inputs_current(case_dir, variant)
    return has_marker(directory) or bool(artifacts)


def phase_requirements(
    case_dir: Path,
    variant: Variant,
    phase: str,
    *,
    pack: Pack | None = None,
    case: Case | None = None,
) -> list[str]:
    """What this phase still needs. Empty means ready.

    Deliberately expressed as *inputs of P*, never as "run the previous phase":
    the campaign must not be able to schedule a predecessor as a side effect of
    being asked for P. With `pack` and `case`, a from_capture input is one of
    those: it needs the workload pass's files, and `simulation.yaml` is then
    written at launch rather than required beforehand.
    """
    missing: list[str] = []
    stem = config_stem(variant, phase)
    captured = (
        pack is not None
        and case is not None
        and bool(case.capture_fields)
        and phase in CAPTURE_DEPENDENT_PHASES
    )
    if captured:
        missing += calibration.requirements(pack, case, case_dir)
    if not (case_dir / f"{stem}.yaml").is_file() and not (captured and phase == SIMULATION_PHASE):
        missing.append(f"{stem}.yaml not rendered")

    if variant.pass_named(phase) is not None:
        profile_pass = variant.pass_named(phase)
        trace = "trace_nsys.csv" if profile_pass.trace == "kernel" else "trace.csv"
        if not (case_dir / trace).is_file() and not (case_dir / "trace.csv").is_file():
            missing.append(f"{trace} not rendered")
        return missing

    kernel_pass = next((item for item in variant.profile_passes if item.kind == "nsys"), None)
    workload_pass = next(
        (item for item in variant.profile_passes if item.kind == "workload_metrics"), None
    )
    if phase == TIMING_PREDICT_PHASE:
        if kernel_pass is None or not phase_complete(case_dir, variant, kernel_pass.name):
            missing.append(f"{kernel_pass.name if kernel_pass else 'nsys profile'} not complete")
    elif phase == ANALYSIS_KERNEL_PHASE:
        if kernel_pass is None or not phase_complete(case_dir, variant, kernel_pass.name):
            missing.append(f"{kernel_pass.name if kernel_pass else 'nsys profile'} not complete")
        if not phase_complete(case_dir, variant, TIMING_PREDICT_PHASE):
            missing.append(f"{TIMING_PREDICT_PHASE} not complete")
        if not (case_dir / LABELED_SEQUENCES_NAME).is_file():
            missing.append(
                f"{LABELED_SEQUENCES_NAME} absent — run `alignment-campaign label` first"
            )
    elif phase == ANALYSIS_E2E_PHASE:
        if not phase_complete(case_dir, variant, SIMULATION_PHASE):
            missing.append(f"{SIMULATION_PHASE} not complete")
        if workload_pass is None or not phase_complete(case_dir, variant, workload_pass.name):
            missing.append(
                f"{workload_pass.name if workload_pass else 'workload profile'} not complete"
            )
    return missing


def phase_command(
    case_dir: Path,
    variant: Variant,
    phase: str,
    *,
    refresh: bool,
) -> tuple[str, ...]:
    """The `python -m launcher alignment ...` invocation for one case's phase.

    For a profile pass this is its finish, which reads an existing capture; the
    capture itself is one command per server (`capture_sessions`).
    """
    config = case_dir / f"{config_stem(variant, phase)}.yaml"
    base = (sys.executable, "-m", "launcher", "alignment")
    if variant.pass_named(phase) is not None:
        return base + ("profile", str(config), "--resume")
    if phase == TIMING_PREDICT_PHASE:
        return base + ("timing-predict", str(config))
    if phase in (ANALYSIS_KERNEL_PHASE, ANALYSIS_E2E_PHASE):
        return base + ("analyze", str(config))
    if phase == SIMULATION_PHASE:
        return base + ("sim", str(config)) + (("--refresh",) if refresh else ())
    raise ValueError(f"unknown phase {phase!r}")


def capture_sessions(
    pack: Pack,
    plans: tuple[PhasePlan, ...],
    *,
    runtime: str = "image",
    allow_autotune: bool = False,
) -> tuple[ServerSession, ...]:
    """The fewest servers that capture every ready profile pass of `plans`."""
    configs = []
    plan_of = {}
    for plan in plans:
        variant = pack.variant_of(pack.case_named(plan.case_slug))
        if plan.state != "ready" or variant.pass_named(plan.phase) is None:
            continue
        path = plan.directory / f"{config_stem(variant, plan.phase)}.yaml"
        try:
            config = load_profile_config(path)
        except (KeyError, OSError, ValueError) as error:
            raise PackError(f"{path}: {error}") from error
        configs.append(config)
        plan_of[id(config)] = (plan, path)
    sessions = []
    for group in group_by_server(configs):
        members = [plan_of[id(config)] for config in group]
        sessions.append(
            ServerSession(
                tuple(plan for plan, _ in members),
                (sys.executable, "-m", "launcher", "alignment", "profile")
                + tuple(str(path) for _, path in members)
                + ("--capture-only", "--runtime", runtime)
                + (("--allow-autotune",) if allow_autotune else ()),
            )
        )
    return tuple(sessions)


def plan_phases(
    pack: Pack,
    out_root: Path,
    phases: Sequence[str],
    *,
    cases: list[Case] | None = None,
    refresh: bool = False,
    resume: bool = False,
    capture_only: bool = False,
) -> tuple[PhasePlan, ...]:
    """`plan_phase` over `phases`: any one phase, or several profile passes."""
    phases = tuple(dict.fromkeys(phases))
    chosen = cases if cases is not None else pack.cases
    others = [
        phase
        for phase in phases
        if any(pack.variant_of(case).pass_named(phase) is None for case in chosen)
    ]
    if others and len(phases) > 1:
        raise PackError(
            f"several --phase values must all be profile passes; {others} is not one of every "
            "selected case"
        )
    if others and capture_only:
        raise PackError(f"--capture-only is for profile passes, not {others}")
    if resume and capture_only:
        raise PackError("--resume finishes a capture and --capture-only makes one; pick one")
    return tuple(
        plan
        for phase in phases
        for plan in plan_phase(
            pack, out_root, phase, cases=cases, refresh=refresh, resume=resume
        )
    )


def plan_phase(
    pack: Pack,
    out_root: Path,
    phase: str,
    *,
    cases: list[Case] | None = None,
    refresh: bool = False,
    resume: bool = False,
) -> tuple[PhasePlan, ...]:
    """Decide each case's disposition. Pure: no process is started, nothing is
    written, so the CPU tier tests this directly against a faked artifact tree."""
    out_root = Path(out_root).resolve()
    plans: list[PhasePlan] = []
    for case in cases if cases is not None else pack.cases:
        variant = pack.variant_of(case)
        if phase not in phase_names(variant):
            plans.append(
                PhasePlan(
                    case.slug,
                    phase,
                    out_root / case.slug,
                    "missing",
                    (
                        f"variant {variant.name} has no phase {phase!r}; "
                        f"it offers {list(phase_names(variant))}",
                    ),
                )
            )
            continue
        case_dir = out_root / case.slug
        if not case_dir.is_dir():
            plans.append(
                PhasePlan(
                    case.slug, phase, case_dir, "missing", ("no run directory — render first",)
                )
            )
            continue
        if (
            not refresh
            and phase_complete(case_dir, variant, phase)
            and not _capture_moved_on(pack, case, case_dir, phase)
        ):
            plans.append(PhasePlan(case.slug, phase, case_dir, "complete"))
            continue
        # A finished simulation whose preset or calibration has changed since:
        # the launcher would skip it on its own marker, so it is re-run.
        stale = (
            phase == SIMULATION_PHASE
            and has_marker(case_dir / phase)
            and (
                not simulation_inputs_current(case_dir, variant)
                or _capture_moved_on(pack, case, case_dir, phase)
            )
        )
        blockers = phase_requirements(case_dir, variant, phase, pack=pack, case=case)
        if blockers:
            plans.append(PhasePlan(case.slug, phase, case_dir, "blocked", tuple(blockers)))
            continue
        command = phase_command(case_dir, variant, phase, refresh=refresh or stale)
        if variant.pass_named(phase) is not None:
            if resume or (is_captured(case_dir / phase) and not refresh):
                plans.append(PhasePlan(case.slug, phase, case_dir, "captured", (), command))
            else:
                plans.append(PhasePlan(case.slug, phase, case_dir, "ready"))
            continue
        plans.append(
            PhasePlan(
                case.slug,
                phase,
                case_dir,
                "ready",
                (STALE_SIMULATION,) if stale else (),
                command,
            )
        )
    return tuple(plans)


def _capture_moved_on(pack: Pack, case: Case, case_dir: Path, phase: str) -> bool:
    """A re-run workload pass now resolves to inputs other than the
    `calibration.json` the simulation used, though nothing re-rendered yet."""
    if phase != SIMULATION_PHASE or not case.capture_fields:
        return False
    try:
        current = calibration.resolve(pack, case, case_dir)
        written = calibration.load(case_dir)
    except (calibration.CalibrationError, OSError, ValueError, KeyError):
        return False
    return written is None or written.get("fields") != json.loads(json.dumps(current))


def describe_plan(
    plans: tuple[PhasePlan, ...], sessions: tuple[ServerSession, ...] = ()
) -> str:
    lines = []
    for phase in dict.fromkeys(plan.phase for plan in plans):
        rows = [item for item in plans if item.phase == phase]
        ready = sum(1 for item in rows if item.selected)
        complete = sum(1 for item in rows if item.state == "complete")
        stuck = len(rows) - ready - complete
        lines.append(
            f"[plan] phase {phase}: {ready} to run, {complete} already complete, {stuck} not ready"
        )
        lines += [item.describe() for item in rows]
    if sessions:
        captures = sum(len(session.plans) for session in sessions)
        lines.append(f"[plan] {captures} capture(s) on {len(sessions)} server(s)")
        for number, session in enumerate(sessions, 1):
            lines.append(
                f"  [server {number}] "
                + ", ".join(f"{plan.case_slug}/{plan.phase}" for plan in session.plans)
            )
            lines.append(f"    {shlex.join(session.command)}")
    if any(item.state == "blocked" for item in plans):
        lines.append(
            "[note] a blocked case names the inputs it lacks; run that phase yourself — "
            "this command never schedules a phase you did not ask for"
        )
    return "\n".join(lines)


# ── execution ────────────────────────────────────────────────────────────────


async def _run_one(
    plan: PhasePlan,
    variant: Variant,
    scheduler,
    leases: LauncherLeases,
    refresh: bool,
) -> PhaseResult:
    directory = plan.directory / plan.phase
    uses_simulation_slot = plan.phase in GPU_PHASES
    spec = ProcessSpec(
        argv=plan.command,
        cwd=REPO_ROOT,
        name=f"alignment_campaign_{plan.phase}",
    )
    journal = RunJournal(plan.directory)
    journal.begin_attempts([plan.phase])
    journal.update(
        plan.phase,
        StageState.WAITING_RESOURCE,
        spec=spec,
        resources=[
            "simulation-slot" if uses_simulation_slot else "analysis-slot",
            "run-directory-lease",
        ],
    )
    result: ProcessResult | None = None
    try:
        slot = scheduler.simulation_slot() if uses_simulation_slot else scheduler.analysis_slot()
        async with slot:
            async with leases.run_directory(plan.directory):
                if (refresh or STALE_SIMULATION in plan.reasons) and directory.is_dir():
                    clear_marker(directory)
                inputs = None
                if plan.phase == SIMULATION_PHASE:
                    (directory / SIMULATION_INPUTS_NAME).unlink(missing_ok=True)
                    inputs = simulation_inputs(plan.directory, variant)
                journal.update(plan.phase, StageState.RUNNING, spec=spec)
                result = await _PROCESS_SUPERVISOR.run(spec)
                if result.succeeded and inputs is not None and directory.is_dir():
                    _record_simulation_inputs(plan.directory, inputs)
                journal.update(plan.phase, StageState.EXITED, spec=spec, result=result)

        # Resource release is part of the attempt. Publish no terminal state or
        # marker until both the slot and cross-process lease exited cleanly.
        if not result.succeeded:
            journal.update(
                plan.phase,
                StageState.FAILED,
                spec=spec,
                result=result,
                error="process failed or left process-group descendants",
            )
            effective_returncode = result.exit_code if result.exit_code != 0 else 1
            return PhaseResult(plan=plan, returncode=effective_returncode)

        # INV-5: the marker is written only after a successful process. The
        # simulation phase already carries one written by the ordinary
        # launcher, so re-writing it here would claim ownership twice.
        if plan.phase != SIMULATION_PHASE and directory.is_dir():
            mark_complete(directory)
        journal.update(plan.phase, StageState.SUCCEEDED, spec=spec, result=result)
        return PhaseResult(plan=plan, returncode=0)
    except asyncio.CancelledError:
        journal.update(
            plan.phase,
            StageState.CANCELLED,
            spec=spec,
            result=result,
        )
        raise
    except OSError as error:
        # One case failing to acquire resources, spawn, or publish its marker
        # must not cancel the other cases in this phase's fanout.
        journal.update(
            plan.phase,
            StageState.FAILED,
            spec=spec,
            result=result,
            error=f"{type(error).__name__}: {error}",
        )
        return PhaseResult(plan=plan, returncode=1)


def _capture_record(plan: PhasePlan) -> dict | None:
    """The record of the pass's complete capture, if it has one."""
    record = read_capture_record(plan.directory / plan.phase)
    return record if record is not None and record["complete"] else None


#: `alignment profile` exits with it when a pass is lost and the others are sound.
_SOME_PASSES_LOST = 1
_UNACCOUNTED = "the capture process failed or left process-group descendants"


async def _run_session(
    session: ServerSession, scheduler, leases: LauncherLeases
) -> list[PhaseResult]:
    """Capture one server's passes.

    Each succeeds or fails on its own evidence as long as the process accounts for
    what it did: it exits 0, or 1 with some pass lost. Any other end (killed, left
    descendants, failed with every pass captured) fails them all, and takes back
    the records it wrote so that no later run finishes them.
    """
    spec = ProcessSpec(
        argv=session.command, cwd=REPO_ROOT, name="alignment_campaign_capture"
    )
    plans = session.plans
    journals = {plan: RunJournal(plan.directory) for plan in plans}

    def record(state: StageState, only: Sequence[PhasePlan] = plans, **details) -> None:
        for plan in only:
            journals[plan].update(plan.phase, state, spec=spec, **details)

    for plan in plans:
        journals[plan].begin_attempts([plan.phase])
    record(StageState.WAITING_RESOURCE, resources=["simulation-slot", "run-directory-lease"])
    result: ProcessResult | None = None
    try:
        async with scheduler.simulation_slot(), AsyncExitStack() as held:
            # Sorted, so two launchers that want the same cases cannot deadlock.
            for directory in sorted({plan.directory for plan in plans}):
                await held.enter_async_context(leases.run_directory(directory))
            record(StageState.RUNNING)
            # Both reads under the lease, so what changed is this process's work.
            before = {plan: _capture_record(plan) for plan in plans}
            result = await _PROCESS_SUPERVISOR.run(spec)
            captured = {
                plan for plan in plans if _capture_record(plan) not in (None, before[plan])
            }
            accounted = result.succeeded or (
                result.exit_code == _SOME_PASSES_LOST
                and len(captured) < len(plans)
                and replace(result, exit_code=0).succeeded
            )
            if not accounted:
                for plan in captured:
                    reject_capture(plan.directory / plan.phase, _UNACCOUNTED)
            record(StageState.EXITED, result=result)
    except asyncio.CancelledError:
        record(StageState.CANCELLED, result=result)
        raise
    except OSError as error:
        record(StageState.FAILED, result=result, error=f"{type(error).__name__}: {error}")
        return [PhaseResult(plan=plan, returncode=1) for plan in plans]
    if not accounted:
        record(StageState.FAILED, result=result, error=_UNACCOUNTED)
        return [PhaseResult(plan=plan, returncode=result.exit_code or 1) for plan in plans]
    record(StageState.SUCCEEDED, [plan for plan in plans if plan in captured], result=result)
    record(
        StageState.FAILED,
        [plan for plan in plans if plan not in captured],
        result=result,
        error="the server's process ended without this pass's capture",
    )
    return [
        PhaseResult(plan=plan, returncode=0 if plan in captured else (result.exit_code or 1))
        for plan in plans
    ]


async def _run_all(
    pack: Pack,
    plans: tuple[PhasePlan, ...],
    sessions: tuple[ServerSession, ...],
    *,
    parallelism: int,
    refresh: bool,
    capture_only: bool,
) -> list[PhaseResult]:
    from ..workflow import ResourceScheduler

    scheduler = ResourceScheduler(
        simulation_parallelism=1 if parallelism <= 0 else parallelism,
        analysis_parallelism=None,
    )
    leases = LauncherLeases(REPO_ROOT)
    by_slug = {case.slug: case for case in pack.cases}
    captures = [
        result
        for group in await asyncio.gather(
            *(_run_session(session, scheduler, leases) for session in sessions)
        )
        for result in group
    ]
    if capture_only:
        return captures
    capturing = {plan for session in sessions for plan in session.plans}
    remaining = [plan for plan in plans if plan.selected and plan not in capturing]
    for result in captures:
        plan, variant = result.plan, pack.variant_of(by_slug[result.plan.case_slug])
        if result.returncode == 0:
            command = phase_command(plan.directory, variant, plan.phase, refresh=False)
            remaining.append(replace(plan, state="captured", command=command))
    finished = await asyncio.gather(
        *(
            _run_one(
                item, pack.variant_of(by_slug[item.case_slug]), scheduler, leases, refresh
            )
            for item in remaining
        )
    )
    return [item for item in captures if item.returncode != 0] + list(finished)


def run_phases(
    pack: Pack,
    out_root: Path,
    phases: Sequence[str],
    *,
    cases: list[Case] | None = None,
    refresh: bool = False,
    resume: bool = False,
    capture_only: bool = False,
    parallelism: int = 1,
    runtime: str = "image",
    allow_autotune: bool = False,
) -> RunReport:
    """Fan one phase, or several profile passes, across every ready case and
    collect exit codes separately.

    A GPU-owning phase defaults to `parallelism=1`: on a single-replica host the
    cases contend for the same devices, and the point of the budget is to let the
    resource manager schedule that rather than to promise concurrency.
    """
    plans = plan_phases(
        pack,
        out_root,
        phases,
        cases=cases,
        refresh=refresh,
        resume=resume,
        capture_only=capture_only,
    )
    plans = _materialize_captured(pack, plans)
    sessions = capture_sessions(pack, plans, runtime=runtime, allow_autotune=allow_autotune)
    report = RunReport(plans=plans)
    report.results = asyncio.run(
        _run_all(
            pack,
            plans,
            sessions,
            parallelism=parallelism,
            refresh=refresh,
            capture_only=capture_only,
        )
    )
    return report


def _materialize_captured(pack: Pack, plans: tuple[PhasePlan, ...]) -> tuple[PhasePlan, ...]:
    """Write each ready case's from_capture preset before its phase launches.

    A case whose capture cannot be read after all is blocked with the reason,
    exactly like an input missing at planning time.
    """
    by_slug = {case.slug: case for case in pack.cases}
    updated: list[PhasePlan] = []
    for plan in plans:
        case = by_slug.get(plan.case_slug)
        if (
            plan.selected
            and case is not None
            and case.capture_fields
            and plan.phase in CAPTURE_DEPENDENT_PHASES
        ):
            try:
                materialize(pack, case, plan.directory, REPO_ROOT)
            except (PackError, OSError, ValueError, KeyError) as error:
                plan = PhasePlan(
                    plan.case_slug, plan.phase, plan.directory, "blocked", (str(error),)
                )
        updated.append(plan)
    return tuple(updated)
