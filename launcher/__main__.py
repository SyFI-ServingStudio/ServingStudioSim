"""ServingStudioSim launcher CLI dispatch — no simulation logic (L7 design).

Modes:

    python -m launcher PRESET.{yaml,yml,json} [MORE_PRESETS ...] [run options]
    python -m launcher timing-predict CONFIG.{yaml,yml,json} [MORE_CONFIGS ...]
    python -m launcher kernel-profile
        {list,query,count-missing,run,measure,merge-db,audit-provenance} ...
    python -m launcher alignment {sim,profile,timing-predict,analyze} ...
    python -m launcher alignment-campaign {check,render,run,label,extract,compare} ...
    python -m launcher list-params [--human] [--build-type PROFILE]
    python -m launcher analyzer view RESULT_DIR [...] [--port N] [--background] | --stop

The default mode runs or sweeps deployment simulations. Its run options also
expose validation-only (`--dry-run`), cache coverage (`--cache-report`), backend
enumeration (`--emit-backends`), and simulator wallclock profiling (`--profile`)
paths. YAML and JSON are accepted for simulation presets, timing-predict configs,
and alignment stage configs.

Global options (`--no-gpu`, `--remote NAME`, `--remote-set K=V`) may appear
anywhere on the line of any mode; `launcher/cli.py` takes them off before
dispatch. `--no-gpu` guarantees the command uses no GPU: it sets
`SERVINGSTUDIO_NO_GPU=1` (which has the same effect when set directly) and
empties `CUDA_VISIBLE_DEVICES` for every child. A step that would need one --
profiling a missing `profile.db` row, an alignment capture -- fails and names
itself instead. See `profiling/gpu_policy.py`. `--remote` runs the command on
another machine (`launcher/remote`).

Single versus batch execution is decided by the number of expanded configs.
Sweep expansion belongs to `launcher.schema`. No `--web` / `--tui` / `--gui`
(UI deleted per discussion.md).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from .cli import UsageError, apply_dotted, dispatch, modes_help
from .corpus import CorpusError, resolve_hf_references
from .schema import (
    _format_log_dir,
    expand_sweep_params,
    normalize_params,
    strip_internal,
    validate_distinct_configs,
    validate_expanded,
    validate_params,
    validate_unique_log_dirs,
)
from .schema.loader import (
    PresetError,
    Registry,
    SchemaNotFound,
    _load_preset,
    _merge_backends_file,
    load_schema,
    schema_path,
)

# The axis a multi-preset batch adds, valued by each preset's file stem.
BATCH_PRESET_AXIS = "preset"


def _positive_int(text: str) -> int:
    import argparse

    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _build_argparse():
    """The launcher's argparse: positional preset paths + repeatable
    `--override key=value`. Adding a schema param needs no edit here (params come
    from the preset / `--override`, validated against the Rust schema)."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m launcher",
        description="ServingStudioSim launcher simulation mode — run or sweep YAML/JSON presets.",
        epilog=modes_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "presets",
        nargs="*",
        help="Simulation preset YAML/JSON path(s). Multiple presets run as one batch.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a preset param (repeatable).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate + expand only; do not launch subprocesses.",
    )
    parser.add_argument(
        "--cache-report",
        action="store_true",
        help="Report profile.db coverage — how many kernel specs are missing "
        "(would be JIT-profiled) per kernel, for each unique cache key — then "
        "exit without building caches or running.",
    )
    parser.add_argument(
        "--export-missing",
        type=Path,
        metavar="WORK.json",
        help="Write the kernel specs profile.db lacks (what a cache build would "
        "measure) to WORK.json and exit, measuring nothing; `kernel-profile fill "
        "--work WORK.json` measures them, e.g. with --remote on a GPU host.",
    )
    parser.add_argument(
        "--kv-report",
        action="store_true",
        help="Print each KV pool's layout, the charge of one request at "
        "max_model_len and the resulting max concurrency, for every distinct "
        "candidate — then exit. Structure only: no profile.db, GPU or run.",
    )
    parser.add_argument(
        "--kv-report-json",
        action="store_true",
        help="As --kv-report, as one JSON document (`raw/kv_cache.json` per run).",
    )
    parser.add_argument(
        "--weight-report",
        action="store_true",
        help="Print each pool group's weights per layer and component (params, "
        "bytes at the served precision, active params, attention, per-GPU bytes, "
        "decode weight-read inputs) for every distinct candidate — then exit. "
        "Structure only: no profile.db, GPU or run.",
    )
    parser.add_argument(
        "--weight-report-json",
        action="store_true",
        help="As --weight-report, as one JSON document "
        "(`{schema_version, reports: [{log_dirs, weights}]}`).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-run every run, ignoring `.complete` markers (default: resume — "
        "skip runs already marked complete).",
    )
    parser.add_argument(
        "--parallelism",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Most runs of a sweep in flight at once (default: 200). Runs also wait "
        "for memory: one starts only if the host keeps a reserve after it "
        "(VIBESIM_MEM_GATE=off disables; launcher/README.md 'Memory gate').",
    )
    parser.add_argument(
        "--order",
        choices=("longest-first", "given"),
        default="longest-first",
        help="Launch order of a sweep's runs: longest-first by estimated cost "
        "(duration_ms x max_concurrency; default), so the biggest runs do not "
        "start last and form the batch's tail, or as expanded (given). "
        "Outputs and the sweep manifest are the same either way.",
    )
    parser.add_argument(
        "--rebuild-trace-cache",
        action="store_true",
        help="Rewrite each trace's parsed-trace cache before the runs, even when "
        "a matching one exists (simulator build-trace-cache --rebuild). Delete a "
        "config's caches with `simulator clear-trace-cache <config>`; turn the "
        "cache off with VIBESIM_TRACE_CACHE=off.",
    )
    parser.add_argument(
        "--build-type",
        default="release",
        help="Cargo profile / target subdir for the schema + binary (default: release).",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Wrap the run with `perf record` to profile simulator wallclock; writes "
        "`<log_dir>/perf.data`. Requires exactly one run (skill operate-profile-sim-speed).",
    )
    parser.add_argument(
        "--profile-freq",
        type=int,
        default=499,
        metavar="HZ",
        help="perf sampling frequency for --profile (default: 499).",
    )
    parser.add_argument(
        "--energy",
        dest="energy",
        action="store_true",
        default=None,
        help="Measure the NVML energy window while profiling, and refuse to run on "
        "cached rows that lack it (energy_j = 0.0 means 'not measured'). Default "
        "comes from the preset's `energy:` key, which itself defaults to false: "
        "the window is a second ~500 ms loop per spec and the largest single cost "
        "in a cache fill.",
    )
    parser.add_argument(
        "--no-energy",
        dest="energy",
        action="store_false",
        help="Skip the energy window even if the preset asks for it.",
    )
    parser.add_argument(
        "--no-analyze",
        action="store_true",
        help="Skip the per-run analyzer (Rust SLO compute + Python plots) that "
        "otherwise runs after each successful run.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Run the analyzer but render no PNGs (per run or for the sweep). "
        "Reports, payloads and traces are still written, so the Analyzer UI works; "
        "on a large sweep the PNGs cost more CPU than the simulations. Draw one run "
        "later with `python analyzer/python render <log_dir>`.",
    )
    parser.add_argument(
        "--emit-backends",
        nargs="?",
        const="-",
        default=None,
        metavar="FILE",
        help="Enumerate this preset's distinct kernels (no GPU / no profiling) and "
        "write a per-kernel `backends` skeleton to FILE (or stdout if omitted), "
        "then exit. Edit it + point `backends_file:` at it to tailor backends.",
    )
    return parser


def _apply_overrides(preset: dict, overrides: list[str]) -> dict:
    """Apply `--override path=value` into the config tree (`cli.apply_dotted`)."""
    try:
        return apply_dotted(preset, overrides)
    except UsageError as exc:
        sys.exit(f"bad --override: {exc}")


def _params_line(pdef: dict) -> str:
    tag = "required" if pdef.get("required") else f"default={pdef.get('default')!r}"
    cache = " [cache-key]" if pdef.get("affects_cache") else ""
    return f"{pdef['name']:<22} {pdef['type']:<10} {tag:<20}{cache}  {pdef.get('description', '')}"


def _print_params_table(registry: Registry, human: bool, build_type: str) -> None:
    if not human:
        # Raw JSON dump mirrors `simulator list-params` (re-read the file the
        # build wrote rather than reconstruct it from the parsed Registry).
        print(schema_path(build_type).read_text().rstrip())
        return

    print("== deployments (role → contract class) ==")
    for dep, body in registry.deployments.items():
        roles = ", ".join(f"{r}→{c}" for r, c in body["pools"].items())
        print(f"  {dep:<10} {roles}")

    for kind, providers in (
        ("arch", registry.arch_providers),
        ("worker", registry.worker_providers),
    ):
        print(f"\n== {kind} providers ==")
        for contract, tags in providers.items():
            print(f"  [{contract}]")
            for tag, body in tags.items():
                params = body.get("params", [])
                names = ", ".join(p["name"] for p in params) or "(no params)"
                print(f"    {tag:<20} {names}")

    for title, params in (
        ("arch_common (carried by every arch tag)", registry.arch_common),
        ("group_common (carried by every group)", registry.group_common),
        ("pool_common (carried by every pool)", registry.pool_common),
        ("common.workload", registry.workload_common),
        ("common.io", registry.io_common),
    ):
        print(f"\n== {title} ==")
        for pdef in params:
            print(f"  {_params_line(pdef)}")


def _emit_backends(args, schema: Registry) -> int:
    """`--emit-backends`: enumerate ONE preset's distinct kernels and write the
    per-kernel `backends` skeleton (to a file, or stdout for `-`). Builds the
    cost-tree structure only — no GPU, no profiling. Strips any existing
    `backends` / `backends_file` (the skeleton shows the arch defaults), then
    resolves one concrete config (role names are sweep-stable, so the first
    combo's roles are the whole set)."""
    from .backends import BackendEnumError, emit_roles, pool_arch_map, render_skeleton

    if len(args.presets) != 1:
        print("[invalid] --emit-backends takes exactly one preset", file=sys.stderr)
        return 2
    source = args.presets[0]
    try:
        preset = _apply_overrides(_load_preset(Path(source)), args.override)
    except PresetError as exc:
        print(f"[invalid] {source}: {exc}", file=sys.stderr)
        return 2
    # The skeleton reports the arch's const-default backends, so drop any override
    # inputs; the pool→arch labels come from the raw preset before that.
    arch_map = pool_arch_map(preset)
    for key in ("backends", "backends_file", "analyze_subjects"):
        preset.pop(key, None)

    errors = validate_params(preset, schema)
    if errors:
        for error in errors:
            print(f"[invalid] {source}: {error}", file=sys.stderr)
        return 2
    candidates = expand_sweep_params(preset, schema)
    if not candidates:
        print(f"[invalid] {source}: preset expands to no runs", file=sys.stderr)
        return 2
    # Enumerate EVERY swept run (not just run 0): a sweep whose runs have different
    # kernel role sets (e.g. tp=1 has no all_reduce) can't share one backends file,
    # so reject at emit; runs that differ only in shape share it (shapes → `(varies)`).
    # `_format_log_dir` templates each `log_dir` so a reject names the run (…/tp1).
    try:
        # The builder reads a corpus to size its sweep, so it needs the file.
        normalized = [
            resolve_hf_references(_format_log_dir(normalize_params(c, schema))) for c in candidates
        ]
        roles = emit_roles(normalized, args.build_type)
    except CorpusError as exc:
        print(f"[invalid] {source}: {exc}", file=sys.stderr)
        return 2
    except BackendEnumError as exc:
        print(f"[invalid] {source}: emit-backends failed: {exc}", file=sys.stderr)
        return 2

    text = render_skeleton(roles, arch_map)
    dest = args.emit_backends
    if dest == "-":
        sys.stdout.write(text)
    else:
        Path(dest).write_text(text)
        print(f"[emit-backends] wrote {len(roles)} kernel roles to {dest}", file=sys.stderr)
    return 0


class InvalidPreset(ValueError):
    """A preset that does not expand; ``errors`` are its problems, one line each."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def expand_preset(
    preset: dict,
    schema: Registry,
    source: str,
    *,
    axis: str | None = None,
    label: str | None = None,
) -> list[dict]:
    """Validate + expand ONE config preset into normalized, log_dir-templated
    candidates, with its `hf://` references fetched to local files; raises
    :class:`InvalidPreset` with every problem. When `axis`/`label` are given (a
    `variants` manifest branch), tag each run's `_env` with `{axis: label}` so
    the file becomes a named aggregation axis, and prefix its `log_dir` with the
    label so cross-file runs never collide."""
    # Fold `backends_file` + inline `backends` into one nested `backends` block
    # BEFORE validation (so `backends_file` is gone) and before expansion (so its
    # `${var}` values are swept). Un-flattens the file's `pool/role` keys.
    try:
        preset = _merge_backends_file(preset, source)
    except PresetError as exc:
        raise InvalidPreset([str(exc)]) from exc
    errors = validate_params(preset, schema)
    if errors:
        raise InvalidPreset(errors)

    candidates: list[dict] = []
    for candidate in expand_sweep_params(preset, schema):
        # Post-expansion gate: placeholders are now concrete, so the deferred
        # type/choice checks run for real BEFORE normalize coerces.
        post_errors = validate_expanded(candidate, schema)
        if post_errors:
            raise InvalidPreset(post_errors)
        if axis is not None:
            env = candidate.setdefault("_env", {})
            if axis in env:
                # The manifest's file axis would overwrite an inner sweep/compound/
                # derived binding of the same name, corrupting _env + log_dir.
                raise InvalidPreset(
                    [
                        f"variants axis {axis!r} collides with a sweep/compound/derived "
                        "name in this preset; rename the manifest axis so the file axis "
                        "stays distinct"
                    ]
                )
            env[axis] = label
        cand = _format_log_dir(normalize_params(candidate, schema))
        # Recordings the preset names by repository and revision rather than
        # carrying in git. Resolved here so the binary only ever sees a path,
        # and so an unfetchable one fails before a GPU is allocated.
        try:
            cand = resolve_hf_references(cand)
        except CorpusError as exc:
            raise InvalidPreset([str(exc)]) from exc
        if axis is not None:
            cand["io"]["log_dir"] = f"{label}/{cand['io']['log_dir']}"
        candidates.append(cand)
    return candidates


def _expand_preset(
    preset: dict,
    schema: Registry,
    source: str,
    *,
    axis: str | None = None,
    label: str | None = None,
) -> list[dict] | None:
    """:func:`expand_preset`, or `None` with its errors printed."""
    try:
        return expand_preset(preset, schema, source, axis=axis, label=label)
    except InvalidPreset as exc:
        for error in exc.errors:
            print(f"[invalid] {source}: {error}", file=sys.stderr)
        return None


def _expand_manifest(
    manifest: dict, schema: Registry, source: str, overrides: list[str]
) -> list[dict] | None:
    """Expand a `variants` manifest (no `deployment:`, one named file axis) into
    the union of its referenced presets' candidates. Strictly ONE axis; each label
    maps to a complete standalone preset run with that label tagged on its file
    axis. Returns the merged candidates or `None` if anything is invalid."""
    # Strict parse: a manifest is `variants` plus launcher-only keys; reject extras
    # so a typo (e.g. a stray `sweep:`) is an error, not a silent no-op.
    extra = set(manifest) - {"variants", "analyze_subjects"}
    if extra:
        print(
            f"[invalid] {source}: unknown manifest key(s) {sorted(extra)}; a "
            "`variants` manifest allows only 'variants' (+ launcher-only "
            "'analyze_subjects')",
            file=sys.stderr,
        )
        return None
    variants = manifest["variants"]
    if not isinstance(variants, dict) or len(variants) != 1:
        got = len(variants) if isinstance(variants, dict) else type(variants).__name__
        print(
            f"[invalid] {source}: `variants` must declare exactly one file axis "
            f"(got {got}); split further structure into separate manifests",
            file=sys.stderr,
        )
        return None
    ((axis, branches),) = variants.items()
    if not (isinstance(axis, str) and axis.isidentifier()):
        print(
            f"[invalid] {source}: variants axis name {axis!r} must be a string "
            "identifier (it becomes an aggregation axis / `_env` key)",
            file=sys.stderr,
        )
        return None
    if not isinstance(branches, dict) or not branches:
        print(
            f"[invalid] {source}: variants axis {axis!r} must be a non-empty mapping "
            "of {label: preset_path}",
            file=sys.stderr,
        )
        return None

    merged: list[dict] = []
    for label, ref_path in branches.items():
        if not (isinstance(label, str) and label and "/" not in label and label not in (".", "..")):
            print(
                f"[invalid] {source}: variants.{axis} label {label!r} must be a "
                "non-empty path-safe string (it prefixes each run's log_dir)",
                file=sys.stderr,
            )
            return None
        if not isinstance(ref_path, str):
            print(
                f"[invalid] {source}: variants.{axis}.{label} must be a preset path "
                f"string, got {type(ref_path).__name__}",
                file=sys.stderr,
            )
            return None
        path = Path(ref_path)
        if not path.is_absolute():
            path = Path(source).parent / path  # resolve relative to the manifest
        if not path.is_file():
            print(
                f"[invalid] {source}: variants.{axis}.{label} -> {ref_path!r} not found",
                file=sys.stderr,
            )
            return None
        try:
            ref = _apply_overrides(_load_preset(path), overrides)
        except PresetError as exc:
            print(f"[invalid] {source}: variants.{axis}.{label} -> {exc}", file=sys.stderr)
            return None
        ref.pop("analyze_subjects", None)  # manifest-level only; ref-level ignored
        cands = _expand_preset(ref, schema, ref_path, axis=axis, label=str(label))
        if cands is None:
            return None
        merged.extend(cands)
    return merged


def _apply_energy_policy(
    flag: bool | None,
    preset_values: list[bool | None],
    preset_paths: list[str],
) -> bool:
    """Resolve the energy policy for this batch and record it for the workers.

    Order: an explicit `--energy`/`--no-energy` wins, else the preset's `energy:`
    key, else off. Off is the default because the NVML window is a second
    ~500 ms loop per spec -- on a clean tp4/ep4 fill it cost more than the timing
    it accompanies.

    "Else off" is left to ``energy_enabled()``'s own default rather than settled
    here, so that an exported ``VIBESIM_PROFILE_ENERGY`` still has a vote when
    nothing in the invocation states a policy. Settling it unconditionally meant
    ``VIBESIM_PROFILE_ENERGY=1 python -m launcher preset.yaml`` measured no
    energy, and the CLI already guards the same way.

    The policy is process state, not a signature parameter, because the profiler
    that honours it runs in a worker subprocess (sometimes a container) several
    frames below here. Turning it on also turns on the requirement that every
    row the simulator consumes actually carries energy, so a cache filled
    without it fails loudly instead of reporting zero joules.

    A batch shares one process and therefore one policy, so presets that
    disagree are an error rather than a silent last-wins.
    """

    from profiling.profilers.energy import set_energy_enabled, set_require_measured_energy

    if flag is None:
        stated = {value for value in preset_values if value is not None}
        if len(stated) > 1:
            print(
                "[invalid] presets disagree on `energy:` "
                f"({', '.join(sorted(str(v) for v in stated))}) and one batch shares "
                f"one measurement policy: {', '.join(preset_paths)}. Pass --energy or "
                "--no-energy to settle it, or split the batch.",
                file=sys.stderr,
            )
            return False
        for value in stated:
            if not isinstance(value, bool):
                print(
                    f"[invalid] `energy:` must be true or false, got {value!r}",
                    file=sys.stderr,
                )
                return False
        if not stated:
            return True
        enabled = stated.pop()
    else:
        enabled = flag

    set_energy_enabled(enabled)
    set_require_measured_energy(enabled)
    return True


def list_params(argv: list[str]) -> int:
    """`list-params`: dump the Rust-authoritative schema of the built binary."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m launcher list-params",
        description="Print the simulator's parameter schema (JSON, or a table with --human).",
    )
    parser.add_argument("--human", action="store_true", help="Print a readable table.")
    parser.add_argument(
        "--build-type", default="release", help="Cargo profile of the schema (default: release)."
    )
    args = parser.parse_args(argv)
    try:
        schema = load_schema(args.build_type)
    except SchemaNotFound as exc:
        sys.exit(str(exc))
    _print_params_table(schema, args.human, args.build_type)
    return 0


def _raise_open_file_limit() -> None:
    """Lift the soft RLIMIT_NOFILE to the hard limit. A sweep holds a lease
    file, logs and pipes per run in flight; at --parallelism 200+ the common
    1024 soft limit runs out ("Too many open files") and kills the launcher
    mid-sweep."""
    try:
        import resource
    except ImportError:
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = hard if hard != resource.RLIM_INFINITY else 1 << 20
    if soft != resource.RLIM_INFINITY and soft < want:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        except (ValueError, OSError):
            pass


def main(argv: list[str] | None = None) -> int:
    _raise_open_file_limit()
    return dispatch(list(sys.argv[1:] if argv is None else argv), simulation=run_simulation)


@dataclass(frozen=True)
class SimulationPlan:
    """A validated simulation batch, ready to run here or ship (`launcher/remote`)."""

    candidates: list[dict]
    # The last preset loaded, as `metadata.write_shared_metadata` records it.
    preset: dict
    schema: Registry
    analyze_subjects: list[str] | None


def _built_schema(args) -> Registry:
    # INV-8 / design §1.2.3: the single shared build per batch. Building also
    # runs `list-params` → deployment_schema.json (§1.2.7), so this is what
    # guarantees the load_schema below reads a schema matching the just-built
    # binary — there is no read-without-build path for a run (including dry-run,
    # which still validates/expands against the schema).
    from .exec import cargo_build

    if args.rebuild_trace_cache:
        from .cache_build import TRACE_CACHE_REBUILD_ENV

        os.environ[TRACE_CACHE_REBUILD_ENV] = "1"
    if not cargo_build(args.build_type, build_analyzer=not args.no_analyze):
        sys.exit("launcher preparation failed (see stage-specific error above)")

    try:
        return load_schema(args.build_type)
    except SchemaNotFound as exc:
        sys.exit(str(exc))


def plan_simulation(args) -> SimulationPlan | int:
    """Build, then load, expand and validate every preset of the batch.

    Returns the plan, or the exit code after printing why there is none.
    """
    schema = _built_schema(args)
    stems = [Path(path).stem for path in args.presets]
    if len(args.presets) > 1 and len(set(stems)) != len(stems):
        print(
            f"[invalid] presets in one batch need distinct file names: {stems}",
            file=sys.stderr,
        )
        return 2
    all_candidates: list[dict] = []
    last_preset: dict = {}
    analyze_subjects: list[str] | None = None
    preset_energy: list[bool | None] = []
    for preset_path in args.presets:
        try:
            preset = _load_preset(Path(preset_path))
        except PresetError as exc:
            print(f"[invalid] {preset_path}: {exc}", file=sys.stderr)
            return 2
        preset = _apply_overrides(preset, args.override)
        # `analyze_subjects` is a launcher-only key (which post-run analyzer
        # subjects to render). Pop it BEFORE schema validation / sweep expansion
        # so it never reaches the simulator CLI; omit = all applicable subjects.
        # `energy` is launcher-only measurement policy with no RunConfig field,
        # so it is popped here for the same reason as `analyze_subjects`: past
        # this point the tree is the simulator's payload.
        preset_energy.append(preset.pop("energy", None))
        subjects = preset.pop("analyze_subjects", None)
        if subjects is not None:
            if not (isinstance(subjects, list) and all(isinstance(s, str) for s in subjects)):
                print(
                    f"[invalid] {preset_path}: analyze_subjects must be a list of "
                    f"strings, got {subjects!r}",
                    file=sys.stderr,
                )
                return 2
            analyze_subjects = subjects
        last_preset = preset

        # A `variants` manifest (no `deployment:`) selects among whole preset files
        # along one named axis; otherwise it is an ordinary config preset.
        if "variants" in preset and "deployment" not in preset:
            cands = _expand_manifest(preset, schema, preset_path, args.override)
        else:
            cands = _expand_preset(preset, schema, preset_path)
        if cands is None:
            return 2
        if len(args.presets) > 1:
            # A batch of presets is one experiment: the file is its own axis, so
            # runs from different presets never share a manifest coordinate.
            for cand in cands:
                env = cand.setdefault("_env", {})
                if BATCH_PRESET_AXIS in env:
                    print(
                        f"[invalid] {preset_path}: sweep name {BATCH_PRESET_AXIS!r} collides "
                        "with the batch's preset axis; rename it",
                        file=sys.stderr,
                    )
                    return 2
                env[BATCH_PRESET_AXIS] = Path(preset_path).stem
        all_candidates.extend(cands)

    if not _apply_energy_policy(args.energy, preset_energy, args.presets):
        return 2

    # A JSON report owns stdout; the plan line is a diagnostic there.
    plan_stream = (
        sys.stderr
        if getattr(args, "kv_report_json", False) or getattr(args, "weight_report_json", False)
        else sys.stdout
    )
    print(
        f"[plan] {len(all_candidates)} run(s) across {len(args.presets)} preset(s)",
        file=plan_stream,
    )
    if not all_candidates:
        sys.exit(
            "no runs after expansion — an empty sweep dim or constraints that reject "
            "every combination"
        )
    if not validate_unique_log_dirs(all_candidates):
        return 2
    if not validate_distinct_configs(all_candidates):
        return 2

    # Backend-map gate (compiler front-end): for every candidate carrying a
    # `backends` block, enumerate its kernels + check the map — unknown role,
    # strict coverage, or a backend incompatible with the role's dtype. No-op when
    # no candidate has backends. Grouped by structure, so a backend-only sweep
    # enumerates once.
    from .backends import BackendEnumError, validate_backends_for_candidates

    try:
        backend_errors = validate_backends_for_candidates(all_candidates, args.build_type)
    except BackendEnumError as exc:
        print(f"[invalid] backend enumeration failed: {exc}", file=sys.stderr)
        return 2
    for err in backend_errors:
        print(f"[invalid] backends: {err}", file=sys.stderr)
    if backend_errors:
        return 2

    # --profile records one representative run; perf on a parallel sweep is
    # meaningless. Enforce a single expanded candidate (skill operate-profile-sim-speed).
    if args.profile and len(all_candidates) != 1:
        sys.exit(
            f"--profile requires exactly one run, but the preset expands to "
            f"{len(all_candidates)}; narrow it (e.g. via --override) to a single run"
        )

    return SimulationPlan(all_candidates, last_preset, schema, analyze_subjects)


def parse_simulation_args(argv: list[str]):
    args = _build_argparse().parse_intermixed_args(argv)
    if not args.presets:
        sys.exit(
            "no preset given; usage: python -m launcher PRESET.yaml|json [...] "
            "(or choose timing-predict, kernel-profile, alignment, or list-params)"
        )
    return args


def run_simulation(argv: list[str]) -> int:
    """The default mode: run or sweep simulation presets."""
    args = parse_simulation_args(argv)
    if args.emit_backends is not None:
        return _emit_backends(args, _built_schema(args))
    plan = plan_simulation(args)
    if isinstance(plan, int):
        return plan
    all_candidates = plan.candidates
    last_preset, schema, analyze_subjects = plan.preset, plan.schema, plan.analyze_subjects

    if args.dry_run:
        for candidate in all_candidates:
            print(json.dumps(strip_internal(candidate), default=str))
        return 0

    if args.cache_report:
        from .cache_build import report_cache_coverage

        return report_cache_coverage(all_candidates, schema, args.build_type)

    if args.export_missing is not None:
        from .cache_build import export_missing_work

        return export_missing_work(all_candidates, schema, args.export_missing, args.build_type)

    if args.kv_report or args.kv_report_json:
        from .kv_report import report_kv_cache

        return report_kv_cache(all_candidates, args.build_type, as_json=args.kv_report_json)

    if args.weight_report or args.weight_report_json:
        from .weight_report import report_weights

        return report_weights(all_candidates, args.build_type, as_json=args.weight_report_json)

    if args.profile:
        from .exec import perf_available

        if not perf_available():
            sys.exit("--profile needs the `perf` CLI on PATH (install linux-perf / perf)")

    # Defer importing sweep (and its asyncio/subprocess deps) until we launch.
    from .sweep import run_single, run_sweep

    if len(all_candidates) == 1:
        ok = run_single(
            all_candidates[0],
            last_preset,
            schema,
            args.build_type,
            refresh=args.refresh,
            profile=args.profile,
            profile_freq=args.profile_freq,
            analyze=not args.no_analyze,
            analyze_subjects=analyze_subjects,
            plot=not args.no_plot,
        )
        return 0 if ok else 1
    return run_sweep(
        all_candidates,
        last_preset,
        schema,
        args.build_type,
        refresh=args.refresh,
        **({"parallelism": args.parallelism} if args.parallelism else {}),
        analyze=not args.no_analyze,
        analyze_subjects=analyze_subjects,
        plot=not args.no_plot,
        order=args.order,
    )


if __name__ == "__main__":
    raise SystemExit(main())
