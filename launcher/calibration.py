"""The `calibration:` block of a preset: which machine a simulation is fitted to.

A simulator run reproduces one machine's measurements, not "a B200": the same
checkpoint served by the same vLLM commit ran up to 17 % faster on one B200
host than on another at long contexts. A preset therefore says which machine
(a *track*) its `gpu_time_multiplier` and its tolerances were fitted against,
and the launcher prints and records it on every run.

    calibration:
      recorded_on: {host: lor-b200-vm, gpu: NVIDIA B200, driver: 620.70.10}
      fitted: {sim_commit: 09a3cf9e, date: 2026-12-18}
      gpu_time_multiplier:                # the pack's `Calibrated` shape
        value: 1.0
        status: measured                  # measured | provisional
        derived_from: how the value was obtained
        evidence: optional pointer
      shapes:
        chat:
          status: calibrated              # calibrated | uncalibrated
          reference:
            id: T7                        # short label the banner prints
            path: lor-b200-handoff/results/T7
            runs: {replayssm_off: [chat_off_1, ...], replayssm_on: [chat_replay_1]}
          tolerance:                      # per mode: bands over concurrency
            replayssm_off:
              - {concurrency: [1, 32], pct: 4.5, basis: same_machine}
              - {concurrency: [64, null], pct: 2.5, basis: same_machine}
            replayssm_on:
              - {concurrency: [1, null], pct: null, basis: not_measured}
        ctx8k:
          status: uncalibrated
          reason: why there is no reference

The names follow the alignment packs (`recorded_on`, and the `value` / `status`
/ `derived_from` / `evidence` shape of a calibrated field,
`alignment_campaign.pack`). A preset without the block is uncalibrated for its
model. When the block is present, `worker.gpu_time_multiplier` comes from it
and a worker that also sets one is an error: one number, one provenance.
Unknown or misspelled keys fail at load, as in a pack.

Where it is read: `launcher.__main__.expand_preset` (single runs and sweeps),
`public_api.sim_preset.load` (the public site's deployments).
"""

from __future__ import annotations

import copy
from typing import Any

BLOCK = "calibration"
#: Key a candidate carries the parsed block under (launcher-internal, never
#: written to the simulator's config).
CANDIDATE_KEY = "_calibration"

UNCALIBRATED_LINE = "UNCALIBRATED for this model"

SHAPE_STATUSES = frozenset({"calibrated", "uncalibrated"})
MULTIPLIER_STATUSES = frozenset({"measured", "provisional"})
#: ReplaySSM off / on. Not `off` / `on`: YAML 1.1 reads those keys as booleans.
MODES = ("replayssm_off", "replayssm_on")
TOLERANCE_BASES = frozenset({"same_machine", "pooled", "not_measured"})


class CalibrationError(ValueError):
    """A `calibration:` block that does not describe a machine track."""


def _mapping(value: Any, keys: dict[str, bool], where: str) -> dict:
    """`value` as a mapping whose keys are exactly `keys` (name -> required)."""
    if not isinstance(value, dict):
        raise CalibrationError(f"{where}: expected a mapping, got {value!r}")
    unknown = sorted(set(value) - set(keys))
    if unknown:
        raise CalibrationError(f"{where}: unknown key(s) {unknown}; allowed {sorted(keys)}")
    missing = sorted(key for key, required in keys.items() if required and key not in value)
    if missing:
        raise CalibrationError(f"{where}: missing required key(s) {missing}")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CalibrationError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _number(value: Any, where: str, *, positive: bool = True) -> float:
    if type(value) not in (int, float) or (positive and not value > 0):
        raise CalibrationError(f"{where}: expected a positive number, got {value!r}")
    return float(value)


def _concurrency(value: Any, where: str) -> list:
    """`[lo, hi]`, `hi` null for "and up"."""
    ok = isinstance(value, list) and len(value) == 2
    ok = ok and type(value[0]) is int and value[0] >= 1
    ok = ok and (value[1] is None or (type(value[1]) is int and value[1] >= value[0]))
    if not ok:
        raise CalibrationError(f"{where}: expected [lo, hi] (hi may be null), got {value!r}")
    return list(value)


def _tolerance(value: Any, where: str) -> dict[str, list[dict]]:
    bands = _mapping(value, {mode: False for mode in MODES}, where)
    out: dict[str, list[dict]] = {}
    for mode, entries in bands.items():
        if not isinstance(entries, list) or not entries:
            raise CalibrationError(f"{where}.{mode}: expected a non-empty list of bands")
        parsed = []
        for i, entry in enumerate(entries):
            at = f"{where}.{mode}[{i}]"
            _mapping(entry, {"concurrency": True, "pct": True, "basis": True}, at)
            basis = entry["basis"]
            if basis not in TOLERANCE_BASES:
                raise CalibrationError(f"{at}.basis: one of {sorted(TOLERANCE_BASES)}, got {basis!r}")
            pct = entry["pct"]
            if basis == "not_measured":
                if pct is not None:
                    raise CalibrationError(f"{at}: a not_measured band has pct null, got {pct!r}")
            else:
                pct = _number(pct, f"{at}.pct")
            parsed.append(
                {
                    "concurrency": _concurrency(entry["concurrency"], f"{at}.concurrency"),
                    "pct": pct,
                    "basis": basis,
                }
            )
        out[mode] = parsed
    return out


def _reference(value: Any, where: str) -> dict:
    ref = _mapping(value, {"id": True, "path": True, "runs": True, "notes": False}, where)
    runs = _mapping(ref["runs"], {mode: False for mode in MODES}, f"{where}.runs")
    if not runs:
        raise CalibrationError(f"{where}.runs: name the runs of at least one mode")
    parsed_runs = {}
    for mode, ids in runs.items():
        if not isinstance(ids, list) or not ids:
            raise CalibrationError(f"{where}.runs.{mode}: expected a non-empty list of run ids")
        parsed_runs[mode] = [_text(i, f"{where}.runs.{mode}[]") for i in ids]
    out = {
        "id": _text(ref["id"], f"{where}.id"),
        "path": _text(ref["path"], f"{where}.path"),
        "runs": parsed_runs,
    }
    if "notes" in ref:
        out["notes"] = _text(ref["notes"], f"{where}.notes")
    return out


def _shape(value: Any, where: str) -> dict:
    if isinstance(value, dict) and value.get("status") == "uncalibrated":
        _mapping(value, {"status": True, "reason": True}, where)
        return {"status": "uncalibrated", "reason": _text(value["reason"], f"{where}.reason")}
    _mapping(value, {"status": True, "reference": True, "tolerance": True, "excluded": False}, where)
    if value["status"] not in SHAPE_STATUSES:
        raise CalibrationError(f"{where}.status: one of {sorted(SHAPE_STATUSES)}, got {value['status']!r}")
    out = {
        "status": "calibrated",
        "reference": _reference(value["reference"], f"{where}.reference"),
        "tolerance": _tolerance(value["tolerance"], f"{where}.tolerance"),
    }
    if "excluded" in value:
        excluded = value["excluded"]
        if not isinstance(excluded, list) or not all(isinstance(e, str) for e in excluded):
            raise CalibrationError(f"{where}.excluded: expected a list of strings")
        out["excluded"] = list(excluded)
    return out


def parse(block: Any, where: str = BLOCK) -> dict:
    """Validate one `calibration:` block and return it normalized (plain data,
    JSON-ready). Raises :class:`CalibrationError` naming the first problem."""
    top = _mapping(
        block,
        {"recorded_on": True, "fitted": True, "gpu_time_multiplier": True, "shapes": True},
        where,
    )
    recorded = _mapping(
        top["recorded_on"], {"host": True, "gpu": True, "driver": True}, f"{where}.recorded_on"
    )
    fitted = _mapping(top["fitted"], {"sim_commit": True, "date": True}, f"{where}.fitted")
    mult = _mapping(
        top["gpu_time_multiplier"],
        {"value": True, "status": True, "derived_from": True, "evidence": False},
        f"{where}.gpu_time_multiplier",
    )
    if mult["status"] not in MULTIPLIER_STATUSES:
        raise CalibrationError(
            f"{where}.gpu_time_multiplier.status: one of {sorted(MULTIPLIER_STATUSES)}, "
            f"got {mult['status']!r}"
        )
    shapes = top["shapes"]
    if not isinstance(shapes, dict) or not shapes:
        raise CalibrationError(f"{where}.shapes: expected a non-empty mapping")
    out = {
        "recorded_on": {k: _text(str(v), f"{where}.recorded_on.{k}") for k, v in recorded.items()},
        "fitted": {k: _text(str(v), f"{where}.fitted.{k}") for k, v in fitted.items()},
        "gpu_time_multiplier": {
            "value": _number(mult["value"], f"{where}.gpu_time_multiplier.value"),
            "status": mult["status"],
            "derived_from": _text(mult["derived_from"], f"{where}.gpu_time_multiplier.derived_from"),
            **({"evidence": _text(mult["evidence"], f"{where}.gpu_time_multiplier.evidence")}
               if "evidence" in mult else {}),
        },
        "shapes": {
            _text(name, f"{where}.shapes key"): _shape(shape, f"{where}.shapes.{name}")
            for name, shape in shapes.items()
        },
    }
    return out


def apply_multiplier(preset: dict, calibration: dict, where: str = BLOCK) -> dict:
    """A copy of `preset` whose every worker carries the block's
    `gpu_time_multiplier`. A worker that sets its own is an error. Pools of the
    public sim shape and of a run config share the `pools.<role>.groups[].worker`
    path, so one walk serves both."""
    out = copy.deepcopy(preset)
    value = calibration["gpu_time_multiplier"]["value"]
    for role, pool in (out.get("pools") or {}).items():
        for group in (pool or {}).get("groups") or []:
            worker = group.get("worker") if isinstance(group, dict) else None
            if not isinstance(worker, dict):
                continue
            if "gpu_time_multiplier" in worker:
                raise CalibrationError(
                    f"pools.{role}: worker sets gpu_time_multiplier, but {where} owns it "
                    f"(gpu_time_multiplier.value {value}); remove it from the worker"
                )
            worker["gpu_time_multiplier"] = value
    return out


def split(preset: dict) -> tuple[dict, dict | None]:
    """`(preset without its block and with the multiplier applied, parsed
    block)`; the input is not changed. Without a block, the preset itself."""
    if BLOCK not in preset:
        return preset, None
    calibration = parse(preset[BLOCK])
    rest = {k: v for k, v in preset.items() if k != BLOCK}
    return apply_multiplier(rest, calibration), calibration


# ── rendering ───────────────────────────────────────────────────────────────


def _band(entry: dict, first: bool, last: bool) -> str:
    lo, hi = entry["concurrency"]
    if hi is None:
        where = f"c>={lo}"
    elif lo == 1:
        where = f"c<={hi}"
    else:
        where = f"c{lo}-{hi}"
    if entry["pct"] is None:
        return f"n/m {where}"
    return f"±{entry['pct']:g}% {where}"


def _tolerance_text(tolerance: dict[str, list[dict]]) -> str:
    """The ReplaySSM-off bands, then a note for a mode whose band is not measured."""
    bands = tolerance.get(MODES[0]) or next(iter(tolerance.values()))
    text = " / ".join(_band(e, i == 0, i == len(bands) - 1) for i, e in enumerate(bands))
    unmeasured = [
        mode
        for mode, entries in tolerance.items()
        if mode != MODES[0] and all(e["basis"] == "not_measured" for e in entries)
    ]
    if unmeasured:
        text += f" ({'/'.join(m.removeprefix('replayssm_') for m in unmeasured)} tol not measured)"
    return text


def banner(calibration: dict | None) -> list[str]:
    """The lines the launcher prints at run start: one `Calibrated for:` line,
    plus one naming the uncalibrated shapes; `UNCALIBRATED for this model`
    without a block."""
    if calibration is None:
        return [UNCALIBRATED_LINE]
    rec, fit = calibration["recorded_on"], calibration["fitted"]
    shapes = calibration["shapes"]
    done = {n: s for n, s in shapes.items() if s["status"] == "calibrated"}
    refs = " + ".join(f"{s['reference']['id']} {n}" for n, s in done.items()) or "none"
    tol = ", ".join(f"{n} {_tolerance_text(s['tolerance'])}" for n, s in done.items())
    mult = calibration["gpu_time_multiplier"]
    head = (
        f"Calibrated for: {rec['host']} ({rec['gpu']}, driver {rec['driver']}; ref {refs}; "
        f"gpu_time_multiplier {mult['value']:.3f} fitted at {fit['sim_commit']} on {fit['date']}"
    )
    if mult["status"] == "provisional":
        head += " PROVISIONAL"
    head += f"; tol {tol})" if tol else ")"
    lines = [head]
    missing = {n: s["reason"] for n, s in shapes.items() if s["status"] != "calibrated"}
    if missing:
        lines.append(
            "  UNCALIBRATED shapes: " + "; ".join(f"{n} ({reason})" for n, reason in missing.items())
        )
    return lines


def record(calibration: dict | None) -> dict:
    """The document run metadata carries: the full block, or the statement that
    the model has none."""
    if calibration is None:
        return {"calibrated": False, "banner": [UNCALIBRATED_LINE]}
    return {"calibrated": True, "banner": banner(calibration), "calibration": calibration}
