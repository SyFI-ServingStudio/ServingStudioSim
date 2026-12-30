"""``POST /predict``: one deployment's time for a reader's batches.

Each request is one ``launcher timing-predict`` run (``run_one``) of the
member's block, as the index built it (captures resolved, every param filled),
with the reader's cases. By default it is not analyzed and its directory is
removed once read. With ``analyze`` it is the launcher's standard analyzed
prediction (no plots) in its own directory under the service's runs directory,
which the Analyzer serves by ``prediction_id`` for Read more, until the service
removes it (:func:`prune`). The service sets ``SERVINGSTUDIO_NO_GPU``, so a row a
case needs and profile.db lacks fails the request with the step that would have
needed a GPU, instead of profiling it. Nothing writes profile.db.

The answer is per case, per section: the total, the cost tree with each node's
time as the Analyzer reads it (``analyze gen-iter-breakdown``), and each slot's
backend and coverage by the slot index of :meth:`DeploymentIndex.tree`. Beside
the cases, ``kernel_time_share`` is the Analyzer's ``kernel-time-share`` over
all of them: every slot name's time, its layers summed, critical path only,
largest first, and their sums by kernel kind (``kinds``). A run that is not
analyzed runs only these two
(``--analyzer-essential-only``).

:func:`missing_specs` asks the same launcher entry, as a dry run, which profile.db
rows the member's kernels lack; a member that lacks any is not predictable.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from launcher import timing_predict as launcher
from launcher.exec import ERROR_JSON, binary_error, binary_too_long
from profiling.gpu_policy import GPU_DISABLED_MARKER
from public_api.deployments import Member

MAX_CASES = 64
# The simulator's `MAX_DECODE_REQUESTS` (simulator/commands/timing_predict.rs): the
# most decode requests one group holds. Checked here too, so a huge
# `decode_count` is refused before the binary starts.
MAX_DECODE_REQUESTS = 65_536
# A drafting member's default share of drafted tokens a verify step accepts.
DEFAULT_ACCEPTED_DRAFT_FRACTION = 0.5


class Refused(ValueError):
    """Input the simulator refuses; the message is its own. ``too_long`` is
    the limit and counts it gives for a request too long for its pool or arch
    (:func:`launcher.exec.binary_too_long`), else None."""

    def __init__(self, message: str, too_long: dict | None = None):
        super().__init__(message)
        self.too_long = too_long


class BadCases(Refused):
    """Cases the simulator rejects."""


class NotPredictable(RuntimeError):
    """The member or a case needs profile.db rows that are not measured."""


def _cause(error: str | None, log: str, *directories: Path) -> str:
    """The binary's error (``--error-json``), or the end of its ``log`` when it
    wrote none (a panic), with the paths under ``directories`` (the run's own)
    cut out."""
    cause = error or log.strip()[-2000:]
    for directory in directories:
        cause = cause.replace(f"{directory}/", "")
    return cause


def missing_by_role(report: dict) -> dict[str, int]:
    """A dry run's ``--report-json`` document as the rows lacking, ``{kernel
    role: count}``; a role that lacks none is left out."""
    missing: dict[str, int] = {}
    for kernel in report["kernels"]:
        if kernel["missing"]:
            missing[kernel["name"]] = missing.get(kernel["name"], 0) + kernel["missing"]
    return missing


def _write_config(member: Member, cases: list, directory: Path, log_dir: Path) -> Path:
    """A ``timing-predict`` config for ``member`` and ``cases`` in ``directory``."""
    (directory / "cases.json").write_text(json.dumps(cases))
    config = directory / "timing_predict.json"
    config.write_text(
        json.dumps(
            {
                "arch": {member.predict["selector"]: member.block["arch"]},
                "gpu": member.gpu,
                "log_dir": str(log_dir),
                "cases_file": str(directory / "cases.json"),
            }
        )
    )
    return config


def _probe_case(shape: dict) -> dict:
    """The smallest valid case of a member's prediction shape: one decode
    request per group (one token per group for a layer-wise FFN)."""
    groups = shape["groups"]
    if shape["selector"] == "ffn":
        return {"tokens_per_group": [1] * groups}
    if shape["selector"] == "speculative_iter":
        width = shape["query_width"]
        return {"groups": [{"decode_requests": [[width, width]]}] * groups}
    return {"groups": [{"decode_kv_lens": [1]}] * groups}


def missing_specs(member: Member, build_type: str = "release") -> dict[str, int]:
    """The profile.db rows ``member``'s kernels need and profile.db lacks, as
    ``{role: count}`` by the kernel's dotted role; empty when every one is
    measured."""
    if member.error or member.predict is None:
        raise NotPredictable(f"{member.preset} {member.params} does not build: {member.error}")
    with tempfile.TemporaryDirectory(prefix="public-dry-run-") as directory:
        scratch = Path(directory)
        config = _write_config(member, [_probe_case(member.predict)], scratch, scratch / "out")
        output, report, error = launcher.dry_run_report(config, build_type)
    if report is None:
        raise RuntimeError(f"{member.preset} {member.params}: {_cause(error, output, scratch)}")
    return missing_by_role(report)


def query_case(shape: dict, fields: dict, query: dict[str, str]) -> dict:
    """The one case ``GET /predict``'s ``query`` spells for a member of
    prediction ``shape``, by ``fields``, its selector's ``case_fields`` entry.

    Each value is spelled by its field's type: ``int`` as ``512``, ``int_list``
    as ``1,2,3``, ``int_pair_list`` as ``0:512,128:64``. A ``groups`` field
    describes every group alike; a ``case`` field the case itself."""
    (scope, specs), *rest = fields.items()
    if rest or scope not in ("groups", "case"):
        raise RuntimeError(f"unknown case shape {sorted(fields)}")
    values = {}
    for spec in specs:
        name = spec["name"]
        if name not in query:
            continue
        text = query[name]
        try:
            if spec["type"] == "int":
                values[name] = int(text)
            elif spec["type"] == "int_list":
                values[name] = [int(x) for x in text.split(",")]
            elif spec["type"] == "int_pair_list":
                values[name] = [
                    [int(a), int(b)] for a, b in (p.split(":") for p in text.split(","))
                ]
            else:
                raise BadCases(f"{name} ({spec['type']}) can be given only by POST /predict")
        except ValueError:
            raise BadCases(f"{name}={text!r} is not a {spec['type']}") from None
    if not values:
        raise BadCases(f"give at least one of {[s['name'] for s in specs]}")
    if scope == "case":
        return values
    return {"groups": [values] * shape["groups"]}


def draft_tokens(member: Member) -> int | None:
    """The drafts a speculative member verifies per decode request (its
    preset's ``draft_tokens``); None for a member that does not draft."""
    shape = member.predict or {}
    if shape.get("selector") != "speculative_iter":
        return None
    return shape["query_width"] - 1


def accepted_draft_fraction(member: Member, fraction: float | None) -> float | None:
    """The share of drafted tokens a verify step accepts on ``member``:
    ``fraction``, else :data:`DEFAULT_ACCEPTED_DRAFT_FRACTION`, for a member
    that drafts; None for one that does not, which refuses a ``fraction``."""
    if draft_tokens(member) is None:
        if fraction is not None:
            raise BadCases(
                f"{member.preset} does not draft: accepted_draft_fraction applies "
                "only to a speculative member"
            )
        return None
    if fraction is None:
        return DEFAULT_ACCEPTED_DRAFT_FRACTION
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise BadCases(f"accepted_draft_fraction {fraction!r} is not a number")
    if not 0.0 <= fraction <= 1.0:
        raise BadCases(f"accepted_draft_fraction {fraction} must be in [0, 1]")
    return float(fraction)


def speculative(draft_tokens: int, fraction: float, iteration_ms: float | None) -> dict:
    """What one verify step yields a decode request that accepts ``fraction``
    of its ``draft_tokens`` drafts on average: ``tokens_per_step``, the
    accepted drafts plus the token the step samples itself, and
    ``decode_tpot_ms``, the step's ``iteration_ms`` over them (None for a case
    with no decode request)."""
    tokens_per_step = 1.0 + fraction * draft_tokens
    return {
        "draft_tokens": draft_tokens,
        "accepted_draft_fraction": fraction,
        "tokens_per_step": tokens_per_step,
        "decode_tpot_ms": None if iteration_ms is None else iteration_ms / tokens_per_step,
    }


def _check_decode_requests(cases: list) -> None:
    """Refuse a group of more than :data:`MAX_DECODE_REQUESTS` decode requests,
    by ``decode_count`` or by list. Other malformed input is the simulator's to
    refuse."""
    for index, case in enumerate(cases):
        groups = case.get("groups") if isinstance(case, dict) else None
        for group in groups if isinstance(groups, list) else []:
            if not isinstance(group, dict):
                continue
            count = group.get("decode_count")
            sizes = [count] if isinstance(count, int) and not isinstance(count, bool) else []
            for name in ("decode_kv_lens", "decode_requests"):
                if isinstance(group.get(name), list):
                    sizes.append(len(group[name]))
            if any(size > MAX_DECODE_REQUESTS for size in sizes):
                raise BadCases(
                    f"case {index}: {max(sizes)} decode requests in one group; "
                    f"at most {MAX_DECODE_REQUESTS}"
                )


def _has_decode(case: Any) -> bool:
    """Whether a ``speculative_iter`` case has a decode request in any group."""
    groups = case.get("groups", []) if isinstance(case, dict) else []
    return any(
        isinstance(group, dict)
        and (group.get("decode_requests") or (group.get("decode_count") or 0) > 0)
        for group in groups
    )


def prune(runs_dir: Path, keep_seconds: float) -> None:
    """Remove the predictions older than ``keep_seconds``."""
    cutoff = time.time() - keep_seconds
    for run in runs_dir.iterdir() if runs_dir.is_dir() else []:
        if run.is_dir() and run.stat().st_mtime < cutoff:
            shutil.rmtree(run, ignore_errors=True)


def predict(
    runs_dir: Path,
    member: Member,
    cases: list,
    build_type: str = "release",
    *,
    analyze: bool = False,
    fraction: float | None = None,
) -> dict:
    """Cost ``cases`` on ``member``: per case, its sections' times. With
    ``analyze``, the prediction is also analyzed (without plots) and kept in
    ``runs_dir`` for the Analyzer, and its ``prediction_id`` returned; without,
    it is removed once read.

    On a member that drafts, each case also gets ``speculative``
    (:func:`speculative`) at the accepted draft ``fraction``
    (:func:`accepted_draft_fraction`); a member that does not refuses one."""
    # The request's own input first, so a bad one answers 400 whatever the
    # member's rows; only whether the member drafts needs it built.
    if not isinstance(cases, list) or not cases:
        raise BadCases("cases must be a non-empty list")
    if len(cases) > MAX_CASES:
        raise BadCases(f"at most {MAX_CASES} cases per request")
    _check_decode_requests(cases)
    if member.error or member.predict is None:
        raise NotPredictable(f"{member.preset} {member.params} does not build: {member.error}")
    fraction = accepted_draft_fraction(member, fraction)
    if member.missing:
        raise NotPredictable(
            f"{member.preset} {member.params} lacks profile.db rows: "
            + ", ".join(f"{kind} {count}" for kind, count in sorted(member.missing.items()))
        )
    with tempfile.TemporaryDirectory(prefix="public-predict-") as directory:
        scratch = Path(directory)
        log_dir = runs_dir / uuid.uuid4().hex if analyze else scratch / "out"
        config = _write_config(member, cases, scratch, log_dir)
        try:
            run = launcher.run_one(
                config, build_type, "full" if analyze else "essential", render=False
            )
            if not asyncio.run(run):
                log = log_dir / "stdout.log"
                text = log.read_text(errors="replace") if log.exists() else ""
                error = log_dir / "raw" / ERROR_JSON
                cause = _cause(binary_error(error), text, scratch, log_dir)
                if GPU_DISABLED_MARKER in cause:
                    raise NotPredictable(cause)
                raise BadCases(cause, binary_too_long(error))
            prediction = _read(member, cases, log_dir)
        except BaseException:
            shutil.rmtree(log_dir, ignore_errors=True)
            raise
    if fraction is not None:
        drafts = draft_tokens(member)
        for case, out in zip(cases, prediction["cases"], strict=True):
            # A speculative case is one iteration: one `iter` row.
            (iteration,) = out["sections"]
            iteration_ms = iteration["total_ms"]
            out["speculative"] = speculative(
                drafts, fraction, iteration_ms if _has_decode(case) else None
            )
    if analyze:
        meta = json.loads((log_dir / "prediction.meta.json").read_text())
        prediction["prediction_id"] = meta["prediction_id"]
    return prediction


def _leaf_limits(log_dir: Path) -> tuple[dict[tuple, dict], str | None]:
    """Each row's per-leaf limits (`kernel-limits`), keyed like the cost_log rows,
    or none and why.

    Best-effort like the rest of the analysis: a prediction without the payload
    answers without `limits`, and says why in `limits_unavailable`."""
    path = log_dir / "payloads" / "kernel_limits_leaves.json"
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        return {}, f"kernel-limits payload unreadable ({error.__class__.__name__})"
    if not payload.get("available"):
        reason = payload.get("meta", {}).get("reason")
        return {}, reason or "kernel-limits unavailable"
    keys = ("pool_tag", "worker_id", "iter_id", "section", "layer")
    limits = {
        (row["iter_id"], row["section"], row["layer"]): {k: v for k, v in row.items() if k not in keys}
        for row in payload["rows"]
    }
    return limits, None


def _read(member: Member, cases: list, log_dir: Path) -> dict:
    """A finished prediction's times, per case and section, on ``member``'s tree."""
    raw = log_dir / "raw"
    manifest = json.loads((raw / "cost_manifest" / "worker_predict_0.json").read_text())
    table = pq.read_table(
        raw / "cost_log" / "worker_predict_0.parquet",
        columns=[
            "iter_id",
            "section",
            "layer",
            "total_time_ms",
            "energy_j",
            "slot_backend",
            "slot_coverage",
        ],
    )
    rows = table.to_pylist()
    # The simulator names the coverage bits and the no-backend value in the columns.
    flag_names = table.schema.field("slot_coverage").metadata[b"flags"].decode().split(",")
    no_backend = int(table.schema.field("slot_backend").metadata[b"none"])
    sections = {s["section"]: s for s in manifest["sections"]}
    # The Analyzer's tree per row (`analyze gen-iter-breakdown`): each node's
    # time for one call, scaled, and its share of the row's time.
    breakdown = {
        (tree["iter_id"], tree["section"], tree["layer"]): tree["nodes"]
        for tree in json.loads((log_dir / "payloads" / "iter_breakdown.json").read_text())[
            "iterations"
        ]
    }
    trees = {s["section"]: s for s in member.sections}
    limits, limits_unavailable = _leaf_limits(log_dir)
    out: list[dict] = [{"sections": []} for _ in cases]
    for row in rows:
        section = sections[row["section"]]
        tree = trees[row["section"]]
        # The run built the model the index built; a different tree means the
        # binary changed under the service.
        if [s["name"] for s in section["slots"]] != [s["name"] for s in tree["slots"]]:
            raise RuntimeError(f"{member.preset}: the predicted tree differs from the index's")
        flags: dict[str, list[int]] = {}
        for index, bits in enumerate(row["slot_coverage"]):
            for bit, name in enumerate(flag_names):
                if bits >> bit & 1:
                    flags.setdefault(name, []).append(index)
        out[row["iter_id"]]["sections"].append(
            {
                "section": row["section"],
                "layer": row["layer"],
                "total_ms": row["total_time_ms"],
                "energy_j": row["energy_j"],
                "nodes": breakdown[row["iter_id"], row["section"], row["layer"]],
                # null: the leaf did not run (`LeafMetrics::NO_BACKEND`), as an
                # inter-node transfer on one node.
                "slot_backend": [
                    None if b == no_backend else slot["backends"][b]
                    for slot, b in zip(tree["slots"], row["slot_backend"], strict=True)
                ],
                "coverage": flags,
                **(
                    {"limits": limits[row["iter_id"], row["section"], row["layer"]]}
                    if (row["iter_id"], row["section"], row["layer"]) in limits
                    else {}
                ),
            }
        )
    # The Analyzer's kernel ranking over every case (`kernel-time-share`).
    share = json.loads((log_dir / "payloads" / "kernel_time_share_composition.json").read_text())
    prediction = {"cases": out, "kernel_time_share": share["overall"]}
    if limits_unavailable:
        prediction["limits_unavailable"] = limits_unavailable
    return prediction
