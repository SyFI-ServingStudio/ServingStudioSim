"""Weight report over a preset — `launcher <preset> --weight-report[-json]`.

Runs the binary's `weights` subcommand, which builds each pool group's arch
structure only (no Python, profile.db or GPU) and prints its weights layer by
layer and part by part: parameters and bytes at the served precision, active
parameters per token, each layer's attention and how it differs from the
majority layer, per-GPU bytes, and the inputs of per-step weight reads against
the decode batch. Only the deployment and each group's GPU, replica count and
arch reach the report, so candidates differing elsewhere (workload, io,
worker) share one run of the binary; identical reports print once, under every
run's log_dir. Same shape and plumbing as `kv_report.py`.
"""

from __future__ import annotations

import json

from .kv_report import report_structure
from .schema import strip_internal


def weight_report_key(config: dict) -> str:
    """The part of a config that can change its weight report, as a stable string."""
    config = strip_internal(config)
    pools = {
        name: [
            {key: group.get(key) for key in ("gpu", "replicas", "arch")}
            for group in pool.get("groups", [])
        ]
        for name, pool in (config.get("pools") or {}).items()
    }
    return json.dumps(
        {"deployment": config.get("deployment"), "pools": pools}, sort_keys=True, default=str
    )


def group_by_weight_report(param_sets: list[dict]) -> list[list[dict]]:
    """Candidates grouped by `weight_report_key`, in first-seen order."""
    groups: dict[str, list[dict]] = {}
    for config in param_sets:
        groups.setdefault(weight_report_key(config), []).append(config)
    return list(groups.values())


def report_weights(
    param_sets: list[dict], build_type: str = "release", *, as_json: bool = False
) -> int:
    """Print the weight report of every distinct candidate (JSON with `as_json`).
    Returns a process exit code: 0 iff every report was built."""
    return report_structure(
        param_sets,
        build_type,
        subcommand="weights",
        groups=group_by_weight_report(param_sets),
        document_key="weights",
        name="weight-report",
        as_json=as_json,
    )
