#!/usr/bin/env python3
"""Cache fidelity for `mega_moe` (DeepGEMM fused EP MoE).

The cache is 3D over `(n_max, s, u)`: the busiest rank's token count, how
full the other ranks are, `s = (T - n_max) / ((ep - 1) n_max)` for group total
`T`, and how full the lightest rank is relative to its even share. The query is
physical (`num_tokens`, `group_tokens`, `min_tokens`) and Rust projects it, so
this is Recipe B: the probes are physical per-rank splits.

Ground truth cannot come from the generic `ground_truth` path. A probe's
profiler args carry the routed histogram the expert demand folds at `T`
(`per_slot_rows`), which only the Rust side computes, so probes are measured
beforehand with `launcher kernel-profile run mega_moe --fresh --specs ...` and
this caller reads that run's JSON. Every measured spec becomes one probe:

- its `(max, sum, min)` of `per_rank_tokens` (every rank at `num_tokens` when
  the spec is the equal split; a `padded` spec enters every rank at
  `num_tokens`) is evaluated through `kernel-query`;
- its region is the matching `--tags` entry when given (a JSON list in spec
  order), else `grid` for a spec on a grid cell and `off_grid` otherwise.

    uv run python tools/cache-fidelity-analyzer/mega_moe_fidelity.py \\
        --config cfg.json --truth logs/<run>/probes.json [--tags tags.json] \\
        --log-dir logs/<date>_mega_moe_fidelity
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import cache_fidelity as cf  # the generic core (sibling file)


def skew_fill(ep: int, n: int, total: int) -> float:
    """Mirror of the Rust `skew_fill` projection."""
    if ep <= 1 or n == 0 or total == 0:
        return 1.0
    return min(max((total - n) / ((ep - 1) * n), 0.0), 1.0)


def probes_from_run(run: dict, tags: list[str] | None) -> list[dict]:
    """One probe per successfully measured spec of a `kernel-profile` JSON."""
    out = []
    for result in run["results"]:
        if result["status"] != "ok":
            continue
        spec = run["specs"][result["index"]]
        ep = spec["ep_size"]
        ranks = spec.get("per_rank_tokens") or [spec["num_tokens"]] * ep
        padded = spec.get("token_layout") == "padded"
        out.append({
            "tag": tags[result["index"]] if tags else None,
            "num_tokens": spec["num_tokens"],
            "group_tokens": sum(ranks),
            "min_tokens": spec["num_tokens"] if padded else min(ranks),
            "ranks": ranks,
            "truth_ms": result["metrics"]["time_ms"],
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="full MegaMoeKernelConfig JSON")
    ap.add_argument("--truth", required=True, action="append",
                    help="kernel-profile --json output of the probe specs (repeatable)")
    ap.add_argument("--tags", action="append", default=[],
                    help="JSON list of region labels in spec order, one per --truth")
    ap.add_argument("--sim-bin", default="target/release/simulator")
    ap.add_argument("--log-dir", type=Path)
    args = ap.parse_args()
    config = json.loads(Path(args.config).read_text())
    ep = config["ep_size"]

    axes = cf.query_grid(args.sim_bin, "mega_moe", config)["grid_axes"]
    probes = []
    for i, path in enumerate(args.truth):
        tags = json.loads(Path(args.tags[i]).read_text()) if i < len(args.tags) else None
        probes += probes_from_run(json.loads(Path(path).read_text()), tags)
    for p in probes:
        fill = skew_fill(ep, p["num_tokens"], p["group_tokens"])
        on_grid = p["num_tokens"] in axes[0] and any(abs(fill - f) < 1e-9 for f in axes[1])
        p["fill"] = fill
        p["region"] = p["tag"] or ("grid" if on_grid else "off_grid")

    points = [
        {k: p[k] for k in ("num_tokens", "group_tokens", "min_tokens")} for p in probes
    ]
    preds = cf.eval_kind(args.sim_bin, "mega_moe", config, points)
    by_region = defaultdict(list)
    rows = []
    for p, pred in zip(probes, preds):
        ratio = pred["time_ms"] / p["truth_ms"]
        by_region[p["region"].split("_")[0] if p["tag"] else p["region"]].append(ratio)
        rows.append({
            "region": p["region"], "num_tokens": p["num_tokens"],
            "group_tokens": p["group_tokens"], "fill": round(p["fill"], 5),
            "ranks": " ".join(map(str, p["ranks"])), "truth_ms": round(p["truth_ms"], 5),
            "cache_ms": round(pred["time_ms"], 5), "ratio": round(ratio, 4),
            "coverage": pred["coverage"],
        })

    for region, ratios in sorted(by_region.items()):
        worst = max(ratios, key=lambda r: abs(math.log(r)))
        within = lambda tol: sum(abs(r - 1) <= tol for r in ratios)  # noqa: E731
        print(f"{region:>10}: n={len(ratios)} med={statistics.median(ratios):.4f} "
              f"within1%={within(0.01)} within5%={within(0.05)} within15%={within(0.15)} "
              f"worst={worst:.4f}")
    if args.log_dir:
        args.log_dir.mkdir(parents=True, exist_ok=True)
        with open(args.log_dir / "fidelity_base.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
