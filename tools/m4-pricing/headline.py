"""Old-vs-new TTFT p50/p90/p99 at each lane's published headline coordinates.

Old runs: the frozen study trees (wt-m4-method, wt-m4-scale). New runs: this
tree's reruns (borrowed routing, pricing DB). The coordinates come from the old
headline tables, so both sides are the same configuration and load; TTFT is over
requests whose first token lands in the lanes' 1-3 h window (Step 1 also
requires completion, as its reducer does).

usage: python headline.py <out.csv>
"""
import csv, sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OLD_M = Path("/raid/kanzhu/ServingStudio/wt-m4-method/logs/20261204_method")
OLD_SCALE = Path("/raid/kanzhu/ServingStudio/wt-m4-scale/logs/20261204_scale")
NEW_M = REPO / "logs/20261204_method"
NEW_SCALE = REPO / "logs/20261204_scale"
LO, HI = 3600000.0, 10800000.0


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def ttft(run, completed_only):
    f = run / "raw/request_slo.parquet"
    if not f.exists():
        return None
    t = pq.read_table(f, columns=["arrival_time_ms", "ttft_ms", "completed"])
    a, x, done = (t[c].to_numpy(zero_copy_only=False) for c in ("arrival_time_ms", "ttft_ms", "completed"))
    first = a + x
    pick = (first >= LO) & (first < HI) & np.isfinite(x)
    if completed_only:
        pick &= done
    if not pick.any():
        return dict(n=0)
    q = np.percentile(x[pick], [50, 90, 99])
    return dict(n=int(pick.sum()), p50=q[0], p90=q[1], p99=q[2])


def coordinates():
    # Step 1: the operating points (TTFT 1 s crossing: its high-load side; saturation)
    for r in rows(OLD_M / "step1/operating_points.csv"):
        rel = f"runs_verified/production/{r['trace']}_{r['layout']}_c{r['c_hi']}"
        yield "step1", f"{r['trace']} {r['layout']} {r['point']} c{r['c_hi']}", OLD_M / "step1" / rel, NEW_M / "step1" / rel, True
    for r in rows(OLD_M / "step1/ideal_points.csv"):
        rel = f"runs_verified/ideal/{r['trace']}_virtual_c{r['c_hi']}"
        yield "step1_ideal", f"{r['trace']} ideal {r['point']} c{r['c_hi']}", OLD_M / "step1" / rel, NEW_M / "step1" / rel, True
    # Step 2: the cost knees (nominal scope)
    for r in rows(OLD_M / "step2/knees.csv"):
        if r["scope"] != "nominal":
            continue
        rel = f"runs/{r['trace']}/{r['layout']}_{r['cohort']}_k{r['k']}_c{r['concurrency']}"
        yield "step2", f"{r['trace']} {r['cohort']} {r['layout']} k{r['k']} c{r['concurrency']} knee", OLD_M / "step2" / rel, NEW_M / "step2" / rel, False
    # NVL72 scale: the best observed load at >= 100 tok/s/user per (trace, layout, EP, k)
    fam = {(p["trace"], p["layout"], p["ep"], p["k"], p["concurrency"]): p["raw_family"] for p in rows(OLD_SCALE / "points.csv")}
    for r in rows(OLD_SCALE / "at100.csv"):
        if not r["best_ge100_c"]:
            continue
        key = (r["trace"], r["layout"], r["ep"], r["k"], r["best_ge100_c"])
        if key not in fam:  # EP8 rows are Step 2 runs, reported under step2
            continue
        rel = f"{fam[key]}/{r['trace']}/{r['layout']}_ep{r['ep']}_full_k{r['k']}_c{r['best_ge100_c']}"
        yield "scale_decode", f"{r['trace']} {r['layout']} EP{r['ep']} k{r['k']} c{r['best_ge100_c']} best>=100", OLD_SCALE / rel, NEW_SCALE / rel, False
    for r in rows(OLD_SCALE / "prefill.csv"):
        rel = f"{r['raw_family']}/{r['trace']}/{r['layout']}_ep{r['ep']}_full_k0_c{r['c']}"
        yield "scale_prefill", f"{r['trace']} {r['layout']} EP{r['ep']} c{r['c']}", OLD_SCALE / rel, NEW_SCALE / rel, False


def main():
    out = []
    for lane, label, old, new, completed in coordinates():
        o, n = ttft(old, completed), ttft(new, completed)
        rec = dict(lane=lane, coordinate=label, old_run=str(old), new_run=str(new))
        for side, v in (("old", o), ("new", n)):
            v = v or {}
            rec[f"{side}_n"] = v.get("n", "")
            for q in ("p50", "p90", "p99"):
                rec[f"{side}_ttft_{q}_ms"] = round(v[q], 1) if q in v else ""
        out.append(rec)
    with open(sys.argv[1], "w") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader(); w.writerows(out)
    print(len(out), "coordinates;", sum(1 for r in out if r["old_n"] != "" and r["new_n"] != ""), "with both sides")


if __name__ == "__main__":
    main()
