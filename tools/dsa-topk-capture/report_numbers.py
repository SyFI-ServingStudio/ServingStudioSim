"""Headline numbers for REPORT.md from miss_table.py summaries.

AgentX-weighted means: every context bucket's (reweighted) value weighted by
the AgentX decode request-steps in that bucket with ctx > B.
"""
import json
import sys
from pathlib import Path

import numpy as np

from miss_table import parse_key, workload_hist

A = Path(sys.argv[1] if len(sys.argv) > 1 else "/scratch/kanzhu/glm53-topk/analysis")
TRACE = sys.argv[2] if len(sys.argv) > 2 else "logs/20261128_0_glm53_hs_replay/traces/agentx_decode_k7.csv"
S = {v: json.loads((A / f"summary_{v}.json").read_text())["configs"] for v in ("cold", "warm", "carry")}
H = {}


def agentx_mean(v, key, field="misses_per_layer"):
    B, w, init, stride, tail = parse_key(key)
    if stride not in H:
        H[stride] = workload_hist(TRACE, 16384, stride, 16).sum(1)
    rows = S[v][key]["buckets"]
    num = den = 0.0
    for r in rows:
        lo = r["bucket"] * 16384
        if lo + 16384 <= B:
            continue
        h = H[stride][r["bucket"]]
        num += r[field] * h
        den += h
    return num / den if den else float("nan")


def band(v, key, field, lo=88_000, hi=124_000):
    rows = [r for r in S[v][key]["buckets"] if lo <= r["ctx"] <= hi]
    return float(np.mean([r[field] for r in rows]))


def old_model(B, w, k=2048, o=0.5):
    U = k * (1 + (w - 1) * (1 - o))
    r = B / U
    pts = [(1.0, 0.30), (2.0, 0.134), (4.0, 0.067)]
    if r < 1:
        f = 1 - 0.7 * r
    elif r > 4:
        f = 0.067
    else:
        for (r0, f0), (r1, f1) in zip(pts, pts[1:]):
            if r <= r1:
                t = np.log(r / r0) / np.log(r1 / r0)
                f = np.exp(np.log(f0) + t * np.log(f1 / f0))
                break
    return f * U, U


out = {}
# 1. paper points (w=1, ctx ~100k band, raw miss fraction of the 2048 selection)
out["paper"] = {B: {v: band(v, f"B{B}_w1_{v}", "miss_fraction_of_union_raw") for v in ("cold", "carry")} | {"paper": p}
                for B, p in ((2048, 0.30), (4096, 0.134), (8192, 0.067))}
# 2. union of w rows
out["union"] = {}
for w, s in ((1, 1), (2, 2), (4, 3), (8, 4)):
    key = f"B49152_w{w}_cold" + (f"_s{s}" if s != w else "")
    u = agentx_mean("cold", key, "union_per_layer")
    o = 1 - (u / 2048 - 1) / (w - 1) if w > 1 else 1.0
    out["union"][w] = {"union_per_layer": u, "union_over_k": u / 2048, "implied_overlap": o,
                       "old_model_union": old_model(49152, w)[1]}
# 3. misses per layer per request-step, AgentX-weighted, and prefetchable share
out["misses"] = {}
for B in (16384, 24576, 49152, 98304):
    for w, s in ((1, 1), (2, 2), (4, 3), (8, 4)):
        row = {"old_model": old_model(B, w)[0]}
        for v in ("cold", "warm", "carry"):
            key = f"B{B}_w{w}_{v}" + (f"_s{s}" if s != w else "")
            row[v] = agentx_mean(v, key)
            row[v + "_raw"] = agentx_mean(v, key, "raw_misses_per_layer")
            row[v + "_prefetchable"] = agentx_mean(v, key, "prefetchable")
        out["misses"][f"B{B}_w{w}"] = row
out["sensitivity"] = {k: agentx_mean("cold", k) for k in ("B49152_w8_cold", "B49152_w8_cold_s4", "B49152_w8_cold_s4_t256")}
print(json.dumps(out, indent=1))
(A / "report_numbers.json").write_text(json.dumps(out, indent=1))
