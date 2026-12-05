"""Add throughput to the three-column table: tok/s/GPU and GPU-s per 1M tokens for ad-hoc / db5 / db7.

usage: python throughput_3col.py <headline_3col.csv> <headline_ttft_db7.csv> <out.csv>

Same basis on every side, from each run's raw/request_slo.parquet and raw/run_meta.json:
  total tok/s/GPU  = (sum prefill_processed + sum num_output_tokens) / sim seconds / num_gpus
  output tok/s/GPU = sum num_output_tokens / sim seconds / num_gpus
  GPU-s per 1M tok = 1e6 / tok/s/GPU (total for prefill-bound lanes, output for decode lanes)
Whole simulated run (3 h, or the run's sim_ms), not the lanes' 1-3 h window, so it can differ a
little from the lanes' own reducers. db5 raw lives in the db5 archive (the run dirs now hold db7).
"""
import csv, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

TREE = "/raid/kanzhu/ServingStudio/wt-m4-pricing/logs/"
ARCH = "/scratch/kanzhu/m4_rerun_20261205/db5_archive/"
DB5_MAP = [
    (TREE + "20261204_method/step1/runs_verified/", ARCH + "step1/runs_verified/"),
    (TREE + "20261204_method/step2/runs/", ARCH + "step2/runs/"),
    (TREE + "20261204_method/step2/reserve_runs/", ARCH + "step2/reserve_runs/"),
    (TREE + "20261204_scale/", ARCH + "scale/raw/"),
]
DECODE_LANES = {"step2", "scale_decode"}


def db5_raw(new_run):
    for a, b in DB5_MAP:
        if new_run.startswith(a):
            return Path(b + new_run[len(a):]) / "raw"
    return None


def measure(raw):
    try:
        raw = Path(raw)
        meta = json.loads((raw / "run_meta.json").read_text())
        summ = raw.parent / "summary.json"
        sim_s = json.loads(summ.read_text())["sim_ms"] / 1000 if summ.exists() else 10800.0
        t = pq.read_table(raw / "request_slo.parquet", columns=["prefill_processed", "num_output_tokens"])
        pre = pc.sum(t["prefill_processed"]).as_py() or 0
        out = pc.sum(t["num_output_tokens"]).as_py() or 0
        g = meta["num_gpus"]
        return dict(total=(pre + out) / sim_s / g, output=out / sim_s / g)
    except Exception as e:  # missing side
        return None


rows = list(csv.DictReader(open(sys.argv[1])))
runs = {(r["lane"], r["coordinate"]): r for r in csv.DictReader(open(sys.argv[2]))}
jobs = []
for r in rows:
    h = runs.get((r["lane"], r["coordinate"]))
    if not h:
        jobs.append((None, None, None)); continue
    jobs.append((Path(h["old_run"]) / "raw", db5_raw(h["new_run"]), Path(h["new_run"]) / "raw"))
flat = [p for j in jobs for p in j]
with ProcessPoolExecutor(16) as ex:
    res = list(ex.map(measure, [str(p) if p else "/nonexistent" for p in flat]))
it = iter(res)
for r, j in zip(rows, jobs):
    key = "output" if r["lane"] in DECODE_LANES else "total"
    r["tput_basis"] = key
    for side in ("adhoc", "db5", "db7"):
        m = next(it)
        v = m[key] if m else None
        r[f"{side}_tok_s_gpu"] = round(v, 1) if v else ""
        r[f"{side}_gpu_s_per_1M"] = round(1e6 / v, 1) if v else ""
with open(sys.argv[3], "w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader(); w.writerows(rows)
print("wrote", sys.argv[3], len(rows))
