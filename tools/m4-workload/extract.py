"""Extract per-rank-step attention/indexer shapes from a MiniMax-M4 sim run's cost_log.

Reads raw/cost_log/worker_*.parquet (speculative worker: one `groups` entry per attention DP rank; the TP arch has
one group = the batch every TP rank sees). Writes, next to the run (in <out_dir>):
  steps.parquet    one row per (iteration, rank): decode requests/rows, context stats, prefill chunk summary
  decode.parquet   one row per decode request per rank-step: kv_len (context incl. its verify rows), query_len
  prefill.parquet  one row per prefill chunk per rank-step: prefix, append
Only iterations whose wall_start_ms lies in [t0, t1) are kept (steady-state window).

Usage: uv run --no-sync python tools/m4-workload/extract.py RUN_DIR OUT_DIR --t0-min 30 --t1-min 90
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--t0-min", type=float, default=0.0)
    ap.add_argument("--t1-min", type=float, default=1e9)
    a = ap.parse_args()
    run, out = Path(a.run_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0, t1 = a.t0_min * 60e3, a.t1_min * 60e3
    files = sorted((run / "raw/cost_log").glob("worker_*.parquet"))
    assert files, f"no cost_log under {run}"
    steps, dec, pre = [], {"step": [], "kv_len": [], "query_len": []}, {"step": [], "prefix": [], "append": []}
    sid = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["iter_id", "wall_start_ms", "total_time_ms", "groups"]).to_pylist()
            for row in t:
                ts = row["wall_start_ms"]
                if ts < t0 or ts >= t1:
                    continue
                for rank, g in enumerate(row["groups"]):
                    geo = json.loads(g["speculative_geometry"]) if g["speculative_geometry"] else {}
                    d = geo.get("decode", [])
                    pairs = list(zip(g["prefill_prefix_lens"], g["prefill_append_lens"]))
                    if not d and not pairs:
                        continue
                    kv = np.array([x[0] for x in d], dtype=np.int64)
                    q = np.array([x[1] for x in d], dtype=np.int64)
                    pa_ = np.array([p for p, _ in pairs], dtype=np.int64)
                    ap_ = np.array([x for _, x in pairs], dtype=np.int64)
                    steps.append(dict(
                        step=sid, iter_id=row["iter_id"], t_ms=ts, iter_ms=row["total_time_ms"], rank=rank,
                        dec_reqs=len(d), dec_rows=int(q.sum()) if len(d) else 0,
                        dec_q9=int((q == 9).sum()) if len(d) else 0,
                        ctx_mean=float(kv.mean()) if len(d) else 0.0,
                        ctx_min=int(kv.min()) if len(d) else 0, ctx_max=int(kv.max()) if len(d) else 0,
                        ctx_sum=int(kv.sum()) if len(d) else 0,
                        pre_reqs=len(pairs), pre_rows=int(ap_.sum()) if pairs else 0,
                        pre_ctx_max=int((pa_ + ap_).max()) if pairs else 0,
                    ))
                    dec["step"] += [sid] * len(d)
                    dec["kv_len"] += kv.tolist()
                    dec["query_len"] += q.tolist()
                    pre["step"] += [sid] * len(pairs)
                    pre["prefix"] += pa_.tolist()
                    pre["append"] += ap_.tolist()
                    sid += 1
    pq.write_table(pa.Table.from_pylist(steps), out / "steps.parquet")
    pq.write_table(pa.table(dec), out / "decode.parquet")
    pq.write_table(pa.table(pre), out / "prefill.parquet")
    print(f"{run}: {sid} rank-steps, {len(dec['step'])} decode requests, {len(pre['step'])} prefill chunks")


if __name__ == "__main__":
    main()
