"""Decode curves: per-user speed against per-GPU output rate, from the runs of run.py.

usage: uv run --no-sync python experiments/m4_decode/points.py <run root> [out dir]

Window = the last 2/3 of the run ([1 h, 3 h) of a 3 h run, [400 s, 1200 s) of a 20 min run). Run folders are <trace>_<layout>_k<k>_c<C>.
GPUs charged: N for ideal<N> (one virtual device standing for N GPUs), else the run's GPU count.

Per run (step-2 definitions):
  user_tok_s       1000 / p90 of per-request mean TPOT, requests finishing in the window
  user_tok_s_mean  1000 / mean of the same
  out_tok_s_gpu    output tokens emitted in the window / GPUs / window seconds
  gpu_ms_out       GPU·ms per output token = 1000 / out_tok_s_gpu
  req_s_gpu        requests finishing in the window / GPUs / window seconds
  batch_mean       mean decode requests per sampled step in the window (cost log stride)
  half_drift_pct   second-half vs first-half finished requests
"""
import csv
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq



def gpus(run, layout):
    m = re.fullmatch(r"ideal(\d+)", layout)
    return int(m.group(1)) if m else json.loads((run / "summary.json").read_text())["num_gpus"]


def row(run):
    trace, layout, k, c = re.fullmatch(r"(\w+?)_(\w+)_k(\d+)_c(\d+)", run.name).groups()
    n_gpu = gpus(run, layout)
    import yaml
    HI = float(yaml.safe_load((run / "preset.yaml").read_text())["workload"]["duration_ms"])
    LO = HI / 3
    W = (HI - LO) / 1000
    t = pq.read_table(run / "raw/request_slo.parquet",
                      columns=["arrival_time_ms", "finish_decode_time_ms", "tpot_mean_ms", "num_output_tokens", "completed"])
    a = {x: t[x].to_numpy(zero_copy_only=False) for x in t.column_names}
    fin = a["completed"] & (a["finish_decode_time_ms"] >= LO) & (a["finish_decode_time_ms"] < HI)
    tp = a["tpot_mean_ms"][fin & (a["num_output_tokens"] > 1)]
    tp = tp[np.isfinite(tp)]
    out = 0
    for b in pq.ParquetFile(run / "raw/request_slo.parquet").iter_batches(columns=["output_token_times"], batch_size=256):
        x = b.column(0).flatten().to_numpy()
        out += int(((x >= LO) & (x < HI)).sum())
    mid = (LO + HI) / 2
    h1 = int((fin & (a["finish_decode_time_ms"] < mid)).sum())
    h2 = int((fin & (a["finish_decode_time_ms"] >= mid)).sum())
    bs, n = 0.0, 0
    for f in (run / "raw/cost_log").glob("*.parquet"):
        for b in pq.ParquetFile(f).iter_batches(columns=["wall_start_ms", "groups"], batch_size=1024):
            ticks = b.column(0).to_numpy()
            g = b.column(1)
            off = g.offsets.to_numpy() - g.offsets[0].as_py()
            cnt = np.diff(np.r_[0, np.cumsum(g.flatten().field("decode_request_count").to_numpy(), dtype=np.int64)][off])
            m = (ticks >= LO) & (ticks < HI) & (cnt > 0)
            bs += cnt[m].sum()
            n += int(m.sum())
    r = dict(trace=trace, layout=layout, k=int(k), c=int(c), gpus=n_gpu, finished=int(fin.sum()),
             req_s_gpu=fin.sum() / n_gpu / W, out_tok_s_gpu=out / n_gpu / W,
             gpu_ms_out=(n_gpu * W * 1000 / out) if out else None,
             user_tok_s=1000 / np.percentile(tp, 90) if len(tp) else None,
             user_tok_s_mean=1000 / tp.mean() if len(tp) else None,
             batch_mean=bs / n if n else None,
             half_drift_pct=100 * (h2 - h1) / max(1, (h1 + h2) / 2))
    return r


def main():
    root = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "results"
    out.mkdir(parents=True, exist_ok=True)
    runs = sorted(f.parent for f in root.glob("*/success"))
    with ProcessPoolExecutor(16) as ex:
        rows = sorted(ex.map(row, runs), key=lambda r: (r["trace"], r["layout"], r["k"], r["c"]))
    with (out / "curves.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
