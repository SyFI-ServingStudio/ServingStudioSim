#!/usr/bin/env python3
"""Summaries of the glm53_deploy preset runs (window 60-180 min by finish time): req/s/GPU, output tok/s/GPU,
P90 interactivity (1000 / TPOT-mean p90 over requests with >1 output token), TTFT mean / p90.
usage: summarize.py RUN_DIR:GPUS ...   (RUN_DIR holds raw/request_slo.parquet)"""
import json
import sys

import numpy as np
import pyarrow.parquet as pq

W0, W1 = 3.6e6, 10.8e6
for arg in sys.argv[1:]:
    d, g = arg.rsplit(":", 1)
    g = int(g)
    t = pq.read_table(f"{d}/raw/request_slo.parquet",
                      columns=["finish_decode_time_ms", "tpot_mean_ms", "ttft_ms", "num_output_tokens"]).to_pydict()
    a = {k: np.array([np.nan if v is None else v for v in t[k]], dtype=float) for k in t}
    m = (a["finish_decode_time_ms"] >= W0) & (a["finish_decode_time_ms"] < W1)
    tp = a["tpot_mean_ms"][m & (a["num_output_tokens"] > 1)]
    tt = a["ttft_ms"][m]
    tt = tt[~np.isnan(tt)]
    print(json.dumps({"run": d, "gpus": g, "req_s_gpu": round(m.sum() / 7200 / g, 3),
                      "out_tok_s_gpu": round(float(np.nansum(a["num_output_tokens"][m])) / 7200 / g, 1),
                      "p90_tok_s": round(1000 / np.percentile(tp, 90), 1) if len(tp) else None,
                      "ttft_mean_s": round(float(tt.mean()) / 1000, 2), "ttft_p90_s": round(float(np.percentile(tt, 90)) / 1000, 2),
                      "n": int(m.sum())}))
