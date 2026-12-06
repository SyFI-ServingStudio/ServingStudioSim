"""Per-hour load / busy / TTFT of one prefill point, old vs db5 (does queueing amplify the per-iteration change?).

TTFT window = first token in the hour (as 20261204_scale/prefill.py). GPU busy share =
sum(total_time_ms) of stride-logged iterations x stride / hour; processed tokens from cost_log groups x stride.
usage: prefill_queue.py OLD_RAW NEW_RAW OUT_CSV
"""
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from pathlib import Path

H = 3600000.


def one(raw, tag):
    raw = Path(raw)
    stride = yaml.safe_load((raw / "run_config.yaml").read_text())["io"]["cost_log_stride_iterations"]
    r = pq.read_table(raw / "request_slo.parquet", columns=["arrival_time_ms", "ttft_ms", "completed",
                      "fresh_prompt_tokens", "declared_prefix_tokens", "prefix_cache_hit_tokens"]).to_pandas()
    r["first"] = r.arrival_time_ms + r.ttft_ms
    c = pq.read_table(next((raw / "cost_log").glob("*.parquet")), columns=["wall_start_ms", "total_time_ms", "groups"]).to_pandas()
    c["tok"] = c.groups.map(lambda g: sum(x["prefill_tokens"] for x in g))
    out = []
    for h in range(3):
        lo, hi = h * H, (h + 1) * H
        sel = (r["first"] >= lo) & (r["first"] < hi) & r.completed
        arr = (r.arrival_time_ms >= lo) & (r.arrival_time_ms < hi)
        t = r.ttft_ms[sel]
        cs = (c.wall_start_ms >= lo) & (c.wall_start_ms < hi)
        out.append(dict(run=tag, hour=h + 1, arrivals=int(arr.sum()), first_tokens=int(sel.sum()),
                        ttft_p50_ms=t.quantile(.5), ttft_p90_ms=t.quantile(.9), ttft_p99_ms=t.quantile(.99),
                        busy_share=c.total_time_ms[cs].sum() * stride / H,
                        prefill_tokens_processed=int(c.tok[cs].sum() * stride),
                        mean_iter_ms=c.total_time_ms[cs].mean(), mean_iter_tokens=c.tok[cs].mean(),
                        arrived_prompt_tokens=int((r.fresh_prompt_tokens + r.declared_prefix_tokens)[arr].sum()),
                        arrived_uncached_tokens=int((r.fresh_prompt_tokens + r.declared_prefix_tokens - r.prefix_cache_hit_tokens.fillna(0))[arr].sum())))
    sel = (r["first"] >= H) & (r["first"] < 3 * H) & r.completed
    t = r.ttft_ms[sel]
    out.append(dict(run=tag, hour="2-3", first_tokens=int(sel.sum()), ttft_p50_ms=t.quantile(.5),
                    ttft_p90_ms=t.quantile(.9), ttft_p99_ms=t.quantile(.99), arrivals=int(((r.arrival_time_ms >= H) & (r.arrival_time_ms < 3 * H)).sum())))
    out.append(dict(run=tag, hour="all", arrivals=len(r), first_tokens=int(r.completed.sum()),
                    unfinished_at_end=int((~r.completed).sum())))
    return out


if __name__ == "__main__":
    rows = one(sys.argv[1], "old") + one(sys.argv[2], "db5")
    df = pd.DataFrame(rows)
    df.to_csv(sys.argv[3], index=False)
    print(df.to_string())
