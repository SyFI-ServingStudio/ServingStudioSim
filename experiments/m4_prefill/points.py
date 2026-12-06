"""Curves and operating points for the M4 prefill sweep.

usage: uv run --no-sync python experiments/m4_prefill/points.py <run root> [out dir]

Run folders are <trace>_<layout>_c<C> (run.py). Each trace has its own measurement window
on first-token time: agentx [1 h, 3 h), v31w300 [2 h, 4 h). Rates are per GPU over 8 GPUs.

Per run: request rate, prompt/prefill token rates, TTFT mean/p50/p90/p99, half drift, the
oldest unfinished request, and busy share = the busiest worker's clipped iteration time
(for PP the busiest stage; the ideal device bills 1/8 of its logged time, its
gpu_time_multiplier).

Operating points (select): "TTFT 1 s" is the first upward crossing of mean TTFT = 1 s,
interpolated linearly between the two bracketing loads. The peak point is the smallest
load within 2% of the best rate among stable runs (|half drift| <= 25%, oldest unfinished
< 600 s): "saturation" when that run's busy share is >= 94%, else "observed peak". Taking
the peak over all stable runs keeps an overloaded run, whose recompute thrash fills the
GPU at a fraction of the rate, from being picked for being busy.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pyarrow.csv as ac
import pyarrow.parquet as pq

TREE = Path(__file__).resolve().parents[2]
TRACES = {"agentx": TREE / "trace/m4/agentx_long.csv", "v31w300": TREE / "trace/m4/v31w300r10.csv"}
WINDOW_H = {"agentx": (1, 3), "v31w300": (2, 4)}
GPUS = 8
COLS = ("request_id arrival_time_ms ttft_ms num_output_tokens completed prefill_processed "
        "declared_prefix_tokens fresh_prompt_tokens").split()


def source(trace):
    x = ac.read_csv(TRACES[trace], convert_options=ac.ConvertOptions(
        include_columns=["prefix_len", "input_len", "output_len"]))
    return tuple(x[k].to_numpy().astype("int64") for k in ("input_len", "prefix_len", "output_len"))


def busy_pct(run, lo, hi):
    scale = 0.125 if "_virtual_c" in run.name else 1.0
    peak = 0.0
    for f in (run / "raw/cost_log").glob("*.parquet"):
        a = pq.read_table(f, columns=["wall_start_ms", "total_time_ms"])
        s = a[0].to_numpy()
        e = np.minimum(hi, s + scale * a[1].to_numpy())
        peak = max(peak, np.maximum(0, e - np.maximum(lo, s)).sum())
    return 100 * peak / (hi - lo)


def run_row(run, src):
    label, num = run.name.rsplit("_c", 1)
    trace, layout = label.split("_", 1)
    lo, hi = (h * 3.6e6 for h in WINDOW_H[trace])
    w = (hi - lo) / 1000
    a = pq.read_table(run / "raw/request_slo.parquet", columns=COLS)
    a = {k: a[k].to_numpy() for k in COLS}
    ids = a["request_id"]
    inp, own, out = src[trace]
    prompt = inp[ids] + own[ids]
    # The run must have replayed this trace: prompts match on every completed request.
    assert np.all((prompt == a["fresh_prompt_tokens"] + a["declared_prefix_tokens"])[a["completed"]]), run
    first = a["arrival_time_ms"] + a["ttft_ms"]
    pick = (first >= lo) & (first < hi) & a["completed"]
    n = int(pick.sum())
    unfinished = ~a["completed"] & (a["arrival_time_ms"] < hi)
    mid = (lo + hi) / 2
    r = dict(trace=trace, layout=layout, c=int(num), n=n,
             req_s_gpu=n / w / GPUS,
             physical_total_tok_s_gpu=(prompt[pick] + 1).sum() / w / GPUS,
             actual_prefill_tok_s_gpu=a["prefill_processed"][pick].sum() / w / GPUS,
             half1_req_s_gpu=int((pick & (first < mid)).sum()) / (w / 2) / GPUS,
             half2_req_s_gpu=int((pick & (first >= mid)).sum()) / (w / 2) / GPUS,
             oldest_unfinished_s=(hi - a["arrival_time_ms"][unfinished].min()) / 1000 if unfinished.any() else 0.0,
             busy_pct=busy_pct(run, lo, hi))
    if n:
        assert np.all(a["num_output_tokens"][pick] == 1)
        t = a["ttft_ms"][pick] / 1000
        q = np.quantile(t, [.5, .9, .99])
        r.update(ttft_mean_s=t.mean(), ttft_p50_s=q[0], ttft_p90_s=q[1], ttft_p99_s=q[2],
                 half_drift_pct=100 * (r["half2_req_s_gpu"] - r["half1_req_s_gpu"]) / r["req_s_gpu"])
    return r


def select(rows):
    rows = sorted((r for r in rows if r["n"]), key=lambda r: r["c"])
    res = []
    pair = next(((a, b) for a, b in zip(rows, rows[1:]) if a["ttft_mean_s"] <= 1 <= b["ttft_mean_s"]), None)
    if pair:
        a, b = pair
        res.append(("TTFT 1 s", a, b, (1 - a["ttft_mean_s"]) / (b["ttft_mean_s"] - a["ttft_mean_s"])))
    stable = [r for r in rows if abs(r["half_drift_pct"]) <= 25 and r["oldest_unfinished_s"] < 600] or rows
    if stable:
        peak = max(r["req_s_gpu"] for r in stable)
        best = next(r for r in stable if r["req_s_gpu"] >= .98 * peak)
        res.append(("saturation" if best["busy_pct"] >= 94 else "observed peak", best, best, 0.0))
    return res


def write(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    root = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "results"
    out.mkdir(parents=True, exist_ok=True)
    runs = sorted(f.parent for f in root.glob("*/success"))
    src = {t: source(t) for t in {r.name.split("_", 1)[0] for r in runs}}
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(16) as ex:
        rows = list(ex.map(run_row, runs, [src] * len(runs), chunksize=4))
    write(out / "curves.csv", rows)
    groups = {}
    for r in rows:
        groups.setdefault((r["trace"], r["layout"]), []).append(r)
    ops = []
    for (t, l), rr in sorted(groups.items()):
        for label, a, b, wt in select(rr):
            row = dict(trace=t, layout=l, point=label, c_lo=a["c"], c_hi=b["c"], weight_hi=float(wt))
            for k in ["req_s_gpu", "actual_prefill_tok_s_gpu", "physical_total_tok_s_gpu", "ttft_mean_s",
                      "ttft_p50_s", "ttft_p90_s", "ttft_p99_s", "busy_pct", "half_drift_pct", "oldest_unfinished_s"]:
                row[k] = float(a[k]) * (1 - float(wt)) + float(b[k]) * float(wt)
            ops.append(row)
    write(out / "operating_points.csv", ops)
    for o in ops:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()})


if __name__ == "__main__":
    main()
