"""Compute windowed trace metrics. Fold logged iteration costs with Analyzer CostTree semantics."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/m4"))
from iteration_breakdown import category, COLUMNS

LO, HI = 3_600_000., 10_800_000.
study = Path(__file__).parent


def read_columns(path, cols):
    t = pq.read_table(path, columns=cols)
    return {k: t[k].to_numpy() for k in cols}


def window_metrics(lo, hi, req, state):
    first = req["arrival_time_ms"] + req["ttft_ms"]
    selected = (first >= lo) & (first < hi)
    finish = req["finish_decode_time_ms"]
    dur = finish - first
    overlap = np.maximum(0., np.minimum(finish, hi) - np.maximum(first, lo))
    fraction = np.where(dur > 0, overlap / np.where(dur > 0, dur, 1.), (finish >= lo) & (finish < hi))
    denom = (hi - lo) / 1000 * 8
    out = np.nansum(fraction * req["num_output_tokens"]) / denom
    prompt = req["fresh_prompt_tokens"] + req["declared_prefix_tokens"]
    hit = req["prefix_cache_hit_tokens"][selected].sum()
    prompt_sum = prompt[selected].sum()
    # Cumulative request_state is a separate count including still-decoding requests.
    ticks = state["logging_time"]
    assert ticks[0] <= lo and ticks[-1] >= hi
    a, b = np.interp([lo, hi], ticks, state["decode_tokens_cum"])
    row = dict(output_tps=out, counter_tps=(b-a)/denom, first_tokens=selected.sum(),
               hit_pct=100*hit/prompt_sum if prompt_sum else np.nan,
               declared_prefix_hit_pct=100*hit/max(1,req["declared_prefix_tokens"][selected].sum()))
    for name, col in [("ttft", "ttft_ms"), ("tpot", "tpot_mean_ms")]:
        values = req[col][selected & np.isfinite(req[col])]
        row[name+"_n"] = len(values)
        for q in [50, 90]:
            row[f"{name}_p{q}_ms"] = np.percentile(values,q) if len(values) else np.nan
    return row


def kv_occupancy(raw, lo, hi):
    meta = json.loads((raw/"run_meta.json").read_text())["workers"]
    assert len(meta) == 1
    kv = read_columns(next((raw/"kv_snapshot").glob("*.parquet")),
                      ["time_ms", "group_id", "active_kv", "retained_prefix_kv"])
    totals = np.zeros(2)
    capacity = 0
    for shard in meta[0]["kv_pools"]:
        mask = kv["group_id"] == shard["group_id"]
        times = kv["time_ms"][mask]
        assert len(times) and np.all(np.diff(times) >= 0)
        # Emitted after an iteration; carry the last observed value across idle gaps.
        x = np.clip(np.r_[0.,times,hi],lo,hi)
        for i, key in enumerate(["active_kv", "retained_prefix_kv"]):
            totals[i] += np.dot(np.diff(x), np.r_[0.,kv[key][mask]])
        capacity += shard["capacity_units"]
    total, retained = 100 * totals / ((hi-lo)*capacity)
    assert -1e-6 <= retained <= total + 1e-6 and total <= 100.001
    return dict(kv_pct=total, retained_pct=retained)


def cost_plan(manifest):
    # Collapse Sum and Scale nodes into lists of weighted leaves. Preserve every Max.
    nodes = manifest["nodes"]
    cats = [COLUMNS.index(category(s)) for s in manifest["slots"]]
    def compile_region(root):
        leaves = [[] for _ in COLUMNS]
        maxima = []
        def collect(pos, weight):
            (kind, body), = nodes[pos].items()
            if kind == "Leaf":
                leaves[cats[body]].append((body, weight))
                return
            ch = range(body["children"]["start"],body["children"]["end"])
            if kind in ("Max","Parallel"):
                maxima.append((weight/body["overlap"], [compile_region(c) for c in ch]))
            elif kind == "Sum":
                for c in ch:
                    collect(c, weight)
            else:
                assert kind == "Scale" and len(ch)==1
                collect(ch[0], weight * body["n"])
        collect(root, 1.)
        return [(np.array([x[0] for x in group],dtype=int),np.array([x[1] for x in group])) for group in leaves], maxima
    return compile_region(0)


def fold(plan, slots):
    leaves, maxima = plan
    by_cat = np.zeros((len(slots),len(COLUMNS)))
    for i, (idx, weights) in enumerate(leaves):
        if idx.size:
            by_cat[:,i] = weights @ slots[:,idx].T
    for weight, children in maxima:
        branches = np.stack([fold(c, slots) for c in children])
        costs = branches.sum(axis=2)
        longest = costs.max(axis=0)
        ties = abs(costs-longest) <= 1e-9*np.maximum(1.,longest)
        by_cat += weight * np.einsum("brc,br->rc", branches, ties) / ties.sum(axis=0)[:,None]
    return by_cat


def iteration_costs(raw):
    manifest = json.loads(next((raw/"cost_manifest").glob("*.json")).read_text())
    sec, = [s for s in manifest["sections"] if s["section"] == "iter"]
    plan = cost_plan(sec)
    cols = ["wall_start_ms","total_time_ms","slot_time_ms"]
    parts = np.zeros(len(COLUMNS))
    count = 0
    total = error = 0.
    for batch in pq.ParquetFile(next((raw/"cost_log").glob("*.parquet"))).iter_batches(batch_size=2048,columns=cols):
        ts = batch.column(0).to_numpy()
        sel = (ts >= LO) & (ts < HI)
        if not sel.any():
            continue
        # list_flatten respects the Arrow slice offset for each record batch.
        arr = batch.column(2).flatten().to_numpy().reshape(len(ts),len(sec["slots"]))
        vals = fold(plan, arr[sel])
        logged = batch.column(1).to_numpy()[sel].astype(float)
        error = max(error, abs(vals.sum(axis=1)-logged).max())
        assert np.allclose(vals.sum(axis=1), logged, atol=.005, rtol=1e-5), error
        parts += vals.sum(axis=0)
        count += sel.sum()
        total += logged.sum()
    assert count and np.isclose(parts.sum(),total,rtol=1e-5)
    return {"iterations":count,"mean_iter_ms":total/count,"max_reconcile_error_ms":error,
            **{col+"_pct":100*x/parts.sum() for col,x in zip(COLUMNS,parts)}}


def compute(run):
    raw = run/"raw"
    summary = json.loads((run/"summary.json").read_text())
    assert summary["cause"]=="DurationReached" and summary["sim_ms"]==HI and summary["num_gpus"]==8, (run,summary)
    cfg = yaml.safe_load((raw/"run_config.yaml").read_text())
    workload = cfg["workload"]
    group, = cfg["pools"]["main"]["groups"]
    assert group["arch"]["moe_path"]=="mega_moe" and group["gpu"]=="NVIDIA B200"
    assert group["arch"]["draft_tokens"]==8 and cfg["io"]["kv_log_stride"]==1
    layout,mode,c = re.fullmatch(r"(tp8|dp8|owner_g[48])_(base|1000GB)_c(\d+)",run.name).groups()
    req = read_columns(raw/"request_slo.parquet",["arrival_time_ms","finish_decode_time_ms","ttft_ms","tpot_mean_ms",
          "num_output_tokens","declared_prefix_tokens","fresh_prompt_tokens","prefix_cache_hit_tokens"])
    state = read_columns(raw/"request_state.parquet",["logging_time","decode_tokens_cum"])
    row = dict(trace=run.parent.name,layout=layout,kv_mode=mode,concurrency=int(c),
               gb=group["worker"]["attn_gpu_memory_gb"])
    for lo,hi,suffix in [(LO,HI,""),(LO,(LO+HI)/2,"_hour2"),((LO+HI)/2,HI,"_hour3")]:
        w = window_metrics(lo,hi,req,state)
        row.update({k+suffix:v for k,v in w.items()})
    row.update(kv_occupancy(raw,LO,HI))
    row.update(iteration_costs(raw))
    print(run, row["output_tps"], row["iterations"], flush=True)
    return row


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("runs",nargs="*",type=Path)
    parser.add_argument("--out",type=Path,default=study/"metrics.csv")
    args=parser.parse_args()
    jobs = sorted(args.runs or [p.parent for p in (study/"runs").glob("*/*/summary.json")])
    with Pool(6) as pool:
        rows = pool.map(compute,jobs)
    with args.out.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
