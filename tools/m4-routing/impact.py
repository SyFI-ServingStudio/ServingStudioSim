"""Uniform vs borrowed routing on the stage-1 impact points (hour 1-3 window of 3 h B200-timed CPU sims).

Decode points reuse the step-2 reducer (wt-m4-method step2/reduce.py score()), prefill points the step-1
run_info(); MoE/step ms come from the cost log folded with the studies' own category map.
Usage: uv run --frozen python impact.py decode|prefill   (from the step2 runtime dir, so pyarrow/numpy/yaml resolve)
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

M = Path("/raid/kanzhu/ServingStudio/wt-m4-method/logs/20261204_method")
E = Path("/raid/kanzhu/ServingStudio/wt-m4-routing/logs/20261205_0_m4_borrowed_routing")
MODE = sys.argv[1]  # decode | prefill (step1 and step2 each ship a module named reduce)
LO, HI = 3600000., 10800000.
if MODE == "decode":
    sys.path.insert(0, str(M / "step2"))
    import reduce as r2  # noqa: E402  (also imports the full-trace fold module)
    fold = r2.fold
else:
    sys.path.insert(0, str(M / "step1"))
    import summarize  # noqa: E402
    sys.path.insert(0, str(M / "step2/runtime/logs/20261204_full_trace"))
    import metrics as fold  # noqa: E402
    import importlib.util
    spec = importlib.util.spec_from_file_location("reduce2", M / "step2/reduce.py")
    # reuse the step-2 category map without importing it as `reduce`
    src = (M / "step2/reduce.py").read_text()
    ns = {}
    exec(src[src.index("GROUPS="):src.index("fold.COLUMNS=GROUPS")], ns)
    fold.COLUMNS = ns["GROUPS"]; fold.category = ns["category"]

def _patch_loader():
    _orig_load = r2.yaml.safe_load
    def _load(text):
        cfg = _orig_load(text)
        try:
            a = cfg["pools"]["main"]["groups"][0]["arch"]
            if a.get("routing") == "popularity":
                a["routing"] = "uniform"  # score() asserts uniform; the borrowed run is labelled by the caller
        except Exception:
            pass
        return cfg
    r2.yaml.safe_load = _load
if MODE == "decode":
    _patch_loader()


def window_costs(raw, decode_only):
    """Mean step ms and MoE ms per window step, per cost-log worker (stage)."""
    out = []
    for log in sorted((raw / "cost_log").glob("*.parquet")):
        man = json.loads((raw / "cost_manifest" / (log.stem + ".json")).read_text())
        sec, = [s for s in man["sections"] if s["section"] == "iter"]
        plan = fold.cost_plan(sec)
        n = st = moe = 0.
        for b in pq.ParquetFile(log).iter_batches(columns=["wall_start_ms", "total_time_ms", "groups", "slot_time_ms"], batch_size=1024):
            ticks = b.column(0).to_numpy()
            g = b.column(2); off = g.offsets.to_numpy() - g.offsets[0].as_py()
            def sums(field):
                return np.diff(np.r_[0, np.cumsum(g.flatten().field(field).to_numpy(), dtype=np.int64)][off])
            mask = (ticks >= LO) & (ticks < HI)
            if decode_only:
                mask &= (sums("prefill_tokens") == 0) & (sums("decode_request_count") > 0)
            if not mask.any():
                continue
            dt = b.column(1).to_numpy()[mask]
            arr = b.column(3).flatten().to_numpy().reshape(len(ticks), -1)[mask]
            parts = fold.fold(plan, arr)
            n += len(dt); st += dt.sum(); moe += parts[:, fold.COLUMNS.index("moe")].sum()
        out.append((n, st / max(n, 1), moe / max(n, 1)))
    return out


def ttft_pcts(raw):
    req = fold.read_columns(raw / "request_slo.parquet", ["arrival_time_ms", "ttft_ms"])
    first = req["arrival_time_ms"] + req["ttft_ms"]
    t = req["ttft_ms"][(first >= LO) & (first < HI)]
    return [float(np.percentile(t, q)) / 1000 for q in (50, 90, 99)] if len(t) else [None] * 3


def decode_point(run, label):
    m, _ = r2.score(run)
    n = m["finish_n"]; t = m["finish_tpot_p90_ms"]
    costs = window_costs(run / "raw", True)
    ns, st, moe = costs[0]
    p50, p90, p99 = ttft_pcts(run / "raw")
    return dict(point=label, out_tok_s_gpu=m["out_tok_s_gpu"], user_tok_s=1000 / t if t else None,
                req_s_gpu=n / r2.DEN, step_ms=st, moe_ms=moe, steps=int(ns), ttft_p50_s=p50, ttft_p90_s=p90, ttft_p99_s=p99)


def prefill_point(run, label):
    info, _ = summarize.run_info(run, summarize.source_data()[0])
    costs = window_costs(run / "raw", False)
    w = sum(c[0] for c in costs)
    st = sum(c[0] * c[1] for c in costs) / w; moe = sum(c[0] * c[2] for c in costs) / w
    p50, p90, p99 = ttft_pcts(run / "raw")
    return dict(point=label, prefill_tok_s_gpu=info["actual_prefill_tok_s_gpu"], req_s_gpu=info["req_s_gpu"],
                step_ms=st, moe_ms=moe, steps=int(w), ttft_p50_s=p50, ttft_p90_s=p90, ttft_p99_s=p99,
                busy_pct=info["capacity_busy_pct"])


POINTS = [
    ("step2 owner_g8 k8 c64", decode_point, M / "step2/runs/agentx/owner_g8_full_k8_c64", E / "runs/step2/agentx/owner_g8_full_k8_c64"),
    ("step2 tp8 k8 c4", decode_point, M / "step2/runs/agentx/tp8_full_k8_c4", E / "runs/step2/agentx/tp8_full_k8_c4"),
    ("step1 dp8 c1152 (sat)", prefill_point, M / "step1/runs_verified/production/agentx_dp8_c1152", E / "runs/step1/borrowed/agentx_dp8_c1152"),
    ("step1 ideal EP1 c585 (sat)", prefill_point, M / "step1/runs_verified/ideal/agentx_virtual_c585", E / "runs/step1/borrowed/agentx_virtual_c585"),
    ("step1 pp8 c512 (sat)", prefill_point, M / "step1/runs_verified/production/agentx_pp8_c512", E / "runs/step1/borrowed/agentx_pp8_c512"),
]
rows = []
for label, fn, uni, bor in [p for p in POINTS if (p[1] is decode_point) == (MODE == "decode")]:
    variants = [("uniform", uni), ("borrowed", bor)]
    fix = E / "runs/step1/uniform_fix8192" / uni.name
    if "pp8" in uni.name and fix.exists():
        # control: uniform EP1 8192 row replaced by its 3-repeat remeasure (5.345 -> 5.042 ms)
        variants.insert(1, ("uniform_fix8192", fix))
    meas = E / "runs/step1/uniform_measured" / uni.name
    if meas.exists():
        # control: uniform rows above 16K re-priced by wt-m4-pp's measured EP1 rows instead of analytic anchors
        variants.insert(1, ("uniform_measured", meas))
    for routing, run in variants:
        if not (run / "summary.json").exists():
            print("missing", run); continue
        row = fn(run, label); row["routing"] = routing; rows.append(row); print(row, flush=True)
keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("point", "routing"), k))
with open(E / f"impact_{MODE}.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
