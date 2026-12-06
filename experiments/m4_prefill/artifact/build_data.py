"""Rebuild the prefill keys of data.json from the main-tree results; keep the decode / kernel keys.

usage: python3 experiments/m4_prefill/artifact/build_data.py [snapshot root]
then:  python3 experiments/m4_prefill/artifact/build3.py

Inputs (branch minimax-m4, one profile DB and one simulator binary for every run):
  results/curves.csv            every run (points.py)
  results/operating_points.csv  per (trace, layout): "TTFT 1 s" + "saturation" | "observed peak" (points.py)
  results/rungs.csv, kinds.csv, locations.csv
                                Analyzer optimality at the Analyzer points (analyze.py points(), optimality_reduce.py);
                                policy "unlocked"; unit GPU·s per 1M prefill tokens
  <snapshot root>/<run>/{summary.json,payloads/optimality_waterfall.json}
                                model.work necessary work per kernel, for the FLOPs of each category

Prefill keys written: ops, curves, eff, eff_kinds, eff_kindlv, eff_layouts, flops, peaks.
Keys dropped (not reproducible from the main tree, or no longer read by the page): ttft, hyb, hyb_floor,
prefill, eff_db7, eff_kinds_db7, eff_kindlv_db7, db8_compare, impact_prefill, impact_decode, verify,
missing, validation.
Decode (decode_db7, at100_db7, dec_*, h3, rungs, ...) and kernel-evolution keys are kept as they are.
"""
import csv, json, sys
from pathlib import Path

H = Path(__file__).resolve().parent
RES = H.parent / "results"
SNAP = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/scratch/kanzhu/20261205_m4_main/snap")
BRANCH = "minimax-m4"

TRACE = {"agentx": "agentx", "v31w300": "v31"}           # results trace -> page trace key
PAGE = {"pp2dp4_late_even_fl2048": "pp2dp4_late_even", "pp4dp2_late_even_fl4096": "pp4dp2_late_even",
        "pp1dp8_late_even_fl1024": "pp1dp8_late_even"}  # results layout -> page layout key
NAME = {"virtual": "ideal", "dp8": "DP8", "pp1dp8_late_even": "DP8（v6）", "pp8": "PP8",
        "pp2dp4": "PP2×DP4 基础版", "pp4dp2": "PP4×DP2 基础版", "pp2dp4_late_even": "PP2×DP4（v6）",
        "pp4dp2_late_even": "PP4×DP2（v6）", "owner_g4": "owner g4", "owner_g8": "owner g8",
        "cp1": "CP-TP g1", "cp2": "CP-TP g2", "cp4": "CP-TP g4", "cp8": "CP-TP g8", "tp8": "TP8"}
EP = {"virtual": "EP1 虚拟", "pp8": "EP1", "pp2dp4": "EP4", "pp2dp4_late_even": "EP4", "pp4dp2": "EP2",
      "pp4dp2_late_even": "EP2"}
LAYOUTS = list(NAME)
CAT = {"MegaMoE (+gate)": "moe", "GEMM": "gemm", "attention MSA2": "attn", "indexer": "idx", "comm": "comm",
       "other (norm/rope/KV/act/embed)": "other"}
RUNG_KEYS = ["R0", "R1", "R2", "R3", "R4a", "R4b", "R5", "R6", "R7", "idle", "imbalance", "imbalance_routing",
             "config_gap", "kernel_gap", "power_gap", "hardware_gap", "redundant", "prefill_tok_s_per_gpu"]
KIND_KEYS = ["observed", "R3", "R4a", "R4b", "R5", "R6", "kernel_gap", "routing_imbalance", "R4a_over_observed"]
LV_KEYS = ("observed", "R2", "R4a", "R5", "R6", "kernel_gap")


def rows(name):
    return list(csv.DictReader(open(RES / name)))


def f(v):
    return None if v in ("", None) else float(v)


def page(trace, layout):
    return TRACE[trace], PAGE.get(layout, layout)


D = json.load(open(H / "data.json"))
for k in ("ttft", "hyb", "hyb_floor", "prefill", "eff_db7", "eff_kinds_db7", "eff_kindlv_db7", "db8_compare",
          "impact_prefill", "impact_decode", "verify", "missing", "validation"):
    D.pop(k, None)

# ---- operating points: every number as points.py wrote it (1 s point already interpolated) ----
ops, an_c = [], {}
for r in rows("operating_points.csv"):
    tr, lay = page(r["trace"], r["layout"])
    pt = "ttft" if r["point"].startswith("TTFT") else "sat"
    lo, hi, w = int(r["c_lo"]), int(r["c_hi"]), float(r["weight_hi"])
    ops.append(dict(trace=tr, layout=lay, pt=pt, rule=r["point"], c_lo=lo, c_hi=hi, w=round(w, 4),
                    rps=f(r["req_s_gpu"]), tps=f(r["actual_prefill_tok_s_gpu"]), mean=f(r["ttft_mean_s"]),
                    p50=f(r["ttft_p50_s"]), p90=f(r["ttft_p90_s"]), p99=f(r["ttft_p99_s"]), busy=f(r["busy_pct"]),
                    drift=f(r["half_drift_pct"]), oldest=f(r["oldest_unfinished_s"])))
    # Analyzer C (analyze.py points()): 1 s point -> bracket end nearer the weight; peak -> its C
    an_c[(tr, lay, pt)] = (hi if w >= .5 else lo) if pt == "ttft" else lo
D["ops"] = sorted(ops, key=lambda o: (o["trace"], o["pt"], LAYOUTS.index(o["layout"])))

# ---- every run of the sweep ----
D["curves"] = sorted(
    [dict(trace=page(r["trace"], r["layout"])[0], layout=page(r["trace"], r["layout"])[1], c=int(r["c"]), n=int(r["n"]),
          rps=f(r["req_s_gpu"]), tps=f(r["actual_prefill_tok_s_gpu"]), mean=f(r["ttft_mean_s"]), p50=f(r["ttft_p50_s"]),
          p90=f(r["ttft_p90_s"]), p99=f(r["ttft_p99_s"]), busy=f(r["busy_pct"]), drift=f(r["half_drift_pct"]),
          oldest=f(r["oldest_unfinished_s"])) for r in rows("curves.csv")],
    key=lambda o: (o["trace"], LAYOUTS.index(o["layout"]), o["c"]))

# ---- Analyzer rungs: one eff row per (trace, layout, point); a run may serve both points ----
rung = {r["run"]: r for r in rows("rungs.csv") if r["policy"] == "unlocked"}
eff = []
for (tr, lay, pt), c in an_c.items():
    src_trace = next(k for k, v in TRACE.items() if v == tr)
    src_lay = next((k for k, v in PAGE.items() if v == lay), lay)
    run = f"{src_trace}_{src_lay}_c{c}"
    r = rung[run]
    o = dict(run=run, trace=tr, layout=lay, name=NAME[lay], ep=EP.get(lay, "EP8"), c=c, pt=pt)
    o.update({k: f(r[k]) for k in RUNG_KEYS})
    o["per_loc_na"] = int(r["per_location_unavailable"] or 0)
    eff.append(o)
D["eff"] = sorted(eff, key=lambda o: (o["trace"], o["pt"], LAYOUTS.index(o["layout"])))
runs = {o["run"] for o in eff}
assert runs == set(rung), set(rung) ^ runs
D["eff_layouts"] = [[k, NAME[k]] for k in LAYOUTS]

kinds = []
for r in rows("kinds.csv"):
    if r["policy"] != "unlocked" or r["run"] not in runs:
        continue
    o = dict(run=r["run"], cat=CAT[r["category"]], bound=r["bound_sampled"], share=f(r["share_of_busy_kernel_time"]))
    o.update({k: f(r[k]) for k in KIND_KEYS})
    kinds.append(o)
D["eff_kinds"] = kinds

agg = {}
for r in rows("locations.csv"):
    if r["policy"] != "unlocked" or r["run"] not in runs:
        continue
    a = agg.setdefault((r["run"], CAT[r["category"]], r["kind"]), {k: 0.0 for k in LV_KEYS} | {"r6na": False})
    for k in LV_KEYS:
        v = f(r[k])
        if v is None:
            a["r6na"] |= k == "R6"
        else:
            a[k] += v
D["eff_kindlv"] = [dict(run=k[0], cat=k[1], kind=k[2], policy="unlocked",
                        **{kk: (None if kk == "R6" and v["r6na"] else round(vv, 5)) for kk, vv in v.items() if kk != "r6na"})
                   for k, v in agg.items()]

# ---- necessary FLOPs per category (model.work), per 1M prefill tokens ----
# MegaMoE: model.work reports min_flops = 0 for mega_moe leaves (and compute_gpu_s = 0 where the leaf is memory-bound),
# and compute_gpu_s x peak varies with the deployment's batch, so the category takes the config formula, which does not
# depend on the deployment (model/config/minimax_m4.json: 68 layers, first_k_dense_replace 4 -> 64 MoE layers,
# hidden 7168, moe_intermediate 5120, top-4 + 1 shared expert, 384-way gate):
MOE_FLOPS = (64 * 2 * 3 * 7168 * 5120 * (4 + 1) + 64 * 2 * 7168 * 384) * 1e6   # 70.81 PFLOP per 1M tokens
# Other categories sum model.work min_flops; a category with any leaf lacking necessary work reports none.
COMM = {"all_reduce", "all_reduce_fusion", "all_reduce_residual_rms_norm", "all_gather", "reduce_scatter",
        "all_to_all", "moe_alltoall", "moe_ep_all_gather", "moe_ep_quantized_all_gather", "row_all_gather",
        "fixed_collective", "moe_ep_reduce_scatter", "broadcast", "gather", "scatter", "send", "recv"}


def category(kind, name):  # = optimality_reduce.category
    if kind in COMM or kind.startswith(("p2p", "nccl", "comm")):
        return "comm"
    if kind in ("mega_moe", "mega_gate"):
        return "MegaMoE (+gate)"
    if kind == "sparse_shared_kv_mqa_attention":
        return "attention MSA2"
    if ".indexer." in name:
        return "indexer"
    if "gemm" in kind:
        return "GEMM"
    return "other (norm/rope/KV/act/embed)"


flops, miss = {}, []
for run in sorted(runs):
    d = SNAP / run
    if not (d / "payloads/optimality_waterfall.json").exists():
        miss.append(run)
        continue
    scale = 1e6 / json.load(open(d / "summary.json"))["prefill_tokens"]
    pay = json.load(open(d / "payloads/optimality_waterfall.json"))
    cl = next(x for x in pay["aggregate_kernel_ladders"] if x["level"] == "cluster")
    out = {}
    for k in cl["kernels"]:
        nw, c = k.get("necessary_work"), CAT[category(k["kind"], k["name"])]
        a = out.setdefault(c, dict(flops=0.0, bytes=0.0, nec_s=0.0, nw_missing=0))
        if not nw:
            a["nw_missing"] += 1
            continue
        if c != "moe":
            a["flops"] += nw["min_flops"] * scale
        a["bytes"] += nw["min_bytes"] * scale
        a["nec_s"] += nw["necessary_gpu_s"] * scale
    for c, a in out.items():
        if c == "moe":
            a["flops"], a["nw_missing"] = MOE_FLOPS, 0
        elif a["nw_missing"]:
            a["flops"] = 0.0
    flops[run] = out
assert not miss, miss
D["flops"] = flops
D["peaks"] = dict(gpu="B200-SXM-180GB", fp8_tflops=4500, bf16_tflops=2250, fp4_tflops=9000, hbm_tbps=8.0)

S = D["sources"]
for k in ("step1_ops", "verify", "impact_decode", "impact_prefill", "validation", "missing", "eff_rungs", "eff_kinds",
          "eff_kinds_db5", "eff_tables", "eff_table_old", "ttft_db7", "eff_locations", "eff_rungs_db8", "eff_kinds_db8",
          "eff_locations_db8", "eff_compare_db8", "ops_tps", "ops_v31"):
    S.pop(k, None)
S.update({
    "prefill_branch": BRANCH,
    "prefill_curves": "experiments/m4_prefill/results/curves.csv",
    "prefill_ops": "experiments/m4_prefill/results/operating_points.csv",
    "prefill_rungs": "experiments/m4_prefill/results/rungs.csv",
    "prefill_kinds": "experiments/m4_prefill/results/kinds.csv",
    "prefill_locations": "experiments/m4_prefill/results/locations.csv",
    "prefill_flops": f"{SNAP}/<run>/payloads/optimality_waterfall.json (model.work necessary_work, cluster level)",
    "prefill_scripts": "experiments/m4_prefill/{run,points,analyze,optimality_reduce}.py",
})
json.dump(D, open(H / "data.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(f"ops {len(D['ops'])}  curves {len(D['curves'])}  eff {len(eff)} ({len(runs)} runs)  kinds {len(kinds)}  "
      f"kindlv {len(D['eff_kindlv'])}  flops {len(flops)}")
for run, a in flops.items():
    m = {c: v["nw_missing"] for c, v in a.items() if v["nw_missing"]}
    if m:
        print("FLOPs n/a", run, m)
