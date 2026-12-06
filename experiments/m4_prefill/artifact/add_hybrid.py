"""Add the PP x DP hybrid operating points to data.json as D.hyb, plus the Analyzer rows of the v6 scheduler. Run before build3.py.

Hybrid rows: same-library PP8 and the base (no late binding) PP2xDP4 / PP4xDP2 from results_hybrid_r5 (base rows, unchanged runs);
scheduler v6 (wt-m4-ppsched 6daf59dd, per-rank floor = max_batch_tokens/dp) PP2xDP4 = pp2dp4_late_even_fl2048, PP4xDP2 = pp4dp2_late_even_fl4096
from results_v6_floor. The page keeps the layout keys pp2dp4_late_even / pp4dp2_late_even for the v6 rows.
"""
import csv, json
from pathlib import Path
H = Path(__file__).resolve().parent
PH = Path("/raid/kanzhu/ServingStudio/wt-m4-pphybrid/logs/20261205_pphybrid")
R5 = PH / "snapshots/r5"
NAME = {"pp8": "PP8（同 DB 对照）", "pp4dp2": "PP4×DP2", "pp2dp4": "PP2×DP4"}
V6 = {"pp2dp4_late_even_fl2048": ("pp2dp4", "PP2×DP4（v6）"), "pp4dp2_late_even_fl4096": ("pp4dp2", "PP4×DP2（v6）")}
rows = []
def row(r, lay, base, var, name):
    return dict(trace=r["trace"], layout=lay, base=base, var=var, name=name, pt="ttft" if r["point"].startswith("TTFT") else "sat",
        c_lo=int(r["c_lo"]), c_hi=int(r["c_hi"]), rps=float(r["req_s_gpu"]), tps=float(r["actual_prefill_tok_s_gpu"]),
        mean=float(r["ttft_mean_s"]), p50=float(r["ttft_p50_s"]), p90=float(r["ttft_p90_s"]), p99=float(r["ttft_p99_s"]), busy=float(r["busy_pct"]),
        drift=float(r["half_drift_pct"]))
for r in csv.DictReader(open(R5 / "results_hybrid_r5/operating_points.csv")):
    if r["trace"] == "agentx" and r["layout"] in NAME: rows.append(row(r, r["layout"], r["layout"], "", NAME[r["layout"]]))
for r in csv.DictReader(open(PH / "results_v6_floor/operating_points.csv")):
    if r["trace"] == "agentx" and r["layout"] in V6:
        b, nm = V6[r["layout"]]; rows.append(row(r, b + "_late_even", b, "_late_even", nm))
D = json.load(open(H / "data.json")); D["hyb"] = rows
# floor sweep (AgentX, v6 scheduler): the per-rank floor of the page's two layouts and its neighbours
D["hyb_floor"] = [dict(layout=r["layout"], pt="ttft" if r["point"].startswith("TTFT") else "sat", rps=float(r["req_s_gpu"]), p50=float(r["ttft_p50_s"]), p99=float(r["ttft_p99_s"]))
                  for r in csv.DictReader(open(PH / "results_v6_floor/operating_points.csv")) if r["trace"] == "agentx"]
json.dump(D, open(H / "data.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(len(rows), "hybrid rows")

# ---- Analyzer rungs / kinds / kernel levels: v6 (opt_v6, unlocked) and PP2xDP4 base saturation c768 (opt_r3) ----
import math
OPT_R3 = PH / "opt_r3"
OPT_V6 = PH / "opt_v6"
def f(x):
    try:
        v = float(x); return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None
def rws(p): return list(csv.DictReader(open(p)))
# 1 s point: nearer end of the two-C bracket (w = weight of the upper end): pp2dp4 w 0.655 -> c448, pp4dp2 w 0.278 -> c416
PT = {("pp2dp4", 768): "sat", ("pp2dp4_late_even_fl2048", 448): "ttft", ("pp2dp4_late_even_fl2048", 640): "sat",
      ("pp4dp2_late_even_fl4096", 416): "ttft", ("pp4dp2_late_even_fl4096", 576): "sat"}
KEY = {"pp2dp4": "pp2dp4", "pp2dp4_late_even_fl2048": "pp2dp4_late_even", "pp4dp2_late_even_fl4096": "pp4dp2_late_even"}
EPN = {"pp2dp4": "EP4 · v6", "pp4dp2": "EP2 · v6"}
CAT = {"MegaMoE (+gate)": "moe", "GEMM": "gemm", "attention MSA2": "attn", "indexer": "idx", "comm": "comm", "other (norm/rope/KV/act/embed)": "other"}
for k in ("eff", "eff_kinds", "eff_kindlv", "ttft"):
    D[k] = [x for x in D[k] if not x.get("hyb")]
hyb_by = {(h["layout"], h["pt"]): h for h in rows}
def opt_rows(name):
    want = {f"agentx_{l}_c{c}" for l, c in PT}
    return [r for d in (OPT_V6, OPT_R3) for r in rws(d / name) if r["run"] in want and ((d == OPT_R3) == (r["run"].startswith("agentx_pp2dp4_c")))]
for r in opt_rows("rungs.csv"):
    key = (r["layout"], int(r["concurrency"]))
    if r["policy"] != "unlocked" or key not in PT: continue
    pt = PT[key]; lay = KEY[r["layout"]]; h = hyb_by[(lay, pt)]
    o = dict(run="hyb_" + r["run"], trace=r["trace"], layout=lay, name=h["name"], ep=EPN[h["base"]] if h["var"] else "EP4 · 基础版", c=int(r["concurrency"]), pt=pt, hyb=True)
    for k in ["R0", "R1", "R2", "R3", "R4a", "R4b", "R5", "R6", "R7", "idle", "imbalance", "imbalance_routing", "config_gap", "kernel_gap", "power_gap", "hardware_gap", "redundant", "prefill_tok_s_per_gpu"]:
        o[k] = f(r[k])
    o["per_loc_na"] = int(r["per_location_unavailable"] or 0)
    D["eff"].append(o)
    D["ttft"].append(dict(trace=r["trace"], layout=lay, pt=pt, c=(str(h["c_lo"]) if h["c_lo"] == h["c_hi"] else f"{h['c_lo']}–{h['c_hi']}"), n=None, p50=h["p50"], p90=h["p90"], p99=h["p99"], hyb=True))
runs = {o["run"] for o in D["eff"] if o.get("hyb")}
for r in opt_rows("kinds.csv"):
    if r["policy"] != "unlocked" or "hyb_" + r["run"] not in runs: continue
    o = {"run": "hyb_" + r["run"], "cat": CAT[r["category"]], "bound": r["bound_sampled"], "share": f(r["share_of_busy_kernel_time"]), "hyb": True}
    for k in ["observed", "R3", "R4a", "R4b", "R5", "R6", "kernel_gap", "routing_imbalance", "R4a_over_observed"]: o[k] = f(r[k])
    o["db5_observed"] = None
    D["eff_kinds"].append(o)
agg = {}
for r in opt_rows("locations.csv"):
    if r["policy"] != "unlocked" or "hyb_" + r["run"] not in runs: continue
    a = agg.setdefault(("hyb_" + r["run"], CAT.get(r["category"], r["category"]), r["kind"]), {k: 0.0 for k in ("observed", "R2", "R4a", "R5", "R6", "kernel_gap")} | {"r6na": False})
    for k in ("observed", "R2", "R4a", "R5", "R6", "kernel_gap"):
        v = f(r[k])
        if v is None:
            if k == "R6": a["r6na"] = True
        else: a[k] += v
for k, v in agg.items():
    D["eff_kindlv"].append(dict(run=k[0], cat=k[1], kind=k[2], policy="unlocked", hyb=True, **{kk: (None if kk == "R6" and v["r6na"] else round(vv, 5)) for kk, vv in v.items() if kk != "r6na"}))
json.dump(D, open(H / "data.json", "w"), ensure_ascii=False, separators=(",", ":"))
print("analyzer runs", sorted(runs))

# ---- throughput at the work point (step1 protocol: 1-3 h window, 1 s point linearly interpolated between the two C) ----
# Same source as the page's req/s (step1 operating_points.csv); actual_prefill_tok_s_gpu comes from the matching curves.csv.
S1 = Path("/raid/kanzhu/ServingStudio/wt-m4-method/logs/20261204_method/step1")
def interp(opfile, curvefile, layname, curve_lay=None):
    cur = {(r["trace"], r["layout"], int(r["c"])): r for r in rws(S1 / curvefile)}
    out = []
    for r in rws(S1 / opfile):
        lo, hi, w = int(r["c_lo"]), int(r["c_hi"]), float(r["weight_hi"])
        a, b = cur[(r["trace"], curve_lay or r["layout"], lo)], cur[(r["trace"], curve_lay or r["layout"], hi)]
        v = lambda k: float(a[k]) + (float(b[k]) - float(a[k])) * w
        out.append(dict(trace=r["trace"], layout=layname or r["layout"], pt="ttft" if r["point"].startswith("TTFT") else "sat",
                        c_lo=lo, c_hi=hi, rps=v("req_s_gpu"), tps=v("actual_prefill_tok_s_gpu"), rps_file=float(r["req_s_gpu"])))
    return out
ops = interp("operating_points.csv", "curves.csv", None)
ideal = interp("ideal_points.csv", "ideal_curves.csv", "virtual", "virtual")
for o in ops:  # the interpolation must reproduce the req/s already on the page
    assert abs(o["rps"] - o["rps_file"]) < 1e-3 * max(1, o["rps_file"]), o
D["ops"] = [{k: v for k, v in o.items() if k != "rps_file"} for o in ops + ideal]
D["sources"]["ops_tps"] = str(S1 / "operating_points.csv") + " + curves.csv (interpolated); ideal: ideal_points.csv + ideal_curves.csv"
json.dump(D, open(H / "data.json", "w"), ensure_ascii=False, separators=(",", ":"))
print("ops", len(D["ops"]))

# ---- TraceLab v3.1: 4 h runs on v31w300r10.csv (v31 with every tool wait clipped at 300 s, 10 shuffled copies), 2-4 h window ----
# (wt-m4-pphybrid results_w300_{hybrid,base,v6}). Replaces every earlier v31 prefill number (ops, TTFT) and drops the old v31 Analyzer rows.
# "observed peak" rows (busy never reaches 94 %: CP1, CP2, TP8) are kept as they come from the selection rule.
V31 = [PH / "results_w300_hybrid", PH / "results_w300_base"]
def v31_rows():
    out, seen = [], set()
    for d in V31:
        for r in rws(d / "operating_points.csv"):
            lay = r["layout"]
            if lay.startswith(("pp2dp4", "pp4dp2")) or (lay, r["point"]) in seen: continue   # hybrids come from results_w300_v6
            seen.add((lay, r["point"]))
            out.append(dict(layout=lay, pt="ttft" if r["point"].startswith("TTFT") else "sat", c_lo=int(r["c_lo"]), c_hi=int(r["c_hi"]), rps=float(r["req_s_gpu"]),
                            tps=float(r["actual_prefill_tok_s_gpu"]), p50=float(r["ttft_p50_s"]), p90=float(r["ttft_p90_s"]), p99=float(r["ttft_p99_s"]),
                            drift=float(r["half_drift_pct"]), rule=("observed peak" if r["point"] == "observed peak" else "")))
    return out
vr = v31_rows()
D["ops"] = [o for o in D["ops"] if o["trace"] != "v31"] + [dict(trace="v31", layout=o["layout"], pt=o["pt"], c_lo=o["c_lo"], c_hi=o["c_hi"], rps=o["rps"], tps=o["tps"], drift=o["drift"]) for o in vr]
D["ttft"] = [t for t in D["ttft"] if t["trace"] != "v31"] + [dict(trace="v31", layout=o["layout"], pt=o["pt"], c=(str(o["c_lo"]) if o["c_lo"] == o["c_hi"] else f"{o['c_lo']}–{o['c_hi']}"),
        n=None, p50=o["p50"], p90=o["p90"], p99=o["p99"], drift=o["drift"], rule=o["rule"]) for o in vr]
isv31 = lambda run: "_v31_" in run or run.startswith("v31")
old = {o["layout"]: (o["name"], o["ep"]) for o in D["eff"] if o["trace"] == "v31"}
# v31 hybrids: base (old least-loaded placement) from results_w300_hybrid, scheduler v6 from results_w300_v6
V6S = PH / "results_w300_v6"
for src, wanted in ((V31[0], NAME.keys() - {"pp8"}), (V6S, V6.keys())):
    for r in rws(src / "operating_points.csv"):
        if r["layout"] not in wanted: continue
        b, nm = V6[r["layout"]] if r["layout"] in V6 else (r["layout"], NAME[r["layout"]])
        h = row({**r, "trace": "v31"}, (b + "_late_even") if r["layout"] in V6 else r["layout"], b, "_late_even" if r["layout"] in V6 else "", nm)
        D["hyb"].append(h)
for k in ("eff", "eff_db7", "eff_kinds", "eff_kinds_db7", "eff_kindlv", "eff_kindlv_db7", "db8_compare"):
    if k in D:
        n0 = len(D[k]); D[k] = [x for x in D[k] if x.get("trace") != "v31" and not isv31(x.get("run", ""))]
        print(k, n0, "->", len(D[k]))
# DP8 + new scheduler (pipeline-head worker, pp_size 1, dp 8, v6 scheduler, floor 8192/8 = 1024); layout pp1dp8_late_even_fl1024 (Analyzer on TraceLab only).
# The dp8 / pp1dp8 rows in the same files are controls and are not used.
for d, tr in (("results_dp8sched_v6_agentx", "agentx"), ("results_dp8sched_v6_v31w300", "v31")):
    for r in rws(PH / d / "operating_points.csv"):
        if r["layout"] == "pp1dp8_late_even_fl1024":
            D["hyb"].append(row({**r, "trace": tr}, "pp1dp8_late_even", "pp1dp8", "_late_even", "DP8 + 新调度"))
# ---- TraceLab Analyzer (opt_w300, unlocked): the 1 s bracket end nearer the interpolation weight, and the saturation C of every layout ----
OPT_W = PH / "opt_w300"
LK = {"pp2dp4_late_even_fl2048": "pp2dp4_late_even", "pp4dp2_late_even_fl4096": "pp4dp2_late_even", "pp1dp8_late_even_fl1024": "pp1dp8_late_even"}
HYBN = {"pp2dp4_late_even": ("PP2×DP4（v6）", "EP4 · v6"), "pp4dp2_late_even": ("PP4×DP2（v6）", "EP2 · v6"), "pp1dp8_late_even": ("DP8 + 新调度", "EP8 · v6")}
sel = {}   # (layout, C) -> pt
for d in (PH / "results_w300_hybrid", PH / "results_w300_base", PH / "results_w300_v6", PH / "results_dp8sched_v6_v31w300"):
    for r in rws(d / "operating_points.csv"):
        lay = r["layout"]
        if lay in ("dp8", "pp1dp8") and "dp8sched" in str(d): continue
        if lay in ("pp2dp4", "pp4dp2") or lay == "pp2dp4_late_even" or lay == "pp4dp2_late_even": continue   # base hybrids: no Analyzer; no-floor rows ignored
        if r["point"].startswith("TTFT"):
            sel[(lay, int(r["c_hi"]) if float(r["weight_hi"]) >= 0.5 else int(r["c_lo"]))] = "ttft"
        else:
            sel[(lay, int(r["c_lo"]))] = "sat"
wruns = {}
for r in rws(OPT_W / "rungs.csv"):
    key = (r["layout"], int(r["concurrency"]))
    if r["policy"] != "unlocked" or key not in sel: continue
    lay = LK.get(r["layout"], r["layout"]); pt = sel[key]
    name, ep = HYBN.get(lay, old.get(lay, (lay, "")))
    o = dict(run=r["run"], trace="v31", layout=lay, name=name, ep=ep, c=int(r["concurrency"]), pt=pt, hyb=lay in HYBN)
    for k in ["R0", "R1", "R2", "R3", "R4a", "R4b", "R5", "R6", "R7", "idle", "imbalance", "imbalance_routing", "config_gap", "kernel_gap", "power_gap", "hardware_gap", "redundant", "prefill_tok_s_per_gpu"]:
        o[k] = f(r[k])
    o["per_loc_na"] = int(r["per_location_unavailable"] or 0)
    D["eff"].append(o); wruns[r["run"]] = o
for r in rws(OPT_W / "kinds.csv"):
    if r["policy"] != "unlocked" or r["run"] not in wruns: continue
    o = {"run": r["run"], "cat": CAT[r["category"]], "bound": r["bound_sampled"], "share": f(r["share_of_busy_kernel_time"]), "hyb": wruns[r["run"]]["hyb"]}
    for k in ["observed", "R3", "R4a", "R4b", "R5", "R6", "kernel_gap", "routing_imbalance", "R4a_over_observed"]: o[k] = f(r[k])
    o["db5_observed"] = None
    D["eff_kinds"].append(o)
aggw = {}
for r in rws(OPT_W / "locations.csv"):
    if r["policy"] != "unlocked" or r["run"] not in wruns: continue
    a = aggw.setdefault((r["run"], CAT.get(r["category"], r["category"]), r["kind"]), {k: 0.0 for k in ("observed", "R2", "R4a", "R5", "R6", "kernel_gap")} | {"r6na": False})
    for k in ("observed", "R2", "R4a", "R5", "R6", "kernel_gap"):
        v = f(r[k])
        if v is None:
            if k == "R6": a["r6na"] = True
        else: a[k] += v
for k, v in aggw.items():
    D["eff_kindlv"].append(dict(run=k[0], cat=k[1], kind=k[2], policy="unlocked", hyb=wruns[k[0]]["hyb"], **{kk: (None if kk == "R6" and v["r6na"] else round(vv, 5)) for kk, vv in v.items() if kk != "r6na"}))
print("w300 analyzer runs", len(wruns))

D["sources"]["ops_v31"] = "wt-m4-pphybrid/logs/20261205_pphybrid/results_w300_{hybrid,base,v6}/{operating_points,curves}.csv (4 h, v31w300r10, 2-4 h window)"
json.dump(D, open(H / "data.json", "w"), ensure_ascii=False, separators=(",", ":"))
print("v31 ops", len(vr), "hyb total", len(D["hyb"]))
