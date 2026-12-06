"""Add the v2 blocks (prefill efficiency ladder, TTFT, kernel notes) to data.json.

data.json starts as the v1 extract (m4_report/extract.py output, frozen copy). This script
only adds or overwrites the v2 keys, so it can be rerun after the upstream files change:
    python3 extract_v2.py && python3 build.py
Stdlib only. Every block's source path is recorded in data["sources"].
"""
import csv, json, math
from pathlib import Path

R = Path("/raid/kanzhu/ServingStudio")
H = Path(__file__).resolve().parent
OP = R / "wt-m4-pricing/logs/20261205_0_m4_pricing/optimality_prefill"
S = {
    "eff_rungs": OP / "new_sustained/rungs.csv",
    "eff_kinds": OP / "new_sustained/kinds.csv",
    "eff_kinds_db5": OP / "db5_compare/kinds.csv",
    "eff_rungs_db8": OP / "db8/rungs.csv",
    "eff_kinds_db8": OP / "db8/kinds.csv",
    "eff_locations_db8": OP / "db8/locations.csv",
    "eff_compare_db8": OP / "db8/compare.csv",
    "eff_tables": OP / "IDEAL.md",
    "eff_table_old": OP / "TABLE.md",
    "ttft_db7": R / "wt-m4-pricing/logs/20261205_0_m4_pricing/headline_ttft_db7.csv",
    "evolution": R / "m4-explore/evolution",
}

D = json.load(open(H / "data.json"))
D["sources"].update({k: str(v) for k, v in S.items()})


def f(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def rows(p):
    return list(csv.DictReader(open(p)))


# The kept list has two points per deployment: the TTFT 1 s point and the saturation point.
# The lower concurrency is the TTFT 1 s point, except v31 ideal (c1152 TTFT 1 s, c576 observed peak).
def point_kind(trace, layout, c, cs):
    if layout == "virtual" and trace == "v31":
        return "ttft" if c == 1152 else "sat"
    return "ttft" if c == min(cs) else "sat"


LAYOUTS = ["virtual", "dp8", "pp8", "owner_g4", "owner_g8", "cp1", "cp2", "cp4", "cp8", "tp8"]
NAME = {"virtual": "ideal", "dp8": "DP8", "pp8": "PP8", "owner_g4": "owner g4", "owner_g8": "owner g8",
        "cp1": "CP-TP g1", "cp2": "CP-TP g2", "cp4": "CP-TP g4", "cp8": "CP-TP g8", "tp8": "TP8"}
EP = {"virtual": "EP1 虚拟", "pp8": "EP1"}

def load_eff(rungs_path):
  rr = [r for r in rows(rungs_path) if r["policy"] == "unlocked"]
  cs = {}
  for r in rr:
      cs.setdefault((r["trace"], r["layout"]), []).append(int(r["concurrency"]))
  eff = []
  for r in rr:
      c = int(r["concurrency"])
      o = {"run": r["run"], "trace": r["trace"], "layout": r["layout"], "name": NAME[r["layout"]],
           "ep": EP.get(r["layout"], "EP8"), "c": c, "pt": point_kind(r["trace"], r["layout"], c, cs[(r["trace"], r["layout"])])}
      for k in ["R0", "R1", "R2", "R3", "R4a", "R4b", "R5", "R6", "R7", "idle", "imbalance", "imbalance_routing",
                "config_gap", "kernel_gap", "power_gap", "hardware_gap", "redundant", "prefill_tok_s_per_gpu"]:
          o[k] = f(r[k])
      o["per_loc_na"] = int(r["per_location_unavailable"] or 0)
      eff.append(o)
  eff.sort(key=lambda o: (o["trace"], o["pt"], LAYOUTS.index(o["layout"])))
  return eff
D["eff_db7"] = load_eff(S["eff_rungs"])
D["eff"] = load_eff(S["eff_rungs_db8"])
D["eff_layouts"] = [[k, NAME[k]] for k in LAYOUTS]

CAT = {"MegaMoE (+gate)": "moe", "GEMM": "gemm", "attention MSA2": "attn", "indexer": "idx", "comm": "comm",
       "other (norm/rope/KV/act/embed)": "other"}
db5 = {(r["run"], r["category"]): f(r["observed"]) for r in rows(S["eff_kinds_db5"]) if r["policy"] == "unlocked"}
def load_kinds(kinds_path):
  kinds = []
  for r in rows(kinds_path):
      if r["policy"] != "unlocked":
          continue
      o = {"run": r["run"], "cat": CAT[r["category"]], "bound": r["bound_sampled"], "share": f(r["share_of_busy_kernel_time"])}
      for k in ["observed", "R3", "R4a", "R4b", "R5", "R6", "kernel_gap", "routing_imbalance", "R4a_over_observed"]:
          o[k] = f(r[k])
      o["db5_observed"] = db5.get((r["run"], r["category"]))
      kinds.append(o)
  return kinds
D["eff_kinds_db7"] = load_kinds(S["eff_kinds"])
D["eff_kinds"] = load_kinds(S["eff_kinds_db8"])

# TTFT from the db7 step-1 reruns (coordinates are the step-1 lane's, not the kept efficiency points).
tt = []
for r in rows(S["ttft_db7"]):
    if r["lane"] not in ("step1", "step1_ideal"):
        continue
    parts = r["coordinate"].split()
    trace, lay = parts[0], parts[1]
    lay = "virtual" if lay == "ideal" else lay
    c = int(parts[-1].lstrip("c"))
    pt = "ttft" if "TTFT" in r["coordinate"] else "sat"
    tt.append({"trace": trace, "layout": lay, "pt": pt, "c": c, "n": int(r["new_n"]),
               "p50": f(r["new_ttft_p50_ms"]) / 1000, "p90": f(r["new_ttft_p90_ms"]) / 1000, "p99": f(r["new_ttft_p99_ms"]) / 1000})
D["ttft"] = tt

# ---- v3: decode / wide-EP frontier and at-100 table on db7 (same parse as extract.py, pricing tree) ----
PR = R / "wt-m4-pricing/logs"
S3 = {"step2_points_db7": PR / "20261204_method/step2/points.csv", "scale_points_db7": PR / "20261204_scale/points.csv",
      "scale_at100_db7": PR / "20261204_scale/at100.csv",
      "headline_3col": PR / "20261205_0_m4_pricing/headline_3col.csv",
      "result_db7": PR / "20261205_0_m4_pricing/RESULT_db7.md",
      "attribution": PR / "20261205_0_m4_pricing/attribution",
      "tech_report": R / "wt-minimax-m4/tmp/m4.pdf"}
D["sources"].update({k: str(v) for k, v in S3.items()})
dec = []
for r in rows(S3["step2_points_db7"]):
    if r["cohort"] != "full":
        continue
    dec.append(dict(trace=r["trace"], layout=r["layout"], ep=8, k=int(r["k"]), c=int(r["concurrency"]),
                    user=f(r["user_tok_s"]), out=f(r["out_tok_s_gpu"]), tot=f(r["logical_tok_s_gpu"]),
                    rps=f(r["req_s_gpu"]), usd=f(r["usd_1k_req"]), batch=f(r["batch_mean"]), status="EP8_SIM"))
for r in rows(S3["scale_points_db7"]):
    if r["cohort"] != "full":
        continue
    dec.append(dict(trace=r["trace"], layout=r["layout"], ep=int(r["ep"]), k=int(r["k"]), c=int(r["concurrency"]),
                    user=f(r["user_tok_s"]), out=f(r["out_tok_s_gpu"]), tot=f(r["logical_tok_s_gpu"]),
                    rps=f(r["req_s_gpu"]), usd=f(r["usd_1k_req"]), batch=f(r["avg_batch"]), status=r["status"]))
uniq = {}
for d in dec:
    uniq[(d["trace"], d["layout"], d["ep"], d["k"], d["c"])] = d
D["decode_db7"] = sorted(uniq.values(), key=lambda d: (d["trace"], d["layout"], d["ep"], d["k"], d["c"]))
D["at100_db7"] = []
for r in rows(S3["scale_at100_db7"]):
    if r["k"] != "8":
        continue
    D["at100_db7"].append(dict(trace=r["trace"], layout=r["layout"], ep=int(r["ep"]), status=r["status"], reach=r["reach"],
                               c_fast=r["c_fast"], c_slow=r["c_slow"], out=f(r["out_tok_s_gpu"]), tot=f(r["logical_tok_s_gpu"]),
                               rps=f(r["req_s_gpu"]), usd=f(r["usd_1k_req"]),
                               ge_out=f(r["best_ge100_output"]), ge_tot=f(r["best_ge100_total"]),
                               ge_user=f(r["best_ge100_user"]), ge_c=r["best_ge100_c"]))
h3 = []
for r in rows(S3["headline_3col"]):
    o = {"lane": r["lane"], "coord": r["coordinate"], "basis": r["tput_basis"]}
    for col in ("adhoc", "db5", "db7"):
        o[col] = {k: f(r[f"{col}_{k}"]) for k in ("n", "p50", "p90", "p99", "tok_s_gpu", "gpu_s_per_1M")}
    h3.append(o)
D["h3"] = h3

# Kernel evolution (H128 MSA2 prefill main point), from the evolution lane's same-condition remeasure.
EVO = S["evolution"] / "h128"
D["sources"]["evolution_measure"] = str(EVO / "measure.csv")
D["sources"]["evolution_versions"] = str(EVO / "versions.csv")
if (EVO / "measure.csv").exists():
    ver = {r["version"]: r for r in rows(EVO / "versions.csv")}
    evo = []
    for r in rows(EVO / "measure.csv"):
        if not r["shape"].startswith("main_"):
            continue
        v = ver[r["version"]]
        evo.append({"order": int(v["order"]), "version": r["version"], "date": v["date"], "change": v["change"],
                    "us": f(r["cupti_med_us"]), "cycles": f(r["sm_cycles_max"]), "mhz": f(r["avg_clock_mhz"]),
                    "tensor": f(r["tensor_active_pct"]), "peak_frac": f(r["useful_flop_cyc_pct_peak"]) / 100})
    evo.sort(key=lambda o: o["order"])
    D["evolution"] = evo
else:
    D["evolution"] = None

# ---- v3: kernel-level drill-down (category -> kind) from locations.csv ----
def kind_levels(path, policies=("unlocked",)):
    agg = {}
    for r in rows(path):
        if r["policy"] not in policies:
            continue
        key = (r["run"], CAT.get(r["category"], r["category"]), r["kind"], r["policy"])
        a = agg.setdefault(key, {k: 0.0 for k in ("observed", "R2", "R4a", "R5", "R6", "kernel_gap")} | {"r6na": False})
        for k in ("observed", "R2", "R4a", "R5", "R6", "kernel_gap"):
            v = f(r[k])
            if v is None:
                if k == "R6":
                    a["r6na"] = True
            else:
                a[k] += v
    return [dict(run=k[0], cat=k[1], kind=k[2], policy=k[3], **{kk: (None if kk == "R6" and v["r6na"] else round(vv, 5)) for kk, vv in v.items() if kk != "r6na"}) for k, v in agg.items()]
D["sources"]["eff_locations"] = str(OP / "new_sustained/locations.csv")
D["eff_kindlv_db7"] = kind_levels(OP / "new_sustained/locations.csv")
D["eff_kindlv"] = kind_levels(OP / "db8/locations.csv")

# ---- v3: version lists of every kernel family (evolution lane) ----
EV = S["evolution"]
D["evo_versions"] = {}
for fam in ("h128", "h16", "decode", "indexer", "megamoe"):
    p = EV / fam / "versions.csv"
    if p.exists():
        D["evo_versions"][fam] = [{k: r.get(k, "") for k in ("family", "order", "version", "date", "change", "status")} for r in rows(p)]
        D["sources"][f"evo_{fam}"] = str(p)

# ---- v3: decode optimality on db7 (separate lane); None when not produced ----
OD = R / "wt-m4-pricing/logs/20261205_0_m4_pricing/optimality_decode"
D["sources"]["dec_opt"] = str(OD)
if (OD / "rungs.csv").exists() and (OD / "kinds.csv").exists():
    D["dec_rungs"] = [{k: (f(v) if k not in ("run", "trace", "layout", "stage", "policy", "unit", "mapping_ids", "caveats") else v) for k, v in r.items()} for r in rows(OD / "rungs.csv")]
    dk = []
    for r in rows(OD / "kinds.csv"):
        o = {"run": r["run"], "policy": r["policy"], "cat": CAT.get(r["category"], r["category"]), "bound": r.get("bound_sampled", ""), "share": f(r.get("share_of_busy_kernel_time"))}
        for k in ["observed", "R2", "R3", "R4a", "R4b", "R5", "R6", "kernel_gap", "routing_imbalance", "R4a_over_observed"]:
            o[k] = f(r.get(k))
        dk.append(o)
    D["dec_kinds"] = dk
    D["dec_kindlv"] = kind_levels(OD / "locations.csv", ("unlocked", "locked")) if (OD / "locations.csv").exists() else []
else:
    D["dec_rungs"] = D["dec_kinds"] = D["dec_kindlv"] = None

# ---- v3: evolution, every measured shape (H128 complete; decode partial) ----
def evo_rows(fam_dir):
    vs = {(r["family"], r["version"]): r for r in rows(EV / fam_dir / "versions.csv")}
    out = []
    allr = rows(EV / fam_dir / "measure.csv")
    quiet = {(r["family"], r["version"], r["shape"]) for r in allr if r["extra"].startswith("quiet_rerun")}
    for r in allr:
        key = (r["family"], r["version"], r["shape"])
        is_q = r["extra"].startswith("quiet_rerun")
        if key in quiet and not is_q:
            continue  # overlapped reading superseded by the non-overlapping rerun
        v = vs.get((r["family"], r["version"]), {})
        out.append(dict(fam=r["family"], shape=r["shape"], version=r["version"], order=int(v.get("order") or 0),
                        timing=("quiet" if is_q else ("overlap" if r["extra"].startswith("overlapped") else "")),
                        us=f(r["cupti_med_us"]), cycles=f(r["sm_cycles_max"]), mhz=f(r["avg_clock_mhz"]),
                        tensor=f(r["tensor_active_pct"]), dram=f(r["dram_tput_pct"]), peak=f(r["useful_flop_cyc_pct_peak"]),
                        ok=r["correct"] == "pass", change=v.get("change", ""), src=v.get("frozen_path", ""), date=v.get("date", "")))
    return out
D["evo_h128"] = evo_rows("h128")
D["evo_h16"] = evo_rows("h16") if (EV / "h16/measure.csv").exists() else []
D["sources"]["evo_h16_measure"] = str(EV / "h16/measure.csv")
D["evo_dec"] = evo_rows("decode") if (EV / "decode/measure.csv").exists() else []
D["sources"]["evo_h128_measure"] = str(EV / "h128/measure.csv")
D["sources"]["evo_dec_measure"] = str(EV / "decode/measure.csv")

D["db8_compare"] = [{k: (f(v) if k not in ("trace", "deployment") else v) for k, v in r.items()} for r in rows(S["eff_compare_db8"])]

json.dump(D, open(H / "data.json", "w"), ensure_ascii=False, indent=1)
print("eff", len(D["eff"]), "kinds", len(D["eff_kinds"]), "ttft", len(tt))
