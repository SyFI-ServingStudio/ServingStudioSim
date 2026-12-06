"""usage: uv run --no-sync python experiments/m4_prefill/optimality_reduce.py <SNAP of analyze.py> [out dir]

Reduce the Analyzer optimality reports of the operating points into rungs/kinds/locations csv.

Unit: GPU·s per 1M prefill tokens (= GPU·µs per prefill token; ÷1000 for GPU·ms per prefill token).
Denominator: summary.json prefill_tokens (tokens actually prefilled over the whole run, the same
window as the Analyzer's R0 = span x GPUs).
R0..R5 from report["cluster"]; R6 = segmented_necessary, R7 = hardware_necessary (report cluster,
the waterfall's scope-fused bucket). Per-kernel values from payload aggregate_kernel_ladders level
cluster (R2..R6 per location; R0/R1 are not attributable per kernel).
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path

SNAP = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
FIELDS = ("real", "busy", "balanced", "per_config_best", "sustained_limit", "achievable_limit",
          "hardware_limit", "segmented_necessary", "hardware_necessary")
RUNGS = ("R0", "R1", "R2", "R3", "R4a", "R4b", "R5", "R6", "R7")
GAPS = ("idle", "imbalance", "config_gap", "kernel_gap", "power_gap", "hardware_gap", "redundant", "fusion")
COMM = {"all_reduce", "all_reduce_fusion", "all_reduce_residual_rms_norm", "all_gather", "reduce_scatter",
        "all_to_all", "moe_alltoall", "moe_ep_all_gather", "moe_ep_quantized_all_gather", "row_all_gather",
        "fixed_collective", "moe_ep_reduce_scatter", "broadcast", "gather", "scatter", "send", "recv"}


def category(kind, name):
    if kind in COMM or kind.startswith(("p2p", "nccl", "comm")):
        return "comm"
    if kind in ("mega_moe", "mega_gate"):
        return "MegaMoE (+gate)"
    if kind == "sparse_shared_kv_mqa_attention":
        return "attention MSA2"
    if ".indexer." in name:
        return "indexer"
    if "gemm" in kind:  # single_gemm, fused_ag_gemm, cute_gemm_rs (GEMM fused with its TP collective)
        return "GEMM"
    return "other (norm/rope/KV/act/embed)"


def deployment(rid):
    trace, rest = rid.split("_", 1)
    return trace, rest.rsplit("_c", 1)[0], int(rest.rsplit("_c", 1)[1])


def bounds(limits_root):
    """Sampled bound classes per kind (kernel-limits on 9 rows/worker; classes only)."""
    man = {}
    for p in (limits_root / "raw/cost_manifest").glob("*.json"):
        for s in json.loads(p.read_text())["sections"]:
            man[p.stem, s["section"]] = s["slots"]
    out = defaultdict(set)
    rows = json.loads((limits_root / "payloads/kernel_limits_leaves.json").read_text())["rows"]
    for e in rows:
        slots = man[f"worker_{e['pool_tag']}_{e['worker_id']}", e["section"]]
        for i, s in enumerate(slots):
            if e["ms"][i] <= 0:
                continue
            if not any(e[f][i] > 0 for f in ("flops", "local_bytes", "network_bytes")):
                continue
            for pol in ("locked", "unlocked"):
                out[category(s["kind"], s["name"]), pol].add(e[pol]["bound"][i])
    return out


def main():
    runs, kinds, locs = [], [], []
    for t in sorted(SNAP.glob("*/timing.json")):
        meta = json.loads(t.read_text())
        dest = Path(meta["snapshot"])
        rid = dest.name
        stage, (trace, layout, conc) = "production", deployment(rid)
        summ = json.loads((dest / "summary.json").read_text())
        # Ideal device: charged N GPUs (snapshot run_meta after ideal_device rescaling).
        summ["num_gpus"] = json.loads((dest / "raw/run_meta.json").read_text())["num_gpus"]
        tokens = summ["prefill_tokens"]
        scale = 1e6 / tokens
        bnd = bounds(Path(meta["limits"]))
        for policy, infix in (("unlocked", ""), ("locked", "_batch_locked")):
            rep = json.loads((dest / f"reports/optimality{infix}_report.json").read_text())
            pay = json.loads((dest / f"payloads/optimality{infix}_waterfall.json").read_text())
            c = rep["cluster"]
            r = [c.get(f, float("nan")) * scale for f in FIELDS]
            g = [a - b for a, b in zip(r, r[1:])]
            assert abs(sum(g[:6]) + r[6] - r[0]) < 1e-6 * r[0]
            imb_routing = c.get("imbalance_routing", {}).get("gpu_s", 0.0) * scale
            caveats = rep["meta"]["caveats"]
            row = dict(run=rid, trace=trace, layout=layout, concurrency=conc, stage=stage, policy=policy,
                       unit="GPU·s/1M prefill tokens", **dict(zip(RUNGS, r)), **dict(zip(GAPS, g)),
                       imbalance_routing=imb_routing, R4a_over_R0=r[4] / r[0], R5_over_R0=r[6] / r[0],
                       R6_over_R0=r[7] / r[0], prefill_tokens=tokens, gpus=summ["num_gpus"],
                       prefill_tok_s_per_gpu=summ["prefill_tok_s"] / summ["num_gpus"],
                       mapping_ids="|".join(rep["meta"].get("composed_location_mapping_ids") or []),
                       per_location_unavailable=sum("per-location necessary work unavailable" in x for x in caveats),
                       caveats=len(caveats))
            runs.append(row)
            cl = next(x for x in pay["aggregate_kernel_ladders"] if x["level"] == "cluster")
            agg = defaultdict(Counter)
            tot_obs = 0.0
            for k in cl["kernels"]:
                cat = category(k["kind"], k["name"])
                rr = k["rungs"]
                obs = rr["balanced"] + k.get("routing_imbalance", 0.0)
                tot_obs += obs
                v = dict(observed=obs, R2=rr["balanced"], R3=rr["per_config_best"], R4a=rr["sustained_limit"],
                         R4b=rr["achievable_limit"], R5=rr["hardware_limit"],
                         R6=rr.get("necessary_limit", float("nan")), routing_imbalance=k.get("routing_imbalance", 0.0))
                for kk, vv in v.items():
                    agg[cat][kk] += vv * scale
                locs.append(dict(run=rid, policy=policy, location=k["name"], kind=k["kind"], category=cat,
                                 **{kk: vv * scale for kk, vv in v.items()},
                                 config_gap=(v["R2"] - v["R3"]) * scale, kernel_gap=(v["R3"] - v["R4a"]) * scale,
                                 power_gap=(v["R4a"] - v["R4b"]) * scale, hardware_gap=(v["R4b"] - v["R5"]) * scale,
                                 redundant=(v["R5"] - v["R6"]) * scale))
            row["R7_ladder"] = cl["rungs"].get("hardware_necessary", float("nan")) * scale
            assert abs(sum(a["R2"] for a in agg.values()) - r[2]) < 1e-6 * r[2]
            for cat, a in sorted(agg.items(), key=lambda x: -x[1]["observed"]):
                kinds.append(dict(run=rid, trace=trace, layout=layout, concurrency=conc, policy=policy, category=cat,
                                  share_of_busy_kernel_time=a["observed"] / (tot_obs * scale),
                                  observed=a["observed"], R2=a["R2"], R3=a["R3"], R4a=a["R4a"], R4b=a["R4b"],
                                  R5=a["R5"], R6=a["R6"], routing_imbalance=a["routing_imbalance"],
                                  R4a_over_observed=a["R4a"] / a["observed"] if a["observed"] else float("nan"),
                                  config_gap=a["R2"] - a["R3"], kernel_gap=a["R3"] - a["R4a"],
                                  power_gap=a["R4a"] - a["R4b"], hardware_gap=a["R4b"] - a["R5"],
                                  redundant=a["R5"] - a["R6"],
                                  bound_sampled="/".join(sorted(bnd[cat, policy])) or "n/a"))
    for name, rows in (("rungs.csv", runs), ("kinds.csv", kinds), ("locations.csv", locs)):
        with (OUT / name).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(len(runs), len(kinds), len(locs))


if __name__ == "__main__":
    main()
