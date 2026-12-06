"""Per-category necessary work (FLOPs, bytes) per 1M prefill tokens for every Analyzer point in data.json['eff'].

Source: Analyzer payload optimality_waterfall.json -> aggregate_kernel_ladders[level=cluster].kernels[].necessary_work
(model.work labeler: min_flops, min_bytes, compute_gpu_s, memory_gpu_s), scaled by 1e6 / summary.prefill_tokens
(same scale as reduce.py).  Category map = reduce.py category().  Mega MoE leaves report min_flops = 0 but a
compute_gpu_s; their FLOPs are compute_gpu_s x FP8 dense peak (Analyzer rule: MXFP8 act x MXFP4 weight runs at the
FP8 rate), cross-checked in AUDIT.md against the arch formula.
Output: data.json['flops'] = {run: {cat: {flops, bytes, nec_s}}}, data.json['peaks'].
"""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent
SNAPS = [Path("/scratch/kanzhu/m4_optprefill_20261205/db8_snap_sus"),
         Path("/scratch/kanzhu/20261205_m4_pphybrid/snap_v6"), Path("/scratch/kanzhu/20261205_m4_pphybrid/snap_w300"), Path("/scratch/kanzhu/20261205_m4_pphybrid/snap_r3")]
COMM = {"all_reduce", "all_reduce_fusion", "all_reduce_residual_rms_norm", "all_gather", "reduce_scatter",
        "all_to_all", "moe_alltoall", "moe_ep_all_gather", "moe_ep_quantized_all_gather", "row_all_gather",
        "fixed_collective", "moe_ep_reduce_scatter", "broadcast", "gather", "scatter", "send", "recv"}
def category(kind, name):
    if kind in COMM or kind.startswith(("p2p", "nccl", "comm")): return "comm"
    if kind in ("mega_moe", "mega_gate"): return "MegaMoE (+gate)"
    if kind == "sparse_shared_kv_mqa_attention": return "attention MSA2"
    if ".indexer." in name: return "indexer"
    if "gemm" in kind: return "GEMM"
    return "other (norm/rope/KV/act/embed)"
CAT = {"MegaMoE (+gate)": "moe", "GEMM": "gemm", "attention MSA2": "attn", "indexer": "idx", "comm": "comm", "other (norm/rope/KV/act/embed)": "other"}
FP8 = 4500e12; HBM = 8000e9   # B200-SXM-180GB in gpu/spec.json (the GPU the Analyzer matched: run_meta 'NVIDIA B200')
D = json.load(open(H / "data.json"))
out, miss = {}, []
for o in D["eff"]:
    if o.get("noan"): continue
    run = o["run"]; rid = run[4:] if run.startswith("hyb_") else run
    d = next((s / rid for s in SNAPS if (s / rid / "payloads/optimality_waterfall.json").exists()), None)
    if d is None: miss.append(run); continue
    tokens = json.load(open(d / "summary.json"))["prefill_tokens"]; scale = 1e6 / tokens
    pay = json.load(open(d / "payloads/optimality_waterfall.json"))
    cl = next(x for x in pay["aggregate_kernel_ladders"] if x["level"] == "cluster")
    agg = {}
    for k in cl["kernels"]:
        nw = k.get("necessary_work")
        c = CAT[category(k["kind"], k["name"])]
        a = agg.setdefault(c, dict(flops=0.0, bytes=0.0, nec_s=0.0, nw_missing=0))
        if not nw: a["nw_missing"] += 1; continue
        fl = nw["min_flops"]
        if k["kind"] == "mega_moe" and fl == 0:
            fl = nw["compute_gpu_s"] * FP8
            if fl == 0: a["nw_missing"] += 1   # memory-bound necessary work (compute_gpu_s = 0): no FLOPs for this leaf
        a["flops"] += fl * scale; a["bytes"] += nw["min_bytes"] * scale; a["nec_s"] += nw["necessary_gpu_s"] * scale
    for a in agg.values():   # a category with a leaf lacking FLOPs reports none (no partial sums)
        if a["nw_missing"]: a["flops"] = 0.0
    out[run] = agg
D["flops"] = out; D["peaks"] = dict(gpu="B200-SXM-180GB", fp8_tflops=4500, bf16_tflops=2250, fp4_tflops=9000, hbm_tbps=8.0)
json.dump(D, open(H / "data.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(len(out), "runs; missing snapshots:", miss)
for r, a in out.items():
    if any(v["nw_missing"] for v in a.values()): print("nw missing", r, {c: v["nw_missing"] for c, v in a.items() if v["nw_missing"]})
