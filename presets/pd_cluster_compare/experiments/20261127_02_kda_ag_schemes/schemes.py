# Per-layer KDA cost on the busiest rank when the layer enters sequence-split (CP, C/8 tokens per rank), three ways:
#   A  all-gather the in_proj INPUT (hidden 4096 bf16), every rank runs the full-C KDA (in_proj, conv, chunk_prefill),
#      keeps its own C/8 slice for output gate / gated_norm / o_proj.
#   B  every rank runs in_proj on its own C/8, all-gathers the in_proj OUTPUT (3*8192 + 64 + 2*gate_rank ~ 24832 bf16),
#      then full-C conv + chunk_prefill, own slice afterwards.
#   CP affine split: own C/8 for everything, chunk_prefill x3 (main, map, correction) + state exchange/scan.
# Kernel times: timing-predict tp1 trees (logs/20261126_39_kda_schemes_dense out_tp1, per kda_moe layer leaf).
# AG: NCCL all_gather_into_tensor, 8 B200, equal split, measured (logs/20261126_41_kda_state_scan/ag_widths_25812.json).
# State exchange: tree (Kogge-Stone) prefix scan, TF32, 8 GPUs, CUDA graph (kda-scan-tree.25812.out) = 160.7 us.
# Run from wt-pd-cluster: python3 logs/20261127_02_kda_ag_schemes/schemes.py
import json
D = "logs/20261126_39_kda_schemes_dense"
meta = json.load(open(f"{D}/meta.json")); idx = {(m["chunk"], m["prefix"]): m["i"] for m in meta}
its = json.load(open(f"{D}/out_tp1/payloads/iter_breakdown.json"))["iterations"]
ag = json.load(open("logs/20261126_41_kda_state_scan/ag_widths_25812.json"))
SCAN = 160.7
KEEP = ("in_proj", "gate_b_proj", "f_b_proj", "g_b_proj", "short_conv_prefill", "chunk_prefill", "gated_norm", "o_proj",
        "prefill_glue", "state_gather", "state_scatter")
def leaves(C):
    on, d = 0, {}
    for x in its[idx[(C, 0)]]["nodes"]:
        nm = x["label"].split(" (")[0]
        if x["label"].startswith("kda_moe layers"): on = 1; continue
        if on and x["depth"] <= 2: break
        if on and x["kind"] == "leaf" and nm in KEEP: d[nm] = d.get(nm, 0) + x["ms"] * 1000
    return d
out = {}
for C in (512, 1024, 2048, 4096, 8192, 16384, 32768):
    f, s = leaves(C), leaves(C // 8)
    own_tail = sum(s.get(k, 0) for k in ("gate_b_proj", "g_b_proj", "gated_norm", "o_proj"))
    full_mid = sum(f.get(k, 0) for k in ("f_b_proj", "short_conv_prefill", "chunk_prefill"))
    out[C] = {
        "dp": sum(f.values()),
        "A_ag_input": ag[f"4096|{C}"] + f.get("in_proj", 0) + full_mid + own_tail,
        "B_ag_inproj_out": s.get("in_proj", 0) + ag[f"24832|{C}"] + full_mid + own_tail,
        "cp_affine": sum(s.get(k, 0) for k in ("in_proj", "f_b_proj", "short_conv_prefill")) + 3 * s.get("chunk_prefill", 0)
                     + own_tail + SCAN,
    }
    print(C, {k: round(v) for k, v in out[C].items()})
json.dump(out, open("logs/20261127_02_kda_ag_schemes/schemes.json", "w"), indent=1)
