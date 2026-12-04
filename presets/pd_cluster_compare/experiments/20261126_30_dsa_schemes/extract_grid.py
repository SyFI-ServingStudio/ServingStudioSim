# DSA-only cost of one prefill chunk (chunk 1k-32k) over the 11 DSA layers at prefix 0-640k, per scheme.
#   out_grid_dpcp (ladder top): DP case = one rank holds the whole chunk; CP case = rank r alone with chunk/8 tokens
#     at prefix P + r*chunk/8 (grid_meta.json maps (chunk, prefix) -> case indices).
#   out_grid_tp8 (TP prefill arch, SSEngine prefill backends): one case per (chunk, prefix).
# Communication not in the trees (ESTIMATES):
#   CP new-KV all-gather (latent, indexer key; one launch each per layer) -> profile.db row_all_gather
#     mnnvl_lamport 8 GPU, equal per-rank rows, mapped by bytes (extract.py ag_us).
#   CP prefix broadcast (owner -> 7 ranks, P x 545 B per layer) -> NCCL broadcast measured on 8 B200
#     (logs/20261126_31_nvls_probe/25698.out, NCCL 2.27.5, ALGO auto = Ring; NVLS has no broadcast:
#     1/8/64/256 MiB = 15.2/31.6/117.3/422.6 us), log-log interpolated, linear beyond 256 MiB.
# Grid = argv[1]: grid (chunk 1k-32k x 7 prefixes) or fine (gen_fine.py: chunk 64-32k x 15 prefixes; the page uses fine).
# Run from wt-pd-cluster: python3 logs/20261126_30_dsa_schemes/extract_grid.py fine
import json, math, re, sys
D = "logs/20261126_30_dsa_schemes"
LAYERS, MLA_B, IDX_B = 11, 512, 1452 / 4 / 11

def cat(name):
    if name in ("prefill", "index_remap"): return "sparse MLA"
    if name in ("mqa_logits_prefill", "topk_prefill"): return "indexer 打分 + top-k"
    if name in ("fused_qkv_a", "q_b_proj", "wq_b", "wk_weights", "head_weights", "kpool_gate_score", "q_absorb",
                "q_absorb_fp8", "v_up", "o_proj", "hidden_gemm", "q_lora_gemm"): return "投影 GEMM"
    return "其他小 kernel"

def dsa(nodes):
    out, stack = {}, []
    for n in nodes:
        while stack and stack[-1][0] >= n["depth"]: stack.pop()
        f, in_dsa, blk = stack[-1][1:] if stack else (1.0, False, False)
        lab = n["label"]; m = re.search(r"×(\d+)$", lab)
        if n["kind"] == "scale" and m: f *= int(m.group(1))
        if lab.startswith("dsa_moe"): blk = True
        if re.fullmatch(r"unified\.dsa_moe(_after_dense)?\.dsa", lab): in_dsa = True
        if n["kind"] == "leaf" and n["ms"] > 0:
            name = lab.split(" (")[0]
            if in_dsa: out[cat(name)] = out.get(cat(name), 0) + n["ms"] * f
            elif blk and name.startswith("attn_all_reduce"): out["通信"] = out.get("通信", 0) + n["ms"] * f
        stack.append((n["depth"], f, in_dsa, blk))
    return out

import sqlite3
db = sqlite3.connect("profiling/profile.db")
def ag_us(per_rank_bytes, one_source):
    rows = [(json.loads(p), t * 1000) for p, t in db.execute(
        "select per_rank_tokens,time_ms from row_all_gather where gpu_name='NVIDIA B200' and num_gpus=8 "
        "and backend='mnnvl_lamport' and hidden_size=4096 and is_outlier=0")]
    pts = sorted((p[0] * 8192, t) for p, t in rows if (all(x == 0 for x in p[1:]) if one_source else len(set(p)) == 1))
    for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
        if b0 <= per_rank_bytes <= b1: return t0 + (t1 - t0) * (per_rank_bytes - b0) / (b1 - b0)
    (b0, t0), (b1, t1) = pts[-2], pts[-1]
    return t1 + (t1 - t0) * (per_rank_bytes - b1) / (b1 - b0)  # linear beyond the largest row


MiB = 1 << 20
BC8 = [(1 * MiB, 15.2), (8 * MiB, 31.6), (64 * MiB, 117.3), (256 * MiB, 422.6)]  # 8-GPU NCCL broadcast, Slurm 25698
def bcast_us(b):
    if b <= 0: return 0.0
    if b <= BC8[0][0]: return BC8[0][1]  # at or below 1 MiB: the 1 MiB latency
    for (b0, t0), (b1, t1) in zip(BC8, BC8[1:]):
        if b <= b1: return math.exp(math.log(t0) + (math.log(t1) - math.log(t0)) * (math.log(b) - math.log(b0)) / (math.log(b1) - math.log(b0)))
    b0, t0 = BC8[-1]; return t0 * b / b0

if __name__ == "__main__":
    G = sys.argv[1] if len(sys.argv) > 1 else "grid"
    meta = json.load(open(f"{D}/{G}_meta.json"))
    it_d = json.load(open(f"{D}/out_{G}_dpcp/payloads/iter_breakdown.json"))["iterations"]
    it_t = json.load(open(f"{D}/out_{G}_tp8/payloads/iter_breakdown.json"))["iterations"]
    res = {}
    for m in meta:
        C, P = m["chunk"], m["prefix"]
        dp, tp = dsa(it_d[m["dp"]]["nodes"]), dsa(it_t[m["tp"]]["nodes"])
        ranks = [dsa(it_d[m["cp"] + r]["nodes"]) for r in range(8)]
        keys = {k for r in ranks for k in r}
        cp_sum = {k: sum(r.get(k, 0) for r in ranks) for k in keys}
        busiest = max(ranks, key=lambda r: sum(r.values()))
        s = C // 8
        ag = LAYERS * (ag_us(s * MLA_B, False) + ag_us(s * IDX_B, False)) / 1000
        bc = LAYERS * bcast_us(P * (MLA_B + IDX_B)) / 1000
        dpw = sum(dp.values())
        res[f"{C}|{P}"] = {
            "dp": {"wall": dp, "gpu": dict(dp, **{"其他卡等待": 7 * dpw})},
            "tp8": {"wall": tp, "gpu": {k: v * 8 for k, v in tp.items()}},
            "cp": {"wall": dict(busiest, **{"通信（估计）": ag}), "gpu": dict(cp_sum, **{"通信（估计）": 8 * ag})},
            "cpb": {"wall": dict(busiest, **{"通信（估计）": ag + bc}), "gpu": dict(cp_sum, **{"通信（估计）": 8 * (ag + bc)})},
        }
    grid = {"chunks": sorted({m["chunk"] for m in meta}), "prefixes": sorted({m["prefix"] for m in meta}), "cells": res}
    json.dump(grid, open(f"{D}/dsa_{G}.json" if G != "grid" else f"{D}/dsa_grid.json", "w"), ensure_ascii=False)
    for C in grid["chunks"]:
        print(C, " ".join(f"P{P//1000}k:" + "/".join(f"{sum(res[f'{C}|{P}'][s]['wall'].values()):.1f}" for s in ("dp", "tp8", "cp", "cpb")) for P in grid["prefixes"]))
    page = "artifacts/glm53_deploy_compare/index.html"
    h = open(page).read()
    if "/*DSAGRID*/" in h:
        h = re.sub(r"/\*DSAGRID\*/.*?/\*END\*/", lambda _: "/*DSAGRID*/" + json.dumps(grid, ensure_ascii=False) + "/*END*/", h, count=1, flags=re.S)
        open(page, "w").write(h)
