# DSA-only cost of one 8k prefill chunk over the 11 DSA layers, per scheme, from timing-predict trees.
#   out_dpcp (ladder top, DP-attention arch): case 0-2 DP single rank 8k @ prefix 0/38k/160k;
#     case 6+8*i+r: CP8 contiguous rank r alone (1024 tokens at prefix P_i + r*1024).
#   out_tp8 (glm53_flash_vllm_nvfp4_kda_dsa_moe tp8, SSEngine prefill backends): case 0-2.
# Communication not in the trees is byte-mapped onto measured profile.db rows (B200, 8 GPUs):
#   CP latent + indexer-k all-gather -> row_all_gather mnnvl_lamport, equal per-rank rows, by bytes;
#   prefix broadcast (owner -> 7 ranks)  -> row_all_gather mnnvl_lamport, one-source rows, by bytes.
# Run from wt-pd-cluster: python3 logs/20261126_30_dsa_schemes/extract.py
import json, re, sqlite3
D = "logs/20261126_30_dsa_schemes"
PREF = [0, 38000, 160000]
LAYERS = 11
MLA_B, IDX_B = 512, 1452 / 4 / LAYERS  # per token per layer: fp8 latent+rope 5632/11, indexer k 1452 B per 4 tokens over 11 layers

def cat(name):
    if name in ("prefill", "index_remap"): return "sparse MLA"
    if name in ("mqa_logits_prefill", "topk_prefill"): return "indexer 打分 + top-k"
    if name in ("fused_qkv_a", "q_b_proj", "wq_b", "wk_weights", "head_weights", "kpool_gate_score", "q_absorb",
                "q_absorb_fp8", "v_up", "o_proj", "hidden_gemm", "q_lora_gemm"): return "投影 GEMM"
    return "其他小 kernel"

def dsa(nodes):
    """Sum DSA leaves (× enclosing scale factors) and the DSA layer's attention all-reduce."""
    out, stack = {}, []  # stack of (depth, factor, in_dsa, in_dsa_block)
    for n in nodes:
        while stack and stack[-1][0] >= n["depth"]: stack.pop()
        f = stack[-1][1] if stack else 1.0
        in_dsa = stack[-1][2] if stack else False
        blk = stack[-1][3] if stack else False
        lab = n["label"]
        m = re.search(r"×(\d+)$", lab)
        if n["kind"] == "scale" and m: f *= int(m.group(1))
        if lab.startswith("dsa_moe"): blk = True
        if re.fullmatch(r"unified\.dsa_moe(_after_dense)?\.dsa", lab): in_dsa = True
        if n["kind"] == "leaf" and n["ms"] > 0:
            name = lab.split(" (")[0]
            if in_dsa: out[cat(name)] = out.get(cat(name), 0) + n["ms"] * f
            elif blk and name.startswith("attn_all_reduce"): out["通信"] = out.get("通信", 0) + n["ms"] * f
        stack.append((n["depth"], f, in_dsa, blk))
    return out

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

it_d = json.load(open(f"{D}/out_dpcp/payloads/iter_breakdown.json"))["iterations"]
it_t = json.load(open(f"{D}/out_tp8/payloads/iter_breakdown.json"))["iterations"]
res = {}
for i, P in enumerate(PREF):
    dp = dsa(it_d[i]["nodes"])
    tp = dsa(it_t[i]["nodes"])
    ranks = [dsa(it_d[6 + 8 * i + r]["nodes"]) for r in range(8)]
    keys = {k for r in ranks for k in r}
    cp_sum = {k: sum(r.get(k, 0) for r in ranks) for k in keys}
    busiest = max(ranks, key=lambda r: sum(r.values()))
    # CP all-gather of this chunk's new KV: latent and indexer k, two launches per layer (sglang order).
    ag = LAYERS * (ag_us(1024 * MLA_B, False) + ag_us(1024 * IDX_B, False)) / 1000
    bc = LAYERS * ag_us(P * (MLA_B + IDX_B), True) / 1000 if P else 0.0
    cp = {"wall": dict(busiest, **{"通信（估计）": ag}), "gpu": dict(cp_sum, **{"通信（估计）": ag * 8})}
    cpb = {"wall": dict(busiest, **{"通信（估计）": ag + bc}),
           "gpu": dict(cp_sum, **{"通信（估计）": (ag + bc) * 8})}
    dpw = sum(dp.values())
    res[str(P)] = {
        "dp": {"wall": dp, "gpu": dict(dp, **{"其他卡等待": 7 * dpw})},
        "tp8": {"wall": tp, "gpu": {k: v * 8 for k, v in tp.items()}},
        "cp": cp, "cpb": cpb,
        "notes": {"cp_ag_ms": ag, "bcast_ms": bc, "cp_rank_ms": [sum(r.values()) for r in ranks]},
    }
json.dump(res, open(f"{D}/dsa_schemes.json", "w"), ensure_ascii=False, indent=1)
for P, r in res.items():
    print(P, {s: (round(sum(v["wall"].values()), 2), round(sum(v["gpu"].values()), 2)) for s, v in r.items() if s != "notes"})
    for s in ("dp", "tp8", "cp", "cpb"): print("  ", s, {k: round(v, 2) for k, v in r[s]["wall"].items()})
    print("  notes", {k: (round(v, 3) if isinstance(v, float) else [round(x, 2) for x in v]) for k, v in r["notes"].items()})

# Inject into the artifact (chart data only; the notes stay in this JSON).
page = "artifacts/glm53_deploy_compare/index.html"
h = open(page).read()
chart = {P: {k: v for k, v in r.items() if k != "notes"} for P, r in res.items()}
h = re.sub(r"/\*DSA\*/.*?/\*END\*/", lambda _: "/*DSA*/" + json.dumps(chart, ensure_ascii=False) + "/*END*/", h, count=1, flags=re.S)
open(page, "w").write(h)
