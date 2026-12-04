# KDA-layer cost of one prefill chunk per scheme, from the timing-predict iteration trees (critical path, ms).
# Scope: the 34 KDA layers (first_kda_dense x1, kda_dense x2, kda_moe x31). Per layer: attention boundary (mHC),
# KDA (by kernel group), KDA TP all-gather / reduce-scatter, FFN-local (mHC + dense FFN or shared expert) and the
# MoE expert section (Parallel node time; split over its leaves by leaf time).
# CP (page, kda_page.json post-pass per peer session split-profile-db-by-kind, logs/20261126_kda_cp_affine): affine split =
#   main + map + correction passes (map, correction ~= main per cake role timings) -> +2x the segment chunk_prefill;
#   scan comm 34 layers x 3 rounds x 8 MiB (A,B fp32) 8-GPU NCCL broadcast. Earlier ESTIMATE was 34 x 3 x one 4 MiB
# fp32 state transfer (64 heads x 128 x 128) priced as 8-GPU NCCL broadcast (Slurm 25698, 4 MiB interpolated);
# the intra-segment state correction pass is not modeled (CP = lower bound).
# Run from wt-pd-cluster: python3 logs/20261126_35_kda_schemes/extract.py
import json, math, re, sys
sys.path.insert(0, "logs/20261126_30_dsa_schemes")
from extract_grid import bcast_us
D = "logs/20261126_35_kda_schemes"
LAYER = re.compile(r"^(first_kda_dense|kda_dense|kda_moe) layers ×(\d+)$")
def kcat(name):
    if name in ("in_proj", "f_b_proj", "g_b_proj", "gate_b_proj", "o_proj"): return "KDA 投影 GEMM"
    if name == "chunk_prefill": return "KDA chunk_prefill"
    if name.startswith("attn_tp_"): return "KDA TP 通信"
    return "KDA 其他小 kernel"
def case(nodes):
    out = {}
    def add(k, v): out[k] = out.get(k, 0.0) + v
    i = 0
    while i < len(nodes):
        n = nodes[i]; m = LAYER.match(n["label"]) if n["depth"] == 2 else None
        if not m: i += 1; continue
        f = int(m.group(2)); j = i + 1; stack = []; moe = None
        def flush():
            if moe and moe[0] > 0:
                tot = sum(v for _, v in moe[1]) or 1
                for name, v in moe[1]:
                    add("MoE 通信" if "all_gather" in name or "reduce_scatter" in name else "MoE 计算", moe[0] * v / tot)
        while j < len(nodes) and nodes[j]["depth"] > 2:
            x = nodes[j]; lab = x["label"]; name = lab.split(" (")[0]
            while stack and stack[-1][0] >= x["depth"]: stack.pop()
            if x["depth"] == 4 and name.endswith(".moe") and x["kind"] != "leaf":
                flush(); moe = [x["ms"] * f, []]
            in_moe = moe is not None and any(d == 4 and l.endswith(".moe") for d, l in stack)
            if x["kind"] == "leaf" and x["ms"] > 0:
                if in_moe: moe[1].append((name, x["ms"]))
                elif "mhc" in name: add("mHC", x["ms"] * f)
                elif name.startswith("attn_tp_"): add("KDA TP 通信", x["ms"] * f)
                elif any(l.endswith(".kda") for _, l in stack): add(kcat(name), x["ms"] * f)
                else: add("FFN（dense / shared expert）", x["ms"] * f)
            stack.append((x["depth"], name))
            j += 1
        flush()
        i = j
    return out
meta = json.load(open(f"{D}/meta.json"))
res = {}
for s in ("tp1", "tp2", "tp4", "tp8", "cp"):
    its = json.load(open(f"{D}/out_{s}/payloads/iter_breakdown.json"))["iterations"]
    for m in meta:
        r = case(its[m["i"]]["nodes"])
        if s == "cp": r["CP 状态传递（估计）"] = 34 * 3 * bcast_us(4 << 20) / 1000
        res.setdefault(f'{m["chunk"]}|{m["prefix"]}', {})[s] = {k: round(v, 4) for k, v in r.items()}
json.dump(res, open(f"{D}/kda_schemes.json", "w"))
KDA = ("KDA 投影 GEMM", "KDA chunk_prefill", "KDA 其他小 kernel", "KDA TP 通信", "CP 状态传递（估计）")
for key in ("1024|0", "4096|0", "8192|0", "8192|160000", "32768|0"):
    print(key, " | ".join(f"{s}: KDA {sum(v for k, v in res[key][s].items() if k in KDA):.2f} layer {sum(res[key][s].values()):.2f}" for s in res[key]))
