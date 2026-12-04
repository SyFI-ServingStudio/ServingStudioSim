# Whole-layer cost of one prefill chunk over the 11 DSA layers (dsa_moe_after_dense x1 + dsa_moe x10), per scheme,
# from the same timing-predict trees as extract_grid.py (fine grid: chunk 64-32k x prefix 0-1M).
# Per layer: DSA attention (by kernel group, extract_grid.cat), mHC (attention and FFN boundaries), shared expert,
# MoE expert section (Parallel node time split over its leaves: all-gather / reduce-scatter -> MoE 通信), TP all-reduce.
# Schemes (wall = slowest rank):
#   dp      one rank holds the whole chunk (ladder top, DSA CP off).
#   tp8     TP prefill arch (phase-switched prefill), whole chunk on 8 ranks by head.
#   cp_dsa  the Sim's DSA CP: DSA attention per segment (slowest segment), everything else on the owner as in dp,
#           plus hidden scatter + output gather (profile.db row_scatter_gather, NCCL 8 GPU, equal peer rows, measured)
#           and the new-KV all-gathers (extract_grid.ag_us).
#   cp_full whole layer per segment, new-KV all-gathers, no scatter / gather. DSA attention: slowest segment from the
#           fine grid (one case per rank). mHC / shared expert / MoE: from the case where all 8 ranks hold their C/8
#           segment at once (logs/20261126_39_kda_schemes_dense out_cp, DSA CP off). Checked
#           (logs/20261127_01_moe_tokens_check): 8 ranks x C/8 prices exactly like one rank x C/8 with 7 idle,
#           because the arch mirrors vLLM DP padding (glm53_flash_vllm_fp8_dp_attn_ep_moe normalize_input): when the
#           busiest rank fits a CUDA-graph size (<= 2048 here) every rank is padded to it, so the idle ranks also
#           present C/8 rows. Conversely the dp/tp schemes (chunk on rank 0) pad all 8 ranks to C for C <= 2048, so
#           their MoE runs 8C rows (7/8 dummy). These parts do not depend on the prefix (8192|0 == 8192|160000).
#   *_b     with the prefix broadcast (per chunk, extract_grid.bcast_us).
# Run from wt-pd-cluster: python3 logs/20261126_30_dsa_schemes/extract_layer.py
import json, math, re, sqlite3, sys
sys.path.insert(0, "logs/20261126_30_dsa_schemes")
from extract_grid import LAYERS, MLA_B, IDX_B, ag_us, bcast_us, cat

D = "logs/20261126_30_dsa_schemes"
LAYER = re.compile(r"^(dsa_moe_after_dense|dsa_moe) layers ×(\d+)$")


def case(nodes):
    """Category -> ms over the 11 DSA layers. Leaves are scaled by every enclosing scale node (layer count and inner
    xN glue). Each MoE section (node named unified.<layer>.moe) is charged its own node time, split over its leaves
    by leaf time, because its children overlap (Parallel / max over EP ranks)."""
    out = {}
    def add(k, v): out[k] = out.get(k, 0.0) + v
    stack = []  # (depth, name, factor)
    moe = None  # [depth, ms, [(cat, ms)]]
    def flush():
        nonlocal moe
        if moe and moe[1] > 0:
            t = sum(v for _, v in moe[2]) or 1
            for k, v in moe[2]: add(k, moe[1] * v / t)
        moe = None
    for x in nodes:
        d = x["depth"]; name = x["label"].split(" (")[0]
        while stack and stack[-1][0] >= d: stack.pop()
        if moe and d <= moe[0]: flush()
        f = stack[-1][2] if stack else 1.0
        m = re.match(r"^(?:scale )?.*×(\d+)$", name) if x["kind"] == "scale" else None
        fac = f * int(m.group(1)) if m else f
        names = [n for _, n, _ in stack]
        in_layer = any(LAYER.match(n) for n in names) or LAYER.match(name)
        if in_layer and moe is None and re.fullmatch(r"unified\.dsa_moe(_after_dense)?\.moe", name):
            moe = [d, x["ms"] * f, []]
        if in_layer and x["kind"] == "leaf" and x["ms"] > 0:
            v = x["ms"] * f
            if moe:
                k = ("MoE 通信" if ("all_gather" in name or "reduce_scatter" in name) else
                     "shared expert" if any(n.endswith("shared_expert") for n in names) else "MoE 计算")
                moe[2].append((k, v))
            elif any(n.endswith(".dsa") for n in names): add("DSA " + cat(name), v)
            elif "mhc" in name: add("mHC", v)
            elif "all_reduce" in name: add("TP 通信", v)
            elif any(n.endswith("shared_expert") for n in names): add("shared expert", v)
            else: add("其它", v)
        stack.append((d, name, fac))
    flush()
    return out


db = sqlite3.connect("profiling/profile.db")
def sg_us(direction, peer_rows):
    pts = sorted((json.loads(p)[0], t * 1000) for p, t in db.execute(
        "select peer_tokens,time_ms from row_scatter_gather where gpu_name='NVIDIA B200' and num_gpus=8 "
        "and backend='nccl' and hidden_size=4096 and is_outlier=0 and direction=?", (direction,))
        if max(json.loads(p)) - min(json.loads(p)) <= 1)
    if peer_rows <= pts[0][0]: return pts[0][1]
    for (x0, t0), (x1, t1) in zip(pts, pts[1:]):
        if peer_rows <= x1:
            return math.exp(math.log(t0) + (math.log(t1) - math.log(t0)) * (math.log(peer_rows) - math.log(x0)) / (math.log(x1) - math.log(x0)))
    x0, t0 = pts[-1]; return t0 * peer_rows / x0


meta = json.load(open(f"{D}/fine_meta.json"))
it_d = json.load(open(f"{D}/out_fine_dpcp/payloads/iter_breakdown.json"))["iterations"]
it_t = json.load(open(f"{D}/out_fine_tp8/payloads/iter_breakdown.json"))["iterations"]
D39 = "logs/20261126_39_kda_schemes_dense"
it_c = json.load(open(f"{D39}/out_cp/payloads/iter_breakdown.json"))["iterations"]
busy = {}
for m in json.load(open(f"{D39}/meta.json")):
    if m["prefix"] == 0:
        busy[m["chunk"]] = {k: v for k, v in case(it_c[m["i"]]["nodes"]).items() if not k.startswith("DSA ")}
tot = lambda r: sum(r.values())
res = {}
for m in meta:
    C, P = m["chunk"], m["prefix"]
    dp, tp = case(it_d[m["dp"]]["nodes"]), case(it_t[m["tp"]]["nodes"])
    ranks = [case(it_d[m["cp"] + r]["nodes"]) for r in range(8)]
    s = C // 8
    ag = LAYERS * (ag_us(s * MLA_B, False) + ag_us(s * IDX_B, False)) / 1000
    sg = LAYERS * (sg_us("scatter", s) + sg_us("gather", s)) / 1000 if s else 0.0
    bc = LAYERS * bcast_us(P * (MLA_B + IDX_B)) / 1000
    dsa_of = lambda r: {k: v for k, v in r.items() if k.startswith("DSA ")}
    busiest_dsa = max((dsa_of(r) for r in ranks), key=tot)
    cp_dsa = dict({k: v for k, v in dp.items() if not k.startswith("DSA ")}, **busiest_dsa)
    cp_dsa["CP 通信：KV all-gather"] = ag; cp_dsa["CP 通信：scatter + gather"] = sg
    cp_full = dict(busy[C], **busiest_dsa); cp_full["CP 通信：KV all-gather"] = ag
    cell = {"dp": dp, "tp8": tp, "cp_dsa": cp_dsa, "cp_full": cp_full}
    cell["cp_dsa_b"] = dict(cp_dsa, **{"CP 通信：前缀广播": bc})
    cell["cp_full_b"] = dict(cp_full, **{"CP 通信：前缀广播": bc})
    res[f"{C}|{P}"] = {k: {a: round(b, 4) for a, b in v.items()} for k, v in cell.items()}
out = {"chunks": sorted({m["chunk"] for m in meta}), "prefixes": sorted({m["prefix"] for m in meta}), "cells": res}
json.dump(out, open(f"{D}/dsa_layer.json", "w"), ensure_ascii=False, separators=(",", ":"))
for C in (1024, 8192, 32768):
    for P in (0, 160000):
        c = res[f"{C}|{P}"]
        print(C, P, " ".join(f"{k}:{tot(v):.1f}" for k, v in c.items()))
for k,v in res['8192|160000'].items(): print(k, {a:round(b,2) for a,b in v.items()})
