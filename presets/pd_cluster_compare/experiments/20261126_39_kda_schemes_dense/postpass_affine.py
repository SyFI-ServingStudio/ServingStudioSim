# Page data for the KDA scheme section: kda_schemes.json (prefix 0) + the CP8 affine split.
#   map + correction: 2 more passes of the segment KDA kernel (CP2 probe 25790: map 0.87x, correction 0.86x of main;
#     DB rows are dense q/k/v since 9c477ca8, so the whole row is kernel).
#   state exchange + scan: per layer, measured on 8 B200 (alloc 25812, CUDA graph, 20 iterations back to back):
#     tree (Kogge-Stone) prefix over ranks of the affine maps (Q, B) fp32, rounds d = 1, 2, 4 (8 MiB push to one peer
#     + 2 TF32 GEMMs per round) then 4 MiB B to the next rank: 160.7 us, rel err 4.3e-4
#     (logs/20261126_41_kda_state_scan/scan_push.py, kda-scan-tree.25812.out). For reference NCCL all-gather +
#     baddbmm fp32 was 276 us in the same harness.
import json, sys
# A / B (CP into the layer, no state passing; logs/20261127_02_kda_ag_schemes/schemes.py): every rank runs the full-C
#   chunk_prefill and short conv; A all-gathers the in_proj input (hidden 4096) and runs the full in_proj, B runs in_proj on
#   its own C/8 and all-gathers the in_proj output (~24832 cols). Output gate, gated_norm and o_proj on the own C/8 slice.
#   Per category from the page's tp1 (full C) and cp (own C/8) rows, swapping the own-slice kernels by per-layer leaf
#   times (kda_moe layer, x34). All-gather: 8-GPU NCCL measured (logs/20261126_41_kda_state_scan/ag_widths_25812.json).
sys.path.insert(0, "logs/20261126_30_dsa_schemes")
D = "logs/20261126_39_kda_schemes_dense"
r = json.load(open(f"{D}/kda_schemes.json"))
xs = 34 * 160.7 / 1000
meta = json.load(open(f"{D}/meta.json")); idx = {(m["chunk"], m["prefix"]): m["i"] for m in meta}
its = json.load(open(f"{D}/out_tp1/payloads/iter_breakdown.json"))["iterations"]
its_cp = json.load(open(f"{D}/out_cp/payloads/iter_breakdown.json"))["iterations"]
# all-gather: 512-32k from alloc 25812, the other grid chunks (64-256, 1536, 3072, 6144, 12288, 24576) from job 25817
agm = {}
import math, os
for f in ("ag_widths_25812.json", "ag_widths_25817.json", "ag_widths_25821_small.json"):
    if os.path.exists(f"logs/20261126_41_kda_state_scan/{f}"): agm.update(json.load(open(f"logs/20261126_41_kda_state_scan/{f}")))
# Best measured backend per point: NCCL (alloc 25812 / job 25817) vs profile.db row_all_gather mnnvl_lamport and
# mnnvl_pull (8 B200, equal split, hidden 4096 bf16, per-rank rows 2..8192), log-log interpolated in per-rank rows.
# Width 4096 (A): DB rows directly. Width 24832 (B): no DB rows at that width -> ESTIMATE by equal bytes, i.e. the
# 4096-wide row_all_gather at per_rank = C/8 x 24832/4096. NCCL points missing until 25817 lands are left out
# (the DB curve covers every grid chunk).
import sqlite3
db = sqlite3.connect("file:profiling/profile.db?mode=ro", uri=True)
LAMP = {}
for be, pr, t in db.execute("select backend, per_rank_tokens, time_ms from row_all_gather where num_gpus=8 and "
                            "gpu_name like '%B200%' and hidden_size=4096 and dtype='bf16'"):
    v = json.loads(pr)
    if len(set(v)) == 1: LAMP.setdefault(be, {})[v[0]] = t * 1000
def db_us(rows):
    best = None
    for be, cur in LAMP.items():
        xs = sorted(cur)
        if rows <= xs[0]: v = cur[xs[0]]
        elif rows >= xs[-1]: v = cur[xs[-1]] * rows / xs[-1]
        else:
            i = max(j for j, x in enumerate(xs) if x <= rows); a, b = xs[i], xs[i + 1]; u = math.log(rows / a) / math.log(b / a)
            v = math.exp((1 - u) * math.log(cur[a]) + u * math.log(cur[b]))
        best = v if best is None else min(best, v)
    return best
AG_EST, AG_SRC = [], {}
for w in (4096, 24832):
    for C in sorted({m["chunk"] for m in meta}):
        d = db_us(C / 8 * w / 4096); n = agm.get(f"{w}|{C}")
        agm[f"{w}|{C}"] = round(min(d, n) if n else d, 1)
        AG_SRC[f"{w}|{C}"] = ("nccl" if n and n <= d else "db") + ("" if w == 4096 or (n and n <= d) else " est")
        if AG_SRC[f"{w}|{C}"].endswith("est"): AG_EST.append(C)
def leaf(C, trees=None):
    on, d = 0, {}
    for x in (trees or its)[idx[(C, 0)]]["nodes"]:
        nm = x["label"].split(" (")[0]
        if x["label"].startswith("kda_moe layers"): on = 1; continue
        if on and x["depth"] <= 2: break
        if on and x["kind"] == "leaf": d[nm] = d.get(nm, 0) + x["ms"]
    return d
out = {}
for key, row in r.items():
    c, p = key.split("|")
    if p != "0": continue
    cp = {k: v for k, v in row["cp"].items() if not k.startswith("CP 状态")}
    cp["CP map + 修正（2 遍 KDA kernel）"] = round(2 * cp["KDA chunk_prefill"], 4)
    cp["CP 状态交换 + 扫描"] = round(xs, 4)
    out[c] = dict(row, cp=cp)
    C = int(c)
    if f"4096|{C}" in agm:
        f, o = leaf(C), leaf(C, its_cp)   # own C/8 slice = the CP case's busiest-rank tree (8 groups of C/8)
        sw = lambda names: 34 * sum(o.get(n, 0) - f.get(n, 0) for n in names)
        rest = {k: v for k, v in cp.items() if not (k.startswith("KDA") or k.startswith("CP"))}
        other = row["tp1"]["KDA 其他小 kernel"] + sw(["gated_norm"])
        out[c]["agin"] = dict(rest, **{"KDA 投影 GEMM": round(row["tp1"]["KDA 投影 GEMM"] + sw(["gate_b_proj", "o_proj"]), 4),
            "KDA chunk_prefill": row["tp1"]["KDA chunk_prefill"], "KDA 其他小 kernel": round(other, 4),
            "CP all-gather（in_proj 输入 / 输出）": round(34 * agm[f"4096|{C}"] / 1000, 4)})
        out[c]["agout"] = dict(rest, **{"KDA 投影 GEMM": cp["KDA 投影 GEMM"],
            "KDA chunk_prefill": row["tp1"]["KDA chunk_prefill"], "KDA 其他小 kernel": round(other, 4),
            "CP all-gather（in_proj 输入 / 输出）": round(34 * agm[f"24832|{C}"] / 1000, 4)})
json.dump(out, open(f"{D}/kda_page.json", "w"), ensure_ascii=False, separators=(",", ":"))
print("AG", {k: (agm[k], AG_SRC[k]) for k in sorted(AG_SRC, key=lambda k: (int(k.split("|")[0]), int(k.split("|")[1])))})
print(f"state exchange + scan {xs:.2f} ms over 34 layers")
