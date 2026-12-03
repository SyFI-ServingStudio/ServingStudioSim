# KDA deep dive: per backend x shape x heads -> total us and phase split, from bench_*.json (per-launch torch.profiler).
# Phases: 并行准备 (chunk-local work, parallel over chunks/heads), 链式递推 (state chain along the sequence),
# 输出 (parallel output after the chain), 单 kernel (prep + chain fused, not separable), affine 段内 3 遍 / 段间扫描,
# 其他 (fills, copies, host read-back).
import json, glob
def phase(be, name, role=None):
    n = name
    if "Memcpy DtoH" in n: return "其他：cu_seqlens 回读"
    if be == "vllm_triton":
        if "chunk_gated_delta_rule_fwd_kernel_h" in n: return "链式递推"
        if "chunk_gla_fwd_kernel_o" in n: return "输出（并行）"
        if any(k in n for k in ("l2norm", "cumsum", "kkt", "inverse", "recompute_w_u")): return "并行准备"
        return "其他"
    if be == "flashkda":
        if "fwd_prepare" in n: return "并行准备"
        if "fwd_recurrence" in n: return "链式递推（含输出）"
        return "其他"
    if be == "fi_cute_dsl":
        if "kernel_prep" in n: return "并行准备"
        if "kernel_chain" in n: return "链式递推（含输出）"
        return "其他"
    if "flashkda_bf16" in n and n.rstrip().split("_")[-2:-1] and "_prepare" in n: return "并行准备"
    if "flashkda_bf16" in n and "_chain" in n: return "链式递推（含输出）"
    if be == "fi_cake_affine" and "split_scan" in n: return "affine 段间扫描"
    if be == "fi_cake_affine" and role: return "affine 段内 3 遍"
    if "kernel" in n.lower() and ("fused" in n or "small_bh" in n or "kda_fwd" in n or "pkd" in n): return "单 kernel（融合）"
    return "其他"
rows = []
for f in sorted(glob.glob("bench_*_*.json")):
    for x in json.load(open(f)):
        if "launches" not in x: rows.append({k: x[k] for k in ("backend", "tokens", "seq_len", "heads")} | {"error": x["error"][:120]}); continue
        affine = bool(x.get("roles"))
        ph = {}
        for l in x["launches"]:
            p = phase(x["backend"], l["name"], affine and "flashkda_bf16" in l["name"])
            if affine and p == "其他": p = "affine 合并输出"
            ph[p] = round(ph.get(p, 0) + l["us"], 2)
        rows.append({"backend": x["backend"], "tokens": x["tokens"], "seq_len": x["seq_len"], "heads": x["heads"],
                     "total": round(x["total_us"], 2), "phases": ph, "affine": affine})
json.dump(rows, open("dd.json", "w"), ensure_ascii=False, separators=(",", ":"))
for r in rows:
    if r["seq_len"] == 16384 and "phases" in r: print(r["backend"], r["heads"], r["total"], r["phases"])
