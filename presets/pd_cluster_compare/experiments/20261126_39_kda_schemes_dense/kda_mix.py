# KDA-layer cost per 1M prefill tokens for each KDA scheme, weighted by the chunk mix the colo sims actually ran.
# Chunk mix = kernel_mix_fine.json (logs/20261126_30_dsa_schemes/kernel_mix.py fine): the same six colo_v31 runs and
# 1-3.5 h window as the DSA section, each prefill piece's tokens split onto the two surrounding chunk grid nodes
# linearly in log(chunk). KDA cost does not depend on the prefix (kda_schemes.json: 0 vs 160k identical), so only the
# chunk axis is weighted. Per node, per-token cost = kda_page.json[C][scheme][part] / C (ms over 34 KDA layers, busiest
# rank). Every scheme exists at every grid node (64-8192), no clamping.
# Output kda_mix.json: runs[].s[scheme][part] = wall seconds per 1M prefill tokens; ideal: KDA part = DP / 8,
# MoE part = the CP row's MoE (C/8 per rank under EP8), as on the page.
# Run from wt-pd-cluster: python3 logs/20261126_39_kda_schemes_dense/kda_mix.py
import json
D = "logs/20261126_39_kda_schemes_dense"
K = json.load(open(f"{D}/kda_page.json"))
R = json.load(open("logs/20261126_30_dsa_schemes/kernel_mix_fine.json"))
SCH = ("tp1", "tp2", "tp4", "tp8", "cp", "agin", "agout")
runs = []
for r in R:
    tot = 1.0  # chunk_mix is a token share
    s = {}
    for sch in SCH:
        acc = {}
        for c, w in r["chunk_mix"].items():
            if w <= 0: continue
            for part, ms in K[c][sch].items():
                acc[part] = acc.get(part, 0) + w * ms / int(c) * 1e3   # ms per token x 1e6 tokens / 1e3 = s per 1M
        s[sch] = {k: round(v, 4) for k, v in acc.items()}
    # best: per grid chunk the scheme with the smallest whole-layer wall (the A/B/CP switch by chunk size)
    acc, pick = {}, {}
    for c, w in r["chunk_mix"].items():
        if w <= 0: continue
        b = min(SCH, key=lambda x: sum(K[c][x].values())); pick[c] = b
        for part, ms in K[c][b].items(): acc[part] = acc.get(part, 0) + w * ms / int(c) * 1e3
    s["best"] = {k: round(v, 4) for k, v in acc.items()}
    acc = {}
    for c, w in r["chunk_mix"].items():
        if w <= 0: continue
        for part, ms in K[c]["tp1"].items():
            if not part.startswith("MoE"): acc[part] = acc.get(part, 0) + w * ms / 8 / int(c) * 1e3
        for part, ms in K[c]["cp"].items():
            if part.startswith("MoE"): acc[part] = acc.get(part, 0) + w * ms / int(c) * 1e3
    s["ideal"] = {k: round(v, 4) for k, v in acc.items()}
    runs.append({"run": r["run"].split("/")[1], "tok": round(r["prefill_tokens"] / 1e6),
                 "pick": pick, "cm": {c: round(w, 3) for c, w in r["chunk_mix"].items() if w > 0.001}, "s": s})
    kda = lambda d: sum(v for k, v in d.items() if k.startswith("KDA") or k.startswith("CP"))
    print(f"== {runs[-1]['run']}: " + " | ".join(f"{sch} KDA {kda(s[sch]):.2f} layer {sum(s[sch].values()):.2f}" for sch in SCH + ("best", "ideal",)) + f" | pick {pick}")
json.dump(runs, open(f"{D}/kda_mix.json", "w"), ensure_ascii=False, separators=(",", ":"))
