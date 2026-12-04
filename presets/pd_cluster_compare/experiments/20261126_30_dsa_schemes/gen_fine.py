# Fine DSA grid for mix weighting and the page: chunks 64-32k (sim colo runs never exceed 8k) x 15 prefixes 0-1M.
# Writes fine_{dpcp,tp8}.json (arch from grid_*.json), cases_fine_*.json and fine_meta.json (same layout as grid_meta).
import json
D = "logs/20261126_30_dsa_schemes"
CH = [64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768]
PR = [0, 4000, 8000, 16000, 24000, 38000, 56000, 80000, 112000, 160000, 224000, 320000, 448000, 640000, 1000000]
cell = [(c, p) for c in CH for p in PR]
dp = [{"groups": [{"prefill_chunk_pairs": [[p, c]]}] + [{}] * 7} for c, p in cell]
cp = [{"groups": [{"prefill_chunk_pairs": [[p + r * (c // 8), c // 8]]}] + [{}] * 7} for c, p in cell for r in range(8)]
tp = [{"groups": [{"prefill_chunk_pairs": [[p, c]]}]} for c, p in cell]
json.dump(dp + cp, open(f"{D}/cases_fine_dpcp.json", "w")); json.dump(tp, open(f"{D}/cases_fine_tp8.json", "w"))
json.dump([{"chunk": c, "prefix": p, "dp": i, "tp": i, "cp": len(cell) + 8 * i} for i, (c, p) in enumerate(cell)], open(f"{D}/fine_meta.json", "w"))
for s in ("dpcp", "tp8"):
    g = json.load(open(f"{D}/grid_{s}.json")); g["log_dir"] = f"{D}/out_fine_{s}"; g["cases_file"] = f"cases_fine_{s}.json"
    json.dump(g, open(f"{D}/fine_{s}.json", "w"), indent=1)
print(len(dp + cp), len(tp))
