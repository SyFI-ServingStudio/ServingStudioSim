# KDA scheme grid (timing-predict on the colo ladder-top arch, DSA CP off): one prefill chunk of C tokens at prefix P.
#   tp{1,2,4,8}: kda_tp_gpus = k, the chunk sits on rank 0 (its KDA group of k ranks splits heads; rows return to rank 0).
#   cp (kda_tp_gpus 1): rank r holds tokens [P + r*C/8, P + (r+1)*C/8) -> every rank runs its own segment (no state hand-off
#   in the tree; extract adds an estimate).
# Writes kda_{tp1,tp2,tp4,tp8,cp}.json, cases_*.json, meta.json. Run from wt-pd-cluster.
import json
D = "logs/20261126_35_kda_schemes"
CH = [64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768]
PR = [0, 160000]
cell = [(c, p) for c in CH for p in PR]
base = json.load(open("logs/20261126_30_dsa_schemes/fine_dpcp.json"))
def cfg(name, k, cases):
    g = json.loads(json.dumps(base)); g["arch"]["speculative_iter"]["kda_tp_gpus"] = k
    g["log_dir"] = f"{D}/out_{name}"; g["cases_file"] = f"cases_{name}.json"
    json.dump(g, open(f"{D}/kda_{name}.json", "w"), indent=1); json.dump(cases, open(f"{D}/cases_{name}.json", "w"))
one = [{"groups": [{"prefill_chunk_pairs": [[p, c]]}] + [{}] * 7} for c, p in cell]
for k in (1, 2, 4, 8): cfg(f"tp{k}", k, one)
cfg("cp", 1, [{"groups": [{"prefill_chunk_pairs": [[p + r * (c // 8), c // 8]]} for r in range(8)]} for c, p in cell])
json.dump([{"chunk": c, "prefix": p, "i": i} for i, (c, p) in enumerate(cell)], open(f"{D}/meta.json", "w"))
print(len(cell))
