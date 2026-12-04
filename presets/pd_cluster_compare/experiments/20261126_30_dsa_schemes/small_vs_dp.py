# Small chunks: DP (owner rank alone, prefix local, no broadcast) vs TP8 / CP8 each + broadcasting the whole prefix
# (TP8 also needs it: MLA latent and indexer keys are replicated per rank under TP; the prefix lives on the owner).
# dsa_fine.json walls (ms, 11 DSA layers). Broadcast as extract_grid.bcast_us (4->8 GPU estimate).
# Writes small_vs_dp.json and injects it into /*SVD*/.../*END*/ of the artifact.
# Run from wt-pd-cluster: python3 logs/20261126_30_dsa_schemes/small_vs_dp.py
import json, sys
sys.path.insert(0, "logs/20261126_30_dsa_schemes")
from extract_grid import bcast_us, LAYERS, MLA_B, IDX_B
G = json.load(open("logs/20261126_30_dsa_schemes/dsa_fine.json"))
w = lambda c, p, s: sum(G["cells"][f"{c}|{p}"][s]["wall"].values())
OUT = []
print("chunk  prefix |   DP  | TP8+bc | CP8+bc | bc   | best (DP / best)")
for c in [64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096]:
    for p in [0, 16000, 38000, 80000, 160000, 320000, 640000]:
        bc = LAYERS * bcast_us(p * (MLA_B + IDX_B)) / 1000
        dp, tp, cpw = w(c, p, "dp"), w(c, p, "tp8") + bc, w(c, p, "cp") + bc  # cp wall already has the new-KV all-gather
        best = min((dp, "DP"), (tp, "TP8"), (cpw, "CP8"))
        OUT.append([c, p, dp, tp, cpw, bc])
        print(f"{c:5d} {p//1000:5d}k | {dp:5.2f} | {tp:6.2f} | {cpw:6.2f} | {bc:4.2f} | {best[1]} {dp/best[0]:.2f}x")
json.dump(OUT, open("logs/20261126_30_dsa_schemes/small_vs_dp.json", "w"))
import re
page = "artifacts/glm53_deploy_compare/index.html"; h = open(page).read()
if "/*SVD*/" in h:
    h = re.sub(r"/\*SVD\*/.*?/\*END\*/", lambda _: "/*SVD*/" + json.dumps(OUT) + "/*END*/", h, count=1, flags=re.S); open(page, "w").write(h)
