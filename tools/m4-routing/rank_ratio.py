"""Busiest-rank / mean-rank routed rows of the MegaMoE histograms (EP8), and hottest/mean expert (EP1),
uniform (existing DB rows) vs borrowed (work lists), at every grid token count."""
import json, sqlite3, sys
import numpy as np
W = "/raid/kanzhu/ServingStudio/wt-m4-routing"
E = W + "/logs/20261205_0_m4_borrowed_routing"
def stat(rows, ep):
    h = np.asarray(rows).reshape(ep, -1)
    return (h.sum(1).max() / h.sum(1).mean()) if ep > 1 else (h.max() / h.mean())
uni = {}
for db in [W + "/profiling/profile_db/mega_moe.db", "/raid/kanzhu/ServingStudio/wt-m4-pp/profiling/profile_db/mega_moe.db"]:
    for ep, t, rows in sqlite3.connect(db).execute(
            "select ep_size,num_tokens,per_slot_rows from mega_moe where hidden_size=7168 and num_experts=384 and gpu_name='NVIDIA B200'"):
        uni.setdefault((ep, t), stat(json.loads(rows), ep))
bor = {}
for f in ("ep8_core", "ep8_wide", "ep1_core"):
    for s in json.load(open(f"{E}/work/{f}.json"))["units"][0]["specs"]:
        bor[(s["ep_size"], s["num_tokens"])] = stat(s["per_slot_rows"], s["ep_size"])
print("ep,tokens,uniform,borrowed")
for k in sorted(bor):
    print(f"{k[0]},{k[1]},{uni.get(k, float('nan')):.3f},{bor[k]:.3f}")
