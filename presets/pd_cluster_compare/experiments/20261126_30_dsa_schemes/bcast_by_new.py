# Per-request prefix broadcast (once per request, hit x 545 B x 11 layers, extract_grid.bcast_us) bucketed by the
# request's newly computed tokens (prefill_processed). Window: requests arriving 1-3.5 h.
# Writes bcast_by_new.json and injects it into /*BCN*/.../*END*/ of the artifact.
# Run from wt-pd-cluster: uv run --no-sync python logs/20261126_30_dsa_schemes/bcast_by_new.py <run_dir>...
import sys, numpy as np, pyarrow.parquet as pq
sys.path.insert(0, "logs/20261126_30_dsa_schemes")
from extract_grid import bcast_us, LAYERS, MLA_B, IDX_B
E = [0, 64, 256, 1024, 2048, 4096, 8192, 32768, 1 << 30]
OUT = []
for R in sys.argv[1:]:
    q = pq.read_table(R + "/raw/request_slo.parquet", columns=["arrival_time_ms", "prefix_cache_hit_tokens", "prefill_processed"]).to_pydict()
    rows = [(n, h or 0) for a, h, n in zip(q["arrival_time_ms"], q["prefix_cache_hit_tokens"], q["prefill_processed"]) if 3.6e6 <= a < 12.6e6]
    bc = np.array([LAYERS * bcast_us(h * (MLA_B + IDX_B)) / 1000 if h > 0 else 0 for n, h in rows]); n = np.array([r[0] for r in rows]); h = np.array([r[1] for r in rows])
    print("==", R.split("runs/")[1], f"requests {len(rows)}, broadcast total {bc.sum()/1e3:.0f} s, per 1M new tok {bc.sum()/n.sum()*1e3:.2f} s")
    OUT.append({"run": R.split("runs/")[1].split("/")[1], "rows": []})
    print("  new tokens/req   | %req  %new tok | %bcast | median hit | bcast ms/req | bcast s per 1M new tok")
    for lo, hi in zip(E, E[1:]):
        m = (n > lo) & (n <= hi)
        if m.sum() == 0: continue
        OUT[-1]["rows"].append([lo, hi if hi < 1 << 30 else None, float(m.mean()), float(n[m].sum() / n.sum()), float(bc[m].sum() / bc.sum()), float(np.median(h[m])), float(bc[m].sum() / max(n[m].sum(), 1) * 1e3)])
        print(f"  ({lo:6d},{hi if hi < 1<<30 else 'inf':>6}] | {100*m.mean():5.1f} {100*n[m].sum()/n.sum():6.1f} | {100*bc[m].sum()/bc.sum():5.1f} | {np.median(h[m])/1e3:7.0f}k | {bc[m].mean():6.2f} | {bc[m].sum()/max(n[m].sum(),1)*1e3:8.2f}")
import json, re
json.dump(OUT, open("logs/20261126_30_dsa_schemes/bcast_by_new.json", "w"))
page = "artifacts/glm53_deploy_compare/index.html"; h = open(page).read()
if "/*BCN*/" in h:
    h = re.sub(r"/\*BCN\*/.*?/\*END\*/", lambda _: "/*BCN*/" + json.dumps(OUT) + "/*END*/", h, count=1, flags=re.S); open(page, "w").write(h)
