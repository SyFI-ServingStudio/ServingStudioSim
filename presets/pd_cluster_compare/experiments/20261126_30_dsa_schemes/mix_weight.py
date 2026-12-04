# Token-weighted DSA cost per 1M prefill tokens, using the (append, prefix) chunk pairs a colo sim actually ran
# (cost_log, window 1-3.5 h) and the dsa_grid.json cells. Each pair maps to the nearest grid chunk (>= its size,
# min 1k) and nearest grid prefix (log-nearest; 0 kept separate); cost per token = cell cost / grid chunk.
# Approximation: packing several pairs into one iteration and chunks < 1k are priced at the 1k cell per token.
import sys, glob, json, math, numpy as np, pyarrow.parquet as pq
G = json.load(open("logs/20261126_30_dsa_schemes/dsa_grid.json"))
CH, PR = G["chunks"], G["prefixes"]
def near_p(p):
    if p == 0: return 0
    return min(PR[1:], key=lambda x: abs(math.log(x) - math.log(p)))
LO, HI = 3.6e6, 12.6e6
for R in sys.argv[1:]:
    bins = {}
    for f in glob.glob(R + "/raw/cost_log/*.parquet"):
        t = pq.read_table(f, columns=["wall_start_ms", "groups"])
        seen = set()
        for w, g in zip(t["wall_start_ms"].to_numpy(), t["groups"].to_pylist()):
            if not (LO <= w < HI) or w in seen: continue
            seen.add(w)
            for grp in g:
                for a, p in zip(grp["prefill_append_lens"], grp["prefill_prefix_lens"]):
                    c = next(x for x in CH if x >= a) if a <= CH[-1] else CH[-1]
                    k = (c, near_p(p)); bins[k] = bins.get(k, 0) + a
    tot = sum(bins.values())
    res = {"run": R.split("runs/")[1], "prefill_tokens": tot, "schemes": {}}
    for sch in ("dp", "tp8", "cp", "cpb"):
        for v in ("wall", "gpu"):
            comp = {}
            for (c, p), n in bins.items():
                for k, x in G["cells"][f"{c}|{p}"][sch][v].items():
                    comp[k] = comp.get(k, 0) + n / c * x
            res["schemes"].setdefault(sch, {})[v] = {k: x / tot * 1e6 / 1e3 for k, x in comp.items()}  # s per 1M prefill tokens
    print(json.dumps(res, ensure_ascii=False))
