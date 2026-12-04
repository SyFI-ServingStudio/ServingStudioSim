# Share of DSA time by chunk (append) size bucket, per scheme, for colo runs (window 1-3.5 h).
# Per-chunk cost = dsa_fine.json cell totals, bilinear (log chunk x linear prefix) as kernel_mix.py; CP excludes broadcast.
# Writes small_share.json and injects it into /*SMALL*/.../*END*/ of the artifact.
# Run from wt-pd-cluster: uv run --no-sync python logs/20261126_30_dsa_schemes/small_share.py <run_dir>...
import sys, json, math, glob, bisect, pyarrow.parquet as pq
G = json.load(open("logs/20261126_30_dsa_schemes/dsa_fine.json")); CH, PR = G["chunks"], G["prefixes"]
tot = {(c, p): {s: sum(G["cells"][f"{c}|{p}"][s]["wall"].values()) for s in ("dp", "tp8", "cp")} for c in CH for p in PR}
def seg(xs, x, f):
    if x <= xs[0]: return 0, 0.0
    if x >= xs[-1]: return len(xs) - 2, 1.0
    i = bisect.bisect_right(xs, x) - 1; return i, (f(x) - f(xs[i])) / (f(xs[i + 1]) - f(xs[i]))
E = [0, 64, 256, 1024, 2048, 4096, 8192]
OUT = []
for R in sys.argv[1:]:
    acc = {b: {"n": 0, "tok": 0, "dp": 0, "tp8": 0, "cp": 0} for b in E[1:]}
    for f in glob.glob(R + "/raw/cost_log/*.parquet"):
        t = pq.read_table(f, columns=["wall_start_ms", "groups"]); seen = set()
        for w, g in zip(t["wall_start_ms"].to_numpy(), t["groups"].to_pylist()):
            if not (3.6e6 <= w < 12.6e6) or w in seen: continue
            seen.add(w)
            for grp in g:
                for a, p in zip(grp["prefill_append_lens"], grp["prefill_prefix_lens"]):
                    if a <= 0: continue
                    b = next(x for x in E[1:] if a <= x) if a <= E[-1] else E[-1]
                    i, u = seg(CH, a, math.log); j, v = seg(PR, p, float); A = acc[b]; A["n"] += 1; A["tok"] += a
                    for ci, wc in ((i, 1 - u), (i + 1, u)):
                        for pj, wp in ((j, 1 - v), (j + 1, v)):
                            for s in ("dp", "tp8", "cp"): A[s] += a / CH[ci] * wc * wp * tot[(CH[ci], PR[pj])][s]
    T = {k: sum(A[k] for A in acc.values()) for k in ("n", "tok", "dp", "tp8", "cp")}
    OUT.append({"run": R.split("runs/")[1].split("/")[1], "rows": []})
    print("==", R.split("runs/")[1], "| bucket: %chunks %tokens | %DSA time DP / TP8 / CP8")
    for lo, b in zip(E, E[1:]):
        A = acc[b]; OUT[-1]["rows"].append([lo, b, A["n"] / T["n"], A["tok"] / T["tok"], A["dp"] / T["dp"], A["tp8"] / T["tp8"], A["cp"] / T["cp"]]); print(f"  ({lo:5d},{b:5d}]: {100*A['n']/T['n']:5.1f} {100*A['tok']/T['tok']:5.1f} | " + " / ".join(f"{100*A[s]/T[s]:5.1f}" for s in ("dp", "tp8", "cp")))
json.dump(OUT, open("logs/20261126_30_dsa_schemes/small_share.json", "w"))
page = "artifacts/glm53_deploy_compare/index.html"; import re
h = open(page).read()
if "/*SMALL*/" in h:
    h = re.sub(r"/\*SMALL\*/.*?/\*END\*/", lambda _: "/*SMALL*/" + json.dumps(OUT) + "/*END*/", h, count=1, flags=re.S); open(page, "w").write(h)
