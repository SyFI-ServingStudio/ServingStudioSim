# KDA-layer wall per 1M prefill tokens, per iteration of the colo sims (replaces the per-chunk serial weighting of
# kda_mix.py, which priced every chunk as if it owned a whole iteration and so ignored that under DP/TP the 8 ranks
# prefill their own chunks in the same lockstep iteration: ~6 ranks at once in mbt1024, ~2 in mbt8192).
# Per iteration of the 1-3.5 h window (cost_log groups = DP ranks, prefill_append_lens per rank):
#   DP / TP2 / TP4 / TP8: ranks run concurrently -> wall = the busiest rank (sum of its pieces' costs). Whole layer:
#     the rank-local cost incl. its MoE as priced in kda_page.json (DP pads every rank to the busiest one's graph size,
#     so MoE also follows the busiest rank).
#   CP8 / A / B / best: every chunk uses all 8 ranks -> wall = sum over the iteration's chunks (one after another;
#     batching several chunks into one CP call is not credited, so this is conservative for them).
# Per-chunk cost T_s(C): per-token cost log-interpolated between kda_page.json grid nodes (64..32k), times C.
# Decode rows in the same iteration are not counted (identical across schemes in the KDA part only to first order).
# Run from wt-pd-cluster: python3 logs/20261126_39_kda_schemes_dense/kda_mix_iter.py <run_dir>...
import json, math, sys, glob, bisect
import pyarrow.parquet as pq
D = "logs/20261126_39_kda_schemes_dense"
K = json.load(open(f"{D}/kda_page.json"))
CH = sorted(int(c) for c in K)
SCH = ("tp1", "tp2", "tp4", "tp8", "cp", "agin", "agout")
CONC = ("tp1", "tp2", "tp4", "tp8")
LO, HI = 3.6e6, 12.6e6
_cache = {}
def T(s, C):
    # dict part -> ms for one chunk of C tokens under scheme s
    key = (s, C)
    if key in _cache: return _cache[key]
    if C <= CH[0]: a = b = CH[0]; u = 0.0
    elif C >= CH[-1]: a = b = CH[-1]; u = 0.0
    else:
        i = bisect.bisect_right(CH, C) - 1; a, b = CH[i], CH[i + 1]; u = math.log(C / a) / math.log(b / a)
    ra, rb = K[str(a)][s], K[str(b)][s]
    out = {p: C * ((1 - u) * ra.get(p, 0) / a + u * rb.get(p, 0) / b) for p in set(ra) | set(rb)}
    _cache[key] = out
    return out
tot = lambda d: sum(d.values())
best_of = lambda C: min(("cp", "agin", "agout"), key=lambda s: tot(T(s, C)))
runs = []
for R in sys.argv[1:]:
    acc = {s: {} for s in SCH + ("best", "iter_best", "ideal")}
    niter_conc = []
    ntok, nit, nrank = 0, 0, []
    def add(s, d):
        for p, v in d.items(): acc[s][p] = acc[s].get(p, 0) + v
    for f in glob.glob(R + "/raw/cost_log/*.parquet"):
        t = pq.read_table(f, columns=["wall_start_ms", "groups"]); seen = set()
        for w, g in zip(t["wall_start_ms"].to_numpy(), t["groups"].to_pylist()):
            if not (LO <= w < HI) or w in seen: continue
            seen.add(w)
            ranks = [[a for a in grp["prefill_append_lens"] if a > 0] for grp in g]
            pieces = [a for r in ranks for a in r]
            if not pieces: continue
            nit += 1; ntok += sum(pieces); nrank.append(sum(1 for r in ranks if r))
            for s in CONC:
                per = [{} for _ in ranks]
                for i, r in enumerate(ranks):
                    for a in r:
                        for p, v in T(s, a).items(): per[i][p] = per[i].get(p, 0) + v
                add(s, max(per, key=tot))
            for s in ("cp", "agin", "agout"):
                for a in pieces: add(s, T(s, a))
            for a in pieces: add("best", T(best_of(a), a))
            # ideal (per iteration): every non-MoE kernel of all pieces spread evenly over 8 ranks, MoE once for the
            # iteration's tokens spread over 8 ranks (the CP-priced MoE of one chunk of sum(pieces) tokens)
            for a in pieces:
                add("ideal", {p: v / 8 for p, v in T("tp1", a).items() if not p.startswith("MoE")})
            add("ideal", {p: v for p, v in T("cp", sum(pieces)).items() if p.startswith("MoE")})
            # iter_best: per iteration the cheaper (whole layer) of the best concurrent scheme and the 8-GPU chunk path
            conc = {}
            for s_ in CONC:
                per = [{} for _ in ranks]
                for i, r in enumerate(ranks):
                    for a in r:
                        for p, v in T(s_, a).items(): per[i][p] = per[i].get(p, 0) + v
                conc[s_] = max(per, key=tot)
            cb = min(conc.values(), key=tot)
            ser = {}
            for a in pieces:
                for p, v in T(best_of(a), a).items(): ser[p] = ser.get(p, 0) + v
            pickc = tot(cb) <= tot(ser); niter_conc.append(pickc)
            add("iter_best", cb if pickc else ser)
    s = {k: {p: round(v / ntok * 1e3, 4) for p, v in d.items()} for k, d in acc.items()}  # ms/token*1e6/1e3 = s per 1M
    name = R.rstrip("/").split("/")[-1]
    runs.append({"run": name, "tok": round(ntok / 1e6), "iters": nit, "ranks_avg": round(sum(nrank) / len(nrank), 2), "iter_best_conc_share": round(sum(niter_conc) / len(niter_conc), 3),
                 "pick": {str(c): best_of(c) for c in CH if c <= 8192}, "cm": {}, "s": s})
    kda = lambda d: sum(v for k, v in d.items() if k.startswith(("KDA", "CP")))
    print(f"== {name} ({ntok/1e6:.0f}M tok, {nit} prefill iters, {runs[-1]['ranks_avg']} ranks/iter): " +
          " | ".join(f"{k} {kda(s[k]):.2f}/{tot(s[k]):.2f}" for k in SCH + ("best", "ideal")), flush=True)
json.dump(runs, open(f"{D}/kda_mix_iter2_" + "_".join(r["run"] for r in runs) + ".json", "w"), ensure_ascii=False, separators=(",", ":"))
