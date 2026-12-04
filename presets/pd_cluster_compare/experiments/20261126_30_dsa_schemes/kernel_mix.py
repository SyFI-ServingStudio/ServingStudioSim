# Kernel-level DSA cost per 1M prefill tokens, weighted by the (append, prefix) chunk mix a colo sim actually ran.
# Per grid cell (dsa_grid cases) it sums every DSA leaf (x layer/scale factors) by kernel name, per scheme and view
# (wall = busiest rank, gpu = sum over 8 GPUs; DP 'gpu' = its one busy rank, the 7 waiting ranks reported apart),
# adds the CP communication estimates of extract_grid.py as two pseudo-kernels, then weights cells per token as
# a bilinear interpolation: per-token cost interpolated linearly in log(chunk) and linearly in prefix between grid
# nodes (each chunk's tokens are split onto the 4 surrounding nodes). Outside the grid it clamps to the edge
# (chunk < smallest: that chunk's per-token cost; prefix > largest: that prefix). Grid = argv[1] (grid | fine).
# hyb = hybrid: chunks <= HYB_T at DP price on the owner (no broadcast), larger ones CP8; broadcast once per request
# with more than HYB_T new tokens.
# cpbc = the upper bound: every chunk re-broadcasts its whole prefix (no copy kept between chunks).
# cpb (CP8+broadcast): the prefix broadcast is paid once per request, not per chunk. Later chunks of the same request find
# earlier chunks' KV already on every rank (the new-KV all-gather), so only the prefix-cache hit is broadcast, at the
# request's first chunk (again for a re-prefill after retraction). From request_slo: requests arriving in the window,
# sum 11 x bcast(hit x 545 B) over sum prefill_processed -> seconds per 1M prefill tokens (wall; GPU = 8x).
# Output kernel_mix_<grid>.json.
# Run from wt-pd-cluster: uv run --no-sync python logs/20261126_30_dsa_schemes/kernel_mix.py <grid|fine> <run_dir>...
import sys, json, math, re, glob, pyarrow.parquet as pq
sys.path.insert(0, "logs/20261126_30_dsa_schemes")
from extract_grid import cat, ag_us, bcast_us, LAYERS, MLA_B, IDX_B, D
import bisect
HYB_T = 512  # hybrid: chunks of at most this many new tokens priced at DP
G = sys.argv[1]

def leaves(nodes):
    out, stack = {}, []
    for n in nodes:
        while stack and stack[-1][0] >= n["depth"]: stack.pop()
        f, in_dsa, blk = stack[-1][1:] if stack else (1.0, False, False)
        lab = n["label"]; m = re.search(r"×(\d+)$", lab)
        if n["kind"] == "scale" and m: f *= int(m.group(1))
        if lab.startswith("dsa_moe"): blk = True
        if re.fullmatch(r"unified\.dsa_moe(_after_dense)?\.dsa", lab): in_dsa = True
        if n["kind"] == "leaf" and n["ms"] > 0:
            name = lab.split(" (")[0]
            if in_dsa or (blk and name.startswith("attn_all_reduce")):
                key = f"{lab}"
                out[key] = out.get(key, 0) + n["ms"] * f
        stack.append((n["depth"], f, in_dsa, blk))
    return out

def category(key):
    name = key.split(" (")[0]
    if name.startswith("attn_all_reduce") or "估计" in key: return "通信"
    return cat(name)

meta = json.load(open(f"{D}/{G}_meta.json"))
it_d = json.load(open(f"{D}/out_{G}_dpcp/payloads/iter_breakdown.json"))["iterations"]
it_t = json.load(open(f"{D}/out_{G}_tp8/payloads/iter_breakdown.json"))["iterations"]
cells = {}
for m in meta:
    C, P = m["chunk"], m["prefix"]
    dp, tp = leaves(it_d[m["dp"]]["nodes"]), leaves(it_t[m["tp"]]["nodes"])
    ranks = [leaves(it_d[m["cp"] + r]["nodes"]) for r in range(8)]
    keys = {k for r in ranks for k in r}
    cp_sum = {k: sum(r.get(k, 0) for r in ranks) for k in keys}
    busiest = max(ranks, key=lambda r: sum(r.values()))
    ag = LAYERS * (ag_us(C // 8 * MLA_B, False) + ag_us(C // 8 * IDX_B, False)) / 1000
    bc = LAYERS * bcast_us(P * (MLA_B + IDX_B)) / 1000
    AG, BC = "CP 新 KV all-gather（估计）", "CP 前缀广播（估计，每 chunk 一次）"
    cells[(C, P)] = {
        "dp": {"wall": dp, "gpu": dict(dp), "wait": 7 * sum(dp.values())},
        "tp8": {"wall": tp, "gpu": {k: 8 * v for k, v in tp.items()}},
        "cp": {"wall": dict(busiest, **{AG: ag}), "gpu": dict(cp_sum, **{AG: 8 * ag})},
        "cpb": {"wall": dict(busiest, **{AG: ag}), "gpu": dict(cp_sum, **{AG: 8 * ag})},  # + per-request broadcast below
        "cpbc": {"wall": dict(busiest, **{AG: ag, BC: bc}), "gpu": dict(cp_sum, **{AG: 8 * ag, BC: 8 * bc})},  # upper bound: no copy kept
    }
CH = sorted({m["chunk"] for m in meta}); PR = sorted({m["prefix"] for m in meta})
def seg(xs, x, f):
    # (lo index, weight of hi) on axis xs after transform f, clamped to the ends
    if x <= xs[0]: return 0, 0.0
    if x >= xs[-1]: return len(xs) - 2, 1.0
    i = bisect.bisect_right(xs, x) - 1
    return i, (f(x) - f(xs[i])) / (f(xs[i + 1]) - f(xs[i]))
LO, HI = 3.6e6, 12.6e6
runs = []
for R in sys.argv[2:]:
    bins = {}   # grid node -> tokens attributed to it
    bsm, bbg = {}, {}   # the same split by chunk size: <= HYB_T (hybrid prices these at DP), > HYB_T (CP8)
    for f in glob.glob(R + "/raw/cost_log/*.parquet"):
        t = pq.read_table(f, columns=["wall_start_ms", "groups"]); seen = set()
        for w, g in zip(t["wall_start_ms"].to_numpy(), t["groups"].to_pylist()):
            if not (LO <= w < HI) or w in seen: continue
            seen.add(w)
            for grp in g:
                for a, p in zip(grp["prefill_append_lens"], grp["prefill_prefix_lens"]):
                    if a <= 0: continue
                    i, u = seg(CH, a, math.log); j, v = seg(PR, p, float)
                    for ci, wc in ((i, 1 - u), (i + 1, u)):
                        for pj, wp in ((j, 1 - v), (j + 1, v)):
                            if wc * wp > 0:
                                k = (CH[ci], PR[pj]); bins[k] = bins.get(k, 0) + a * wc * wp
                                hb = bsm if a <= HYB_T else bbg; hb[k] = hb.get(k, 0) + a * wc * wp
    tot = sum(bins.values())
    run = {"run": R.split("runs/")[1], "prefill_tokens": tot,
           "chunk_mix": {str(c): sum(n for (cc, _), n in bins.items() if cc == c) / tot for c in CH},
           "prefix_mix": {str(p): sum(n for (_, pp), n in bins.items() if pp == p) / tot for p in PR}, "schemes": {}}
    for s in ("dp", "tp8", "cp", "cpb", "cpbc"):
        for v in ("wall", "gpu"):
            k2 = {}
            for (c, p), n in bins.items():
                for k, x in cells[(c, p)][s][v].items(): k2[k] = k2.get(k, 0) + n / c * x
            run["schemes"].setdefault(s, {})[v] = {k: {"s": x / tot * 1e3, "cat": category(k)} for k, x in k2.items()}  # s per 1M tokens
        if s == "cpb":
            q = pq.read_table(R + "/raw/request_slo.parquet", columns=["arrival_time_ms", "prefix_cache_hit_tokens",
                  "prefill_processed", "reprocessed_prefill_prefix_hit_tokens"]).to_pylist()
            q = [x for x in q if LO <= x["arrival_time_ms"] < HI]
            bms = sum(LAYERS * bcast_us(h * (MLA_B + IDX_B)) / 1000 for x in q
                      for h in [x["prefix_cache_hit_tokens"] or 0] + list(x["reprocessed_prefill_prefix_hit_tokens"]) if h > 0)
            ptok = sum(x["prefill_processed"] for x in q)
            BCK = "CP 前缀广播（估计，每请求一次）"
            run["schemes"]["cpb"]["wall"][BCK] = {"s": bms / ptok * 1e3, "cat": None}
            run["schemes"]["cpb"]["gpu"][BCK] = {"s": 8 * bms / ptok * 1e3, "cat": None}
            run["bcast"] = {"requests": len(q), "hit_tokens": sum(x["prefix_cache_hit_tokens"] or 0 for x in q), "prefill_tokens": ptok}
        if s == "dp":
            run["schemes"]["dp"]["wait"] = sum(n / c * cells[(c, p)]["dp"]["wait"] for (c, p), n in bins.items()) / tot * 1e3
    # hyb: chunk <= HYB_T on its owner rank at DP price (prefix local, no broadcast; DP 'gpu' = the busy rank only),
    # larger chunks CP8 (+ new-KV all-gather); prefix broadcast once per request with more than HYB_T new tokens.
    for v in ("wall", "gpu"):
        k2 = {}
        for b, sch in ((bsm, "dp"), (bbg, "cp")):
            for (c, p), n in b.items():
                for k, x in cells[(c, p)][sch]["wall" if sch == "dp" else v].items(): k2[k] = k2.get(k, 0) + n / c * x
        run["schemes"].setdefault("hyb", {})[v] = {k: {"s": x / tot * 1e3, "cat": category(k)} for k, x in k2.items()}
    hms = sum(LAYERS * bcast_us(h * (MLA_B + IDX_B)) / 1000 for x in q if x["prefill_processed"] > HYB_T
              for h in [x["prefix_cache_hit_tokens"] or 0] + list(x["reprocessed_prefill_prefix_hit_tokens"]) if h > 0)
    HBK = "CP 前缀广播（估计，每请求一次）"
    run["schemes"]["hyb"]["wall"][HBK] = {"s": hms / ptok * 1e3, "cat": None}
    run["schemes"]["hyb"]["gpu"][HBK] = {"s": 8 * hms / ptok * 1e3, "cat": None}
    run["hyb_small_token_share"] = sum(bsm.values()) / tot
    runs.append(run)
    S = run["schemes"]
    print(f"== {run['run']} ({tot/1e6:.0f}M tok) chunk mix " + " ".join(f"{int(c)//1024}k:{100*x:.0f}%" for c, x in run['chunk_mix'].items() if x > 0.005))
    for s in ("dp", "tp8", "cp", "cpb"):
        w = S[s]["wall"]; g = S[s]["gpu"]
        top = sorted(w.items(), key=lambda kv: -kv[1]["s"])[:5]
        print(f"  {s:4s} wall {sum(x['s'] for x in w.values()):5.2f} s  GPU {sum(x['s'] for x in g.values()):5.1f}" + (f" (+wait {S['dp']['wait']:.0f})" if s == "dp" else "") + " | " + "; ".join(f"{k.split(' (')[0]} {x['s']:.2f}" for k, x in top))
json.dump(runs, open(f"{D}/kernel_mix_{G}.json", "w"), ensure_ascii=False)
