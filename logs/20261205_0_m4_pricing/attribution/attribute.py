"""Per-location GPU-time attribution of one matched old/db5 point, plus a price/shape/routing split.

Reads each run's raw cost_log + cost_manifest (iter section), folds every logged
iteration's slot times onto the critical path (Sum/Scale collapsed, Max -> the
slowest branch, ties split evenly; identical to 20261204_full_trace/metrics.py)
per slot *name* (= location, ranks merged), and reconciles each row with
total_time_ms.

Counterfactuals re-price the db5 rows slot-by-slot with the OLD run's price at the
identical (slot name, slot_input) key, then re-fold:
  cf_old_prices      : every slot at old price  -> pure shape/batch effect vs old
  cf_moe_balanced    : old prices, mega_moe at db5 balanced price (time - routing_imbalance)
  cf_moe_routed      : old prices, mega_moe at db5 routed price
  db5 actual         : all db5 prices
A key absent from the old run falls back to that location's median db5/old ratio over
matched keys (coverage is reported); a location with no matched key keeps its db5 price.

usage: attribute.py decode|prefill|all OLD_RAW NEW_RAW OUT_PREFIX [--lo ms] [--hi ms]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

MOE = "unified.moe_layers.moe.mega_moe"


def load(raw, lo, hi, mode):
    sec, = [s for s in json.loads(next((raw / "cost_manifest").glob("*.json")).read_text())["sections"]
            if s["section"] == "iter"]
    names = [s["name"] for s in sec["slots"]]
    pf = pq.ParquetFile(next((raw / "cost_log").glob("*.parquet")))
    has_imb = "slot_routing_imbalance_ms" in pf.schema_arrow.names
    cols = ["iter_id", "wall_start_ms", "total_time_ms", "groups", "slot_time_ms", "slot_input"]
    if has_imb:
        cols.append("slot_routing_imbalance_ms")
    moe_i = names.index(MOE)
    gdict, feats, T, K, IMB = {}, [], [], [], []
    S = len(names)
    for b in pf.iter_batches(columns=cols, batch_size=256):
        n = b.num_rows
        ts = b.column("wall_start_ms").to_numpy()
        g = b.column("groups")
        off = g.offsets.to_numpy() - g.offsets[0].as_py()
        flat = g.flatten()
        def per_row(field, red):
            v = flat.field(field).to_numpy().astype(np.int64)
            return np.array([red(v[off[i]:off[i + 1]]) if off[i + 1] > off[i] else 0 for i in range(n)])
        pre = per_row("prefill_tokens", np.sum)
        dec = per_row("decode_request_count", np.sum)
        sel = (ts >= lo) & (ts < hi)
        if mode == "decode":
            sel &= (pre == 0) & (dec > 0)
        elif mode == "prefill":
            sel &= pre > 0
        # mode "all": every logged iteration in the window
        if not sel.any():
            continue
        idx = np.flatnonzero(sel)
        t = b.column("slot_time_ms").flatten().to_numpy().reshape(n, S)[idx]
        si = b.column("slot_input").flatten()
        enc = pc.dictionary_encode(si).combine_chunks() if isinstance(si, pa.ChunkedArray) else pc.dictionary_encode(si)
        local = np.array([gdict.setdefault(v, len(gdict)) for v in enc.dictionary.to_pylist()], dtype=np.int32)
        k = local[enc.indices.to_numpy()].reshape(n, S)[idx]
        if has_imb:
            im = b.column("slot_routing_imbalance_ms")
            arr = np.zeros(n)
            vals = im.to_pylist()
            for j in idx:
                if vals[j] is not None:
                    arr[j] = vals[j][moe_i]
            IMB.append(arr[idx])
        else:
            IMB.append(np.zeros(len(idx)))
        moe_tok = np.array([json.loads(x)["num_tokens"] for x in np.array(enc.dictionary.to_pylist(), dtype=object)[enc.indices.to_numpy().reshape(n, S)[idx, moe_i]]])
        feats.append(pd.DataFrame(dict(
            iter_id=b.column("iter_id").to_numpy()[idx], wall_start_ms=ts[idx],
            total_time_ms=b.column("total_time_ms").to_numpy()[idx],
            prefill_tokens=pre[idx], decode_reqs=dec[idx],
            decode_rows=per_row("decode_query_rows", np.sum)[idx],
            batch_tokens=per_row("batch_tokens", np.sum)[idx],
            max_rank_tokens=per_row("batch_tokens", np.max)[idx],
            max_rank_prefill=per_row("prefill_tokens", np.max)[idx],
            moe_tokens=moe_tok,
        )))
        T.append(t); K.append(k)
    inv = np.empty(len(gdict), dtype=object)
    for v, i in gdict.items():
        inv[i] = v
    return dict(sec=sec, names=names, feats=pd.concat(feats, ignore_index=True), T=np.vstack(T),
                K=np.vstack(K), keys=inv, imb=np.concatenate(IMB), moe_i=moe_i)


def cost_plan(sec, locs):
    nodes = sec["nodes"]
    cats = [locs.index(s["name"]) for s in sec["slots"]]
    def region(root):
        leaves = [[] for _ in locs]
        maxima = []
        def collect(pos, w):
            (kind, body), = nodes[pos].items()
            if kind == "Leaf":
                leaves[cats[body]].append((body, w)); return
            ch = range(body["children"]["start"], body["children"]["end"])
            if kind in ("Max", "Parallel"):
                maxima.append((w / body["overlap"], [region(c) for c in ch]))
            elif kind == "Sum":
                for c in ch: collect(c, w)
            else:
                assert kind == "Scale" and len(ch) == 1
                collect(ch[0], w * body["n"])
        collect(root, 1.)
        return [(np.array([x[0] for x in grp], dtype=int), np.array([x[1] for x in grp])) for grp in leaves], maxima
    return region(0)


def fold(plan, slots, L):
    leaves, maxima = plan
    out = np.zeros((len(slots), L))
    for i, (idx, w) in enumerate(leaves):
        if idx.size:
            out[:, i] = slots[:, idx] @ w
    for w, children in maxima:
        br = np.stack([fold(c, slots, L) for c in children])
        cost = br.sum(axis=2)
        top = cost.max(axis=0)
        ties = np.abs(cost - top) <= 1e-9 * np.maximum(1., top)
        out += w * np.einsum("brc,br->rc", br, ties) / ties.sum(axis=0)[:, None]
    return out


def folded(run, locs, T=None):
    plan = cost_plan(run["sec"], locs)
    T = run["T"] if T is None else T
    parts = np.vstack([fold(plan, T[i:i + 256], len(locs)) for i in range(0, len(T), 256)])
    return parts


def price_table(run):
    """(slot name, slot_input string) -> mean price over every occurrence in the window."""
    names = np.array(run["names"], dtype=object)
    S = len(names)
    df = pd.DataFrame(dict(loc=np.tile(np.arange(S), len(run["T"])), key=run["K"].ravel(),
                           t=run["T"].ravel()))
    df = df.groupby(["loc", "key"], sort=False)["t"].mean().reset_index()
    df["name"] = names[df["loc"].to_numpy()]
    df["input"] = run["keys"][df["key"].to_numpy()]
    return df.groupby(["name", "input"])["t"].mean()


def reprice(new, old_price, moe_mode, old_moe_curve):
    """db5 slot matrix with old prices at identical keys (see module doc)."""
    names = np.array(new["names"], dtype=object)
    S = len(names)
    # unique (slot, key) pairs present in db5
    pairs = pd.DataFrame(dict(loc=np.tile(np.arange(S), len(new["T"])), key=new["K"].ravel()))
    pairs = pairs.drop_duplicates().reset_index(drop=True)
    pairs["name"] = names[pairs["loc"].to_numpy()]
    pairs["input"] = new["keys"][pairs["key"].to_numpy()]
    newp = price_table(new).rename("t_new")
    pairs = pairs.join(newp, on=["name", "input"]).join(old_price.rename("t_old"), on=["name", "input"])
    m = pairs.dropna(subset=["t_old"])
    ratio = (m[m.t_old > 0].assign(r=lambda d: d.t_new / d.t_old).groupby("name")["r"].median())
    pairs["ratio"] = pairs["name"].map(ratio)
    est = np.where(pairs.t_old.notna(), pairs.t_old,
                   np.where(pairs.ratio.notna() & (pairs.ratio > 0), pairs.t_new / pairs.ratio, pairs.t_new))
    pairs["t_cf"] = est
    lut = {}
    for loc, key, v in zip(pairs["loc"].to_numpy(), pairs["key"].to_numpy(), est):
        lut[(loc, key)] = v
    # vectorised lookup via a per-slot dict -> dense table on (loc, key)
    nk = len(new["keys"])
    dense = np.full((S, nk), np.nan, dtype=np.float32)
    dense[pairs["loc"].to_numpy(), pairs["key"].to_numpy()] = est
    T = dense[np.arange(S)[None, :], new["K"]].astype(np.float64)
    T = np.where(np.isnan(T), new["T"], T)
    mi = new["moe_i"]
    # mega_moe keys absent from the old run: interpolate the old price over num_tokens
    # (a ratio fallback would carry db5's routing excess into the "old price").
    ot = old_moe_curve
    miss = ~np.isin(new["K"][:, mi], pairs.loc[(pairs["loc"] == mi) & pairs.t_old.notna(), "key"].to_numpy())
    if miss.any():
        T[miss, mi] = np.interp(new["feats"].moe_tokens.to_numpy()[miss], ot.index.to_numpy(), ot.to_numpy())
    if moe_mode == "balanced":
        T[:, mi] = new["T"][:, mi] - new["imb"]
    elif moe_mode == "routed":
        T[:, mi] = new["T"][:, mi]
    # coverage per location (share of db5 occurrences with an exact old key)
    occ = pd.DataFrame(dict(loc=np.tile(np.arange(S), len(new["T"])), key=new["K"].ravel()))
    occ = occ.merge(pairs[["loc", "key", "t_old"]], on=["loc", "key"], how="left")
    occ["name"] = names[occ["loc"].to_numpy()]
    cov = occ.assign(hit=occ.t_old.notna()).groupby("name")["hit"].mean()
    return T, ratio, cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["decode", "prefill", "all"])
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("out")
    ap.add_argument("--lo", type=float, default=3600000.)
    ap.add_argument("--hi", type=float, default=10800000.)
    a = ap.parse_args()
    old = load(a.old, a.lo, a.hi, a.mode)
    new = load(a.new, a.lo, a.hi, a.mode)
    assert old["names"] == new["names"], "slot layouts differ"
    locs = list(dict.fromkeys(old["names"]))
    L = len(locs)
    po, pn = folded(old, locs), folded(new, locs)
    for run, p in ((old, po), (new, pn)):
        err = np.abs(p.sum(1) - run["feats"].total_time_ms.to_numpy()).max()
        assert err < 0.01, err
        run["parts"] = p
    oldp = price_table(old)
    old_moe_curve = pd.Series(old["T"][:, old["moe_i"]]).groupby(old["feats"].moe_tokens.to_numpy()).mean()
    cf = {}
    cov = ratio = None
    for mode in ("old", "balanced", "routed"):
        T, ratio, cov = reprice(new, oldp, mode, old_moe_curve)
        cf[mode] = folded(new, locs, T)
    # per-row features + totals
    for tag, run in (("old", old), ("db5", new)):
        f = run["feats"].copy()
        f["moe_ms"] = run["parts"][:, locs.index(MOE)]
        f["moe_slot_ms"] = run["T"][:, run["moe_i"]]
        f["moe_imbalance_slot_ms"] = run["imb"]
        if tag == "db5":
            for k, v in cf.items():
                f[f"cf_{k}_step_ms"] = v.sum(1)
        f.to_csv(f"{a.out}_rows_{tag}.csv", index=False)
    # location table, mean ms per iteration
    def mean(p):
        return p.mean(0)
    tab = pd.DataFrame(dict(location=locs, old_ms=mean(po), db5_ms=mean(pn),
                            cf_old_prices_ms=mean(cf["old"]), cf_moe_balanced_ms=mean(cf["balanced"]),
                            cf_moe_routed_ms=mean(cf["routed"])))
    tab["delta_ms"] = tab.db5_ms - tab.old_ms
    tab["share_of_delta"] = tab.delta_ms / tab.delta_ms.sum()
    tab["shape_effect_ms"] = tab.cf_old_prices_ms - tab.old_ms
    tab["price_effect_ms"] = tab.db5_ms - tab.cf_old_prices_ms
    tab["price_ratio_median"] = tab.location.map(ratio)
    tab["exact_key_coverage"] = tab.location.map(cov)
    tab = tab.sort_values("delta_ms", key=np.abs, ascending=False)
    tab.to_csv(f"{a.out}_locations.csv", index=False)
    # MoE price curve at equal busiest-rank tokens
    mo = pd.DataFrame(dict(tok=old["feats"].moe_tokens, old=old["T"][:, old["moe_i"]])).groupby("tok")["old"].mean()
    mn = pd.DataFrame(dict(tok=new["feats"].moe_tokens, routed=new["T"][:, new["moe_i"]],
                           imb=new["imb"])).groupby("tok").mean()
    mn["balanced"] = mn.routed - mn.imb
    curve = mn.join(mo, how="inner").reset_index()
    curve.to_csv(f"{a.out}_moe_price_curve.csv", index=False)
    # per-iteration step / MoE at matched busiest-rank tokens
    edges = [0, 64, 256, 1024, 2048, 4096, 8191, 8193]
    bins = []
    for tag, run, p in (("old", old, po), ("db5", new, pn)):
        f = run["feats"]
        b = pd.cut(f.max_rank_tokens, edges, right=False)
        d = pd.DataFrame(dict(bin=b.astype(str), n=1, max_rank_tokens=f.max_rank_tokens, batch_tokens=f.batch_tokens,
                              step_ms=p.sum(1), moe_ms=p[:, locs.index(MOE)],
                              moe_imbalance_ms=run["imb"] * 64,
                              attn_side_ms=p.sum(1) - p[:, locs.index(MOE)]))
        g = d.groupby("bin", sort=False).agg(n=("n", "sum"), max_rank_tokens=("max_rank_tokens", "mean"),
                                             batch_tokens=("batch_tokens", "mean"), step_ms=("step_ms", "mean"),
                                             moe_ms=("moe_ms", "mean"), moe_imbalance_ms=("moe_imbalance_ms", "mean"),
                                             non_moe_ms=("attn_side_ms", "mean")).reset_index()
        g.insert(0, "run", tag)
        bins.append(g)
    bins = pd.concat(bins).sort_values(["bin", "run"])
    bins.to_csv(f"{a.out}_token_bins.csv", index=False)
    print(bins.to_string())
    summ = dict(
        mode=a.mode, old=str(a.old), new=str(a.new), window_ms=[a.lo, a.hi],
        rows_old=len(po), rows_db5=len(pn),
        step_old_ms=float(po.sum(1).mean()), step_db5_ms=float(pn.sum(1).mean()),
        cf_old_prices_ms=float(cf["old"].sum(1).mean()),
        cf_moe_balanced_ms=float(cf["balanced"].sum(1).mean()),
        cf_moe_routed_ms=float(cf["routed"].sum(1).mean()),
        moe_layer_slot_old_ms=float(old["T"][:, old["moe_i"]].mean()),
        moe_layer_slot_db5_ms=float(new["T"][:, new["moe_i"]].mean()),
        moe_layer_imbalance_db5_ms=float(new["imb"].mean()),
        feats_old=old["feats"].drop(columns=["iter_id", "wall_start_ms"]).mean().to_dict(),
        feats_db5=new["feats"].drop(columns=["iter_id", "wall_start_ms"]).mean().to_dict(),
        iters_in_window_old=int(old["feats"].iter_id.max() - old["feats"].iter_id.min()),
        iters_in_window_db5=int(new["feats"].iter_id.max() - new["feats"].iter_id.min()),
        span_ms_old=float(old["feats"].wall_start_ms.max() - old["feats"].wall_start_ms.min()),
        span_ms_db5=float(new["feats"].wall_start_ms.max() - new["feats"].wall_start_ms.min()),
    )
    Path(f"{a.out}_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print(tab.head(15).to_string())
    print(curve.to_string())


if __name__ == "__main__":
    main()
