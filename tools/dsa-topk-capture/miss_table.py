"""Aggregate replay outputs into (a) the simulator's HiSparse miss table and
(b) a summary for the report.

Per request-step the replay gives, for each of the 21 indexer leader layers,
the union size U and the misses. A leader's IndexShare followers see the same
selections and share its residency state, so their misses equal the leader's:
  misses per layer   = sum_l g_l miss_l / 78       (g_l = layers served by l)
  prefetchable share = sum_l (g_l - 1) miss_l / sum_l g_l miss_l
  union per layer    = sum_l g_l U_l / 78

Round-length reweighting. With a buffer rebuilt per round (cold), most misses
are the fill at the start of a round, so misses per step depend strongly on
how far into its round a request is, i.e. on the workload's output lengths.
The transcripts' rounds are short (mean 235 tokens) next to AgentX decode
(mean 863, step-weighted much longer), so the per-step mean is taken as
  m(ctx bucket) = sum_n m(ctx bucket, n) H(ctx bucket, n) / sum_n H
with m(cb, n) the replay's mean misses per step at context bucket cb and
round offset bin n (tokens decoded so far in the round, log2 bins), and H the
number of request-steps the target workload (an AgentX decode trace: prefix +
input = round start context, output_len, committed tokens per step = stride)
spends in that cell -- the weight the simulator gives each request-step.
Cells the replay does not cover fall back to the pooled-over-context value of
that offset bin, and offsets past the replay's longest rounds to its last
offset bin (the within-round steady state). Steps with ctx <= B are left out
(the simulator's fast path is 0 there).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from replay import leader_weights

G = leader_weights()
NB = 14  # offset bins: [0,16), [16,32), ..., [2^17, inf) tokens


def offset_bin(n):
    n = np.asarray(n)
    return np.clip(np.floor(np.log2(np.maximum(n, 1) / 8)).astype(int), 0, NB - 1) * (n >= 16)


def parse_key(key):
    parts = key.split("_")
    B = int(parts[0][1:])
    w = int(parts[1][1:])
    init = parts[2]
    stride = w
    tail = 0
    for p in parts[3:]:
        if p.startswith("s"):
            stride = int(p[1:])
        if p.startswith("t"):
            tail = int(p[1:])
    return B, w, init, stride, tail


def workload_hist(trace: str, bucket: int, stride: int, nbuckets: int):
    """H[cb, nb]: request-steps of the trace's rounds per (ctx bucket, offset bin)."""
    H = np.zeros((nbuckets, NB))
    for r in csv.DictReader(open(trace)):
        c0 = int(r["prefix_len"]) + int(r["input_len"])
        n = np.arange(0, int(r["output_len"]), stride)
        cb = np.minimum((c0 + n) // bucket, nbuckets - 1)
        np.add.at(H, (cb, offset_bin(n)), 1)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", default="/scratch/kanzhu/glm53-topk/replay")
    ap.add_argument("--transcripts", default="/scratch/kanzhu/glm53-topk/transcripts")
    ap.add_argument("--trace", required=True, help="AgentX decode trace CSV (prefix_len, input_len, output_len)")
    ap.add_argument("--table", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--init", default="cold")
    ap.add_argument("--bucket", type=int, default=16384)
    ap.add_argument("--nbuckets", type=int, default=16)
    ap.add_argument("--min-steps", type=int, default=100)
    ap.add_argument("--widths", nargs="+", default=["1:1", "2:2", "4:3", "8:4"], help="width:stride for the table")
    ap.add_argument("--buffers", type=int, nargs="+", default=[16384, 24576, 49152, 98304])
    args = ap.parse_args()

    files = sorted(f for f in Path(args.replay).glob("*.npz") if not f.name.endswith(".tmp.npz"))
    metas = {f.stem: json.loads((Path(args.transcripts) / f.stem / "meta.json").read_text()) for f in files}
    NBK = args.nbuckets
    # per key: sums over (cb, nb) cells
    S = defaultdict(lambda: {"m": np.zeros((NBK, NB)), "pre": np.zeros((NBK, NB)), "tot": np.zeros((NBK, NB)),
                             "n": np.zeros((NBK, NB)), "u": np.zeros(NBK), "un": np.zeros(NBK), "mf": np.zeros(NBK),
                             "kinds": defaultdict(lambda: [0.0, 0.0, 0])})
    for f in files:
        z = np.load(f)
        meta = metas[f.stem]
        starts = np.array([max(s - 1, 0) for s, _ in meta["assistant_spans"]])
        for key in sorted({k.split("/")[0] for k in z.files}):
            B, w, init, stride, tail = parse_key(key)
            ctx = z[f"{key}/ctx"].astype(np.int64)
            rnd = z[f"{key}/round"]
            sel = ctx > B
            if not sel.any():
                continue
            miss = z[f"{key}/miss"][sel].astype(np.float64)
            union = z[f"{key}/union"][sel].astype(np.float64)
            ctx, rnd = ctx[sel], rnd[sel]
            m = (miss * G).sum(1) / G.sum()
            tot = (miss * G).sum(1)
            pre = (miss * (G - 1)).sum(1)
            u = (union * G).sum(1) / G.sum()
            mf = (miss / np.maximum(union, 1)).mean(1)
            cb = np.minimum(ctx // args.bucket, NBK - 1)
            nb = offset_bin(ctx - starts[rnd])
            a = S[key]
            np.add.at(a["m"], (cb, nb), m)
            np.add.at(a["pre"], (cb, nb), pre)
            np.add.at(a["tot"], (cb, nb), tot)
            np.add.at(a["n"], (cb, nb), 1)
            np.add.at(a["u"], cb, u)
            np.add.at(a["un"], cb, 1)
            np.add.at(a["mf"], cb, mf)
            k = a["kinds"][meta["kind"]]
            k[0] += m.sum(); k[1] += u.sum(); k[2] += len(m)

    hists = {}

    def weighted(key):
        """Per ctx bucket: (reweighted misses, prefetchable, raw mean, steps) or None."""
        B, w, init, stride, tail = parse_key(key)
        if stride not in hists:
            hists[stride] = workload_hist(args.trace, args.bucket, stride, NBK)
        H = hists[stride]
        a = S[key]
        n = a["n"]
        pooled_n = n.sum(0)
        pooled_m = np.divide(a["m"].sum(0), pooled_n, out=np.full(NB, np.nan), where=pooled_n > 0)
        pooled_p = np.divide(a["pre"].sum(0), a["tot"].sum(0), out=np.full(NB, np.nan), where=a["tot"].sum(0) > 0)
        last = max((i for i in range(NB) if pooled_n[i] >= args.min_steps), default=None)
        if last is None:
            return None
        rows = []
        for cb in range(NBK):
            if n[cb].sum() < args.min_steps or H[cb].sum() == 0:
                rows.append(None)
                continue
            cell_m = np.divide(a["m"][cb], n[cb], out=np.full(NB, np.nan), where=n[cb] >= args.min_steps)
            cell_p = np.divide(a["pre"][cb], a["tot"][cb], out=np.full(NB, np.nan), where=(n[cb] >= args.min_steps) & (a["tot"][cb] > 0))
            fill_m = np.where(np.isnan(cell_m), pooled_m, cell_m)
            fill_p = np.where(np.isnan(cell_p), pooled_p, cell_p)
            fill_m[last + 1:] = fill_m[last]
            fill_p[last + 1:] = fill_p[last]
            fill_m = np.nan_to_num(fill_m, nan=pooled_m[last])
            fill_p = np.nan_to_num(fill_p, nan=pooled_p[last])
            h = H[cb]
            mw = float((fill_m * h).sum() / h.sum())
            pw = float((fill_p * fill_m * h).sum() / max((fill_m * h).sum(), 1e-9))
            covered = float(h[(n[cb] >= args.min_steps)].sum() / h.sum())
            rows.append({"bucket": cb, "ctx": (cb + 0.5) * args.bucket, "misses_per_layer": mw, "prefetchable": pw,
                         "raw_misses_per_layer": float(a["m"][cb].sum() / n[cb].sum()),
                         "union_per_layer": float(a["u"][cb] / a["un"][cb]),
                         "miss_fraction_of_union_raw": float(a["mf"][cb] / a["un"][cb]),
                         "replay_steps": int(n[cb].sum()), "workload_steps_covered": covered})
        return rows

    summary = {"init": args.init, "trace": args.trace, "transcripts": len(files), "configs": {}}
    for key in sorted(S):
        a = S[key]
        summary["configs"][key] = {
            "buckets": [r for r in (weighted(key) or []) if r],
            "by_offset_pooled": [float(x) for x in np.divide(a["m"].sum(0), a["n"].sum(0), out=np.full(NB, np.nan), where=a["n"].sum(0) > 0)],
            "steps_by_offset": [int(x) for x in a["n"].sum(0)],
            "by_kind": {k: {"misses_per_layer": v[0] / v[2], "union_per_layer": v[1] / v[2], "steps": v[2]} for k, v in a["kinds"].items()},
        }
    Path(args.summary).write_text(json.dumps(summary, indent=1))

    ws = [tuple(int(x) for x in w.split(":")) for w in args.widths]
    points = [(cb + 0.5) * args.bucket for cb in range(NBK)]
    out_buffers = []
    for B in args.buffers:
        grids_m, grids_p, ok = [], [], True
        for w, s in ws:
            key = f"B{B}_w{w}_{args.init}" + (f"_s{s}" if s != w else "")
            rows = [r for r in (weighted(key) or []) if r] if key in S else []
            if not rows:
                ok = False
                break
            xs = [r["ctx"] for r in rows]
            grids_m.append([round(float(np.interp(p, xs, [r["misses_per_layer"] for r in rows])), 3) for p in points])
            grids_p.append([round(float(np.interp(p, xs, [r["prefetchable"] for r in rows])), 5) for p in points])
        if ok:
            out_buffers.append({"buffer_tokens": B, "misses_per_layer": grids_m, "prefetchable_fraction": grids_p})
    table = {
        "source": f"GLM-5.3 NVFP4 DSA top-k (vLLM 5629b26 teacher-forced prefill) on {len(files)} SWE-rebench OpenHands "
                  f"transcripts; LRU replay, {args.init} buffer per round, width:stride {' '.join(args.widths)}; "
                  f"reweighted to round lengths of {Path(args.trace).name}; tools/dsa-topk-capture",
        "top_k": 2048,
        "widths": [w for w, _ in ws],
        "ctx_points": points,
        "buffers": out_buffers,
    }
    Path(args.table).parent.mkdir(parents=True, exist_ok=True)
    Path(args.table).write_text(json.dumps(table, indent=1))
    print("table buffers", [b["buffer_tokens"] for b in out_buffers])


if __name__ == "__main__":
    main()
