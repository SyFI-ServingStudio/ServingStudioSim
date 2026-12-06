"""Per-step time by block against batch, for the decode runs of run.py.

usage: uv run --no-sync python experiments/m4_decode/breakdown.py <run root> [out dir]

Same window as points.py (last 2/3 of the run). Each sampled step's slot times are folded through
the cost tree (Sum/Scale summed with their layer counts, Max/Parallel charged to the longest
branch, ties split), so the blocks add up to the step time. For ideal<N> the logged times are the
single-device ones; they are divided by N (the device's gpu_time_multiplier) to give wall ms.

Blocks: moe (mega_moe + mega_gate), gemm (dense projections), attn (MSA2 main attention),
indexer (MSA2 block indexer), draft (DSpark proposer, incl. its attention), comm, other.
"""
import csv, glob, json, re, sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

BLOCKS = ["moe", "gemm", "attn", "indexer", "draft", "comm", "other"]


def block(s):
    n, k = s["name"], s["kind"]
    if ".draft." in n or ".aux_gather." in n:
        return "draft"
    if k in ("mega_moe", "mega_gate"):
        return "moe"
    if ".indexer." in n:
        return "indexer"
    if k == "sparse_shared_kv_mqa_attention":
        return "attn"
    if "gemm" in k:
        return "gemm"
    if any(x in k for x in ("all_reduce", "all_gather", "reduce_scatter", "collective", "p2p")):
        return "comm"
    return "other"


def cost_plan(section):
    nodes, cats = section["nodes"], [BLOCKS.index(block(s)) for s in section["slots"]]

    def region(root):
        leaves, maxima = [[] for _ in BLOCKS], []

        def collect(pos, weight):
            (kind, body), = nodes[pos].items()
            if kind == "Leaf":
                leaves[cats[body]].append((body, weight))
                return
            ch = range(body["children"]["start"], body["children"]["end"])
            if kind in ("Max", "Parallel"):
                maxima.append((weight / body["overlap"], [region(c) for c in ch]))
            elif kind == "Sum":
                for c in ch:
                    collect(c, weight)
            else:
                assert kind == "Scale" and len(ch) == 1
                collect(ch[0], weight * body["n"])

        collect(root, 1.0)
        return [(np.array([x[0] for x in g], dtype=int), np.array([x[1] for x in g])) for g in leaves], maxima

    return region(0)


def fold(plan, slots):
    leaves, maxima = plan
    out = np.zeros((len(slots), len(BLOCKS)))
    for i, (idx, w) in enumerate(leaves):
        if idx.size:
            out[:, i] = w @ slots[:, idx].T
    for weight, children in maxima:
        br = np.stack([fold(c, slots) for c in children])
        cost = br.sum(axis=2)
        top = cost.max(axis=0)
        ties = abs(cost - top) <= 1e-9 * np.maximum(1.0, top)
        out += weight * np.einsum("brc,br->rc", br, ties) / ties.sum(axis=0)[:, None]
    return out


def row(run):
    trace, layout, k, c = re.fullmatch(r"(\w+?)_(\w+)_k(\d+)_c(\d+)", run.name).groups()
    cfg = yaml.safe_load((run / "preset.yaml").read_text())
    hi = float(cfg["workload"]["duration_ms"])
    lo = hi / 3
    scale = cfg["pools"]["main"]["groups"][0]["worker"].get("gpu_time_multiplier", 1.0)
    sec, = [s for s in json.loads(Path(glob.glob(str(run / "raw/cost_manifest/*.json"))[0]).read_text())["sections"]
            if s["section"] == "iter"]
    plan = cost_plan(sec)
    acc, tot, bs, n, err = np.zeros(len(BLOCKS)), 0.0, 0, 0, 0.0
    for f in sorted((run / "raw/cost_log").glob("*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(columns=["wall_start_ms", "total_time_ms", "slot_time_ms", "groups"], batch_size=1024):
            w = b.column(0).to_numpy()
            m = (w >= lo) & (w < hi)
            if not m.any():
                continue
            g = b.column(3)
            off = g.offsets.to_numpy() - g.offsets[0].as_py()
            cnt = np.diff(np.r_[0, np.cumsum(g.flatten().field("decode_request_count").to_numpy())][off])
            parts = fold(plan, b.column(2).flatten().to_numpy().reshape(len(w), -1)[m])
            dt = b.column(1).to_numpy()[m]
            err = max(err, float(np.abs(parts.sum(1) - dt).max() / dt.max()))
            acc += parts.sum(0)
            tot += dt.sum()
            bs += int(cnt[m].sum())
            n += int(m.sum())
    return dict(trace=trace, layout=layout, k=int(k), c=int(c), steps=n, batch_mean=bs / n,
                step_ms=scale * tot / n, **{f"{x}_ms": scale * a / n for x, a in zip(BLOCKS, acc)},
                fold_rel_err=err)


def main():
    root = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "results"
    out.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    runs = sorted(f.parent for f in root.glob("*/success"))
    with ProcessPoolExecutor(16) as ex:
        rows = sorted(ex.map(row, runs), key=lambda r: (r["trace"], r["layout"], r["k"], r["c"]))
    with (out / "breakdown.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "runs; max fold error", max(r["fold_rel_err"] for r in rows))


if __name__ == "__main__":
    main()
