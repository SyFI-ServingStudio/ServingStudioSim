"""Share of the simulated iteration (B200-timed proxy) that MSA2 attention and the indexer take, per run.

Leaf multiplicity = product of the CostTree's Scale{n} factors on the leaf's path (cost_manifest). A Max node
(DP ranks) is followed into its children as if summed, so the check column `leaf_sum/total` exceeds 1 when a
Max node is present; shares are then taken over leaf_sum (sum of all leaves), i.e. GPU-time shares.
Steady window t >= 60 min; every 8th iteration.
Usage: share.py RUN_DIR [RUN_DIR ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

GROUPS = {
    "attn_decode": lambda n: n.endswith(".attn_decode"),
    "attn_prefill": lambda n: n.endswith(".attn_prefill"),
    "idx_decode": lambda n: ".indexer.decode_" in n,
    "idx_prefill": lambda n: any(n.endswith(f".indexer.{k}") for k in ("logits", "block_max", "block_topk")),
    "idx_other": lambda n: ".indexer." in n,
    "moe": lambda n: ".moe." in n,
    "draft": lambda n: ".draft." in n,
}


def multiplicities(section):
    nodes, slots = section["nodes"], section["slots"]
    mult = np.zeros(len(slots))
    has_max = False

    def walk(i, m):
        nonlocal has_max
        node = nodes[i]
        (kind, body), = node.items()
        if kind == "Leaf":
            mult[body] += m
        elif kind == "Scale":
            for c in range(body["children"]["start"], body["children"]["end"]):
                walk(c, m * body["n"])
        else:
            has_max |= kind != "Sum"
            for c in range(body["children"]["start"], body["children"]["end"]):
                walk(c, m)

    walk(0, 1.0)
    return mult, has_max


def main():
    for run in map(Path, sys.argv[1:]):
        sec = json.load(open(run / "raw/cost_manifest/worker_main_0.json"))["sections"][0]
        mult, has_max = multiplicities(sec)
        names = [s["name"] for s in sec["slots"]]
        masks = {}
        taken = np.zeros(len(names), bool)
        for g, f in GROUPS.items():
            m = np.array([f(n) for n in names]) & ~taken
            masks[g] = m
            taken |= m
        acc = {g: 0.0 for g in GROUPS}
        leaf_sum = total = 0.0
        pf = pq.ParquetFile(run / "raw/cost_log/worker_main_0.parquet")
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["iter_id", "wall_start_ms", "total_time_ms", "slot_time_ms"])
            it = t.column("iter_id").to_numpy()
            ts = t.column("wall_start_ms").to_numpy()
            keep = np.nonzero((ts >= 3.6e6) & (it % 8 == 0))[0]
            if not len(keep):
                continue
            tot = t.column("total_time_ms").to_numpy()
            st = t.column("slot_time_ms")
            for i in keep:
                v = np.asarray(st[int(i)].as_py()) * mult
                leaf_sum += v.sum()
                total += tot[i]
                for g in GROUPS:
                    acc[g] += v[masks[g]].sum()
        sh = {g: round(100 * acc[g] / leaf_sum, 1) for g in GROUPS}
        print(json.dumps(dict(run=str(run), max_node=has_max, leaf_sum_over_total=round(leaf_sum / total, 3), **sh)))


if __name__ == "__main__":
    main()
