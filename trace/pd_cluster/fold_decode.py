#!/usr/bin/env python3
"""Pure-decode trace from a session trace (the GLM-5.3 non-Flash decode presets, presets/glm53_deploy/decode_*.yaml).

Each sampled request becomes an independent decode-only request: prefix_len = its whole context minus one token
(prefix_len + input_len - 1), input_len = 1, output_len unchanged, accept_rate kept (first k entries; k = 0 drops it).
Rows are a uniform sample without replacement (--sample, seed --seed) in shuffled order, so any prefix a saturated run
consumes is a uniform sample of the source's requests; arrival_time is the row index in ms (saturated arrival ignores it).
Warm-up rows (phase from <src>.requests.csv, when present) are skipped.

Usage: fold_decode.py SRC.csv OUT.csv [--k 7] [--sample 300000] [--seed 0]   (writes OUT.csv + OUT.manifest.json)
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--sample", type=int, default=300000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    side = Path(a.src).with_suffix(".requests.csv")
    warm = set()
    if side.exists():
        with open(side) as f:
            for r in csv.DictReader(f):
                if r.get("phase") == "warmup":
                    warm.add(r["request_id"])
    rows = []
    with open(a.src) as f:
        for r in csv.DictReader(f):
            if r["request_id"] in warm:
                continue
            rows.append((r["request_id"], int(r["prefix_len"]) + int(r["input_len"]), int(r["output_len"]), r.get("accept_rate", "")))
    n_src = len(rows)
    rng = random.Random(a.seed)
    rows = rng.sample(rows, min(a.sample, n_src))
    ctx_sum = out_sum = ctx_max = 0
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "input_len", "output_len", "arrival_time", "prefix_len"] + (["accept_rate"] if a.k else []))
        for i, (rid, ctx, out, acc) in enumerate(rows):
            row = [rid, 1, out, f"{float(i):.1f}", ctx - 1]
            if a.k:
                rates = json.loads(acc)[: a.k]
                row.append("[" + ", ".join(f"{x:.6f}" for x in rates) + "]")
            w.writerow(row)
            ctx_sum += ctx
            out_sum += out
            ctx_max = max(ctx_max, ctx)
    m = {"generator": "trace/pd_cluster/fold_decode.py", "source": Path(a.src).name, "source_sha256": sha(a.src),
         "params": {"k": a.k, "sample": a.sample, "seed": a.seed}, "source_requests": n_src, "requests": len(rows),
         "mean_context_tokens": ctx_sum / len(rows), "max_context_tokens": ctx_max, "mean_output_tokens": out_sum / len(rows),
         "sha256": sha(a.out)}
    Path(a.out).with_suffix(".manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps(m))


if __name__ == "__main__":
    main()
