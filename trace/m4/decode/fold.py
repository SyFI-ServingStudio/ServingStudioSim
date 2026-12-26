"""Fold a session trace's rounds into pinned-KV decode requests (MiniMax-M4 decode study).

    uv run python trace/m4/decode/fold.py <src.csv> <out.csv> --k K [--p P]

Every round of <src.csv> (a session-execution-v2 trace) becomes one independent request that arrives with its whole
prompt already cached: prefix_len = prefix_len + input_len - 1, input_len 1, its recorded output_len. Rows are
shuffled once with random.Random(0) (no replacement, the same order for every K) and arrive 0, 1, 2, ... (saturated
runs ignore arrivals). With K > 0 every row carries `accept_rate` P (the `speculative` tag): one scalar
per-position acceptance, chosen so that (1 - P^(K+1)) / (1 - P) = 4.50, MiniMax-M4's reported mean acceptance length
(0.825871 at K = 7, the released DSpark block); K = 0 writes no accept_rate column. Writes <out.csv> and
<out>.manifest.json (source hash, context and output statistics, output hash).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--k", type=int, required=True, help="DSpark draft tokens (0 = no speculation)")
    ap.add_argument("--p", help="per-position acceptance written as accept_rate (required for K > 0)")
    a = ap.parse_args()
    if a.k and a.p is None:
        ap.error("--p is required for --k > 0")
    if not a.k and a.p is not None:
        ap.error("--p needs --k > 0")

    with a.src.open() as f:
        rows = [(int(r["prefix_len"]) + int(r["input_len"]), int(r["output_len"])) for r in csv.DictReader(f)]
    random.Random(0).shuffle(rows)
    with a.out.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "input_len", "output_len", "arrival_time", "prefix_len"] + (["accept_rate"] if a.k else []))
        for i, (context, output) in enumerate(rows):
            w.writerow([i, 1, output, i, context - 1] + ([a.p] if a.k else []))
    shape = np.array(rows)
    manifest = dict(generator="trace/m4/decode/fold.py", source=a.src.name, source_sha256=sha(a.src), k=a.k,
                    accept_rate=a.p, seed=0, rows=len(rows), mean_context=float(shape[:, 0].mean()),
                    mean_output=float(shape[:, 1].mean()), max_context=int(shape[:, 0].max()),
                    max_context_plus_output=int(shape.sum(axis=1).max()),
                    context_p50_p90_p99=np.percentile(shape[:, 0], [50, 90, 99]).tolist(), sha256=sha(a.out))
    a.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
