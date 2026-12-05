"""Paired cold prefill measurements at the workload lane's representative bucket medians."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from compare_h16 import compare_pair, load_baseline

from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_mqa_attention import make_umma_launch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("deployment", choices=("tp8", "dp8"))
    p.add_argument("baseline", type=Path, help="Old Gluon module or FA4 package __init__.py")
    p.add_argument("targets", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    old = load_baseline(args.baseline)
    if args.deployment == "dp8":
        from profiling.runners.attention.sparse_shared_kv_fa4 import make_launch as current

        heads, options = 128, {}
    else:
        current = make_umma_launch
        heads, options = 16, dict(perpage=True, width=256, swiz=128, lookup=2, soft=3)
    rng = np.random.default_rng(1719)
    with args.targets.open() as source, args.out.open("w", newline="") as out:
        targets = csv.DictReader(source)
        extra = [
            "before_us",
            "after_us",
            "before_max_head_error",
            "max_head_error",
            "before_windows_us",
            "after_windows_us",
        ]
        writer = csv.DictWriter(out, fieldnames=targets.fieldnames + extra)
        writer.writeheader()
        for row in targets:
            if row["deployment"] != args.deployment:
                continue
            r, end = int(row["rows"]), int(row["end_context"])
            a = make_inputs(r, end, heads, 256, 192, 16, 128, 0)
            funcs = (old(a, 16, **options), current(a, 16))
            (before, after), errors, ws = compare_pair(a, funcs, rng, 3)
            writer.writerow(
                dict(
                    row,
                    before_us=before,
                    after_us=after,
                    before_max_head_error=errors[0],
                    max_head_error=errors[1],
                    before_windows_us=ws[0],
                    after_windows_us=ws[1],
                )
            )
            out.flush()
            print(row["regime"], r, end, before, after, flush=True)


if __name__ == "__main__":
    main()
