"""A/B head tiling / page tiling. Validate every timed shape against FP32 first."""

import argparse
import itertools

import torch

from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference
from profiling.runners.attention.sparse_shared_kv_triton import make_launch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--smoke", action="store_true")
p.add_argument("--heads", type=int, nargs="+", default=[16, 128])
p.add_argument("--rows", type=int, nargs="+", default=[1, 9, 72, 256, 1024])
p.add_argument("--bh", type=int, nargs="+", default=[16, 32, 64, 128])
p.add_argument("--bn", type=int, nargs="+", default=[32, 64, 128])
p.add_argument("--splits", type=int, nargs="+", default=[0])
opts = p.parse_args()
for h, r in itertools.product(opts.heads, opts.rows):
    args = make_inputs(r, 32768, h, 256, 192, 16, 128, 9 if r < 1000 else 0)
    rows = sorted({0, r // 2, r - 1})
    expected = torch.stack([reference(args, 16, row) for row in rows])
    for bh, bn, split in itertools.product(opts.bh, opts.bn, opts.splits):
        if bh > max(h, 64):
            continue
        try:
            fn = make_launch(args, 16, override_bn=bn, override_bh=bh, override_splits=split)
            fn()
            check_output(args[-1][rows], expected)
            us = Timer.cupti(fn, warmup=3, min_rep=12, min_duration_ms=5, max_rep=80) * 1000
            print(f"TILE,{r},{h},{bh},{bn},{split},{us:.3f}", flush=True)
        except RuntimeError as exc:
            print(f"FAIL,{r},{h},{bh},{bn},{split},{exc}", flush=True)
