"""Check the registered CuTe paged decode boundary including page mapping and optional merge."""

import argparse

import torch

from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_cute_decode import make_launch
from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, nargs="+", default=[9, 72, 512])
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--stress", action="store_true")
    p.add_argument(
        "--splits",
        type=int,
        help="Override the selected split count for a correctness/timing comparison.",
    )
    opt = p.parse_args()
    for rows in opt.rows:
        args = make_inputs(rows, opt.context, 128, 256, 192, 16, 128, 9)
        q, kv, b, tab, req, pos, o = args
        if opt.stress:
            b[0, :] = -1
            b[-1, :] = -1
            b[-1, -1] = 0
            pos[-1] = 0
            b[1:-1:2, ::2] = -1
            pos[1:-1:2] //= 2
        ix = list(range(rows)) if opt.stress else sorted({0, rows // 2, rows - 1})
        ex = torch.stack([reference(args, 16, i) for i in ix])
        o.fill_(float("nan"))
        fn = make_launch(args, 16, splits=opt.splits)
        fn()
        torch.cuda.synchronize()
        check_output(o[ix], ex)
        print(
            "CUTE",
            rows,
            opt.context,
            Timer.cupti(fn, warmup=3, min_duration_ms=5, max_rep=80) * 1000,
            flush=True,
        )
