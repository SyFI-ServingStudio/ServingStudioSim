"""On an allocated GPU: PYTHONPATH=. python tools/msa2-attn/bench.py --smoke"""

import argparse

import torch
from floor import make_floor

from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference


def run(r, c, h, group, backends):
    args = make_inputs(r, c, h, 256, 192, 16, 128, group)
    q, cache, blocks, table, req, pos, out = args
    idx = sorted({0, r // 2, r - 1})
    expected = torch.stack([reference(args, 16, row) for row in idx])
    for backend in backends:
        if backend == "floor":
            launch = make_floor(args, 16)
        elif backend == "tilelang":
            from profiling.runners.attention.sparse_shared_kv_tilelang import compile_kernel

            kernel = compile_kernel(h, 256, 192, 16, blocks.shape[1])

            def launch():
                return kernel(*args)
        elif backend.startswith("swap"):
            from profiling.runners.attention.sparse_shared_kv_swap import make_launch

            launch = make_launch(args, 16, spec=backend == "swap")
        elif backend == "gluon":
            from profiling.runners.attention.sparse_shared_kv_gluon import make_launch

            launch = make_launch(args, 16)
        elif backend == "umma":
            from profiling.runners.attention.sparse_shared_kv_triton import make_launch

            launch = make_launch(args, 16, override_bh=64, override_bn=128)
        elif backend == "triton":
            from profiling.runners.attention.sparse_shared_kv_triton import make_launch

            launch = make_launch(args, 16)
        else:
            raise ValueError(backend)
        launch()
        torch.cuda.synchronize()
        if backend != "floor":
            check_output(out[idx], expected)
        if opts.profile:
            torch.cuda.cudart().cudaProfilerStart()
            launch()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            continue
        us = Timer.cupti(launch, warmup=2, min_duration_ms=5, min_rep=12, max_rep=80) * 1000
        print(f"BENCH,{r},{c},{h},{group},{backend},{us:.3f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--shapes", help="semicolon-separated rows,context,heads,rows_per_request")
    p.add_argument("--backends", default="floor,tilelang")
    opts = p.parse_args()
    if opts.shapes:
        shapes = [list(map(int, shape.split(","))) for shape in opts.shapes.split(";")]
    elif opts.sweep:
        shapes = [
            (r, c, h, g)
            for h in (16, 128)
            for c in (2048, 32768, 262144)
            for r, g in ((1, 1), (9, 9), (72, 1), (72, 9), (1024, 0))
        ]
    else:
        shapes = [(2, 27, 16, 2), (1, 2048, 16, 1), (9, 32768, 128, 9)]
    for shape in shapes:
        run(*shape, opts.backends.split(","))
