"""Compare split UMMA candidates to the incumbent on identical input tensors."""

import argparse
import sys
from pathlib import Path

import torch

from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_decode import make_launch, make_umma
from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_oracle import check_output, reference_rows
from profiling.runners.attention.sparse_shared_kv_triton import make_launch as triton_launch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floor import make_floor

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--shape", nargs="*", default=["1:2048:16:1", "9:32768:128:9"])
p.add_argument("--cfg", nargs="*", default=["floor", "triton", "64:0:0:0"])
p.add_argument("--stress", action="store_true")
p.add_argument("--profile", action="store_true")
opts = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
for shape in opts.shape:
    r, c, h, g = map(int, shape.split(":"))
    args = make_inputs(r, c, h, 256, 192, 16, 128, g)
    q, kv, b, table, req, pos, o = args
    if opts.stress:
        b[0, :] = -1
        b[-1, :] = -1
        b[-1, -1] = 0
        pos[-1] = 0
        b[1:-1:2, ::2] = -1
        pos[1:-1:2] //= 2
    idx = list(range(r)) if opts.stress else sorted({0, r // 2, r - 1})
    expected = reference_rows(args, 16, idx)
    for cfg in opts.cfg:
        if cfg == "triton":
            launch = triton_launch(args, 16)
        elif cfg == "auto":
            launch = make_launch(args, 16)
        elif cfg.startswith("warp:"):
            from profiling.runners.attention.sparse_shared_kv_decode_warp import (
                make_launch as mkwarp,
            )

            bn, bh, s, w = map(int, cfg.split(":")[1:])
            launch = mkwarp(args, 16, bn=bn, bh=bh, s=s, w=w)
        elif cfg == "floor":
            launch = make_floor(args, 16)
        else:
            bn, bh, s, bulk, *tail = map(int, cfg.split(":"))
            if bh > h:
                continue
            launch = make_umma(
                args,
                16,
                bn=bn,
                bh=bh or None,
                splits=s or None,
                bulk=bool(bulk),
                ws=tail[0] if tail else 0,
            )
        launch()
        torch.cuda.synchronize()
        if cfg != "floor":
            check_output(o[idx], expected)
            if opts.stress:
                assert torch.equal(o[-1], expected.exact[-1])
        if opts.profile:
            torch.cuda.cudart().cudaProfilerStart()
            launch()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        else:
            us = Timer.cupti(launch, warmup=2, min_duration_ms=5, min_rep=12, max_rep=80) * 1000
            print(f"RESULT,{shape},{cfg},{us:.3f}", flush=True)
