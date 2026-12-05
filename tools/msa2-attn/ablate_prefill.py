"""Additive B200 H16 ledger for 2,048 prefill rows following a 128Ki prefix."""

import argparse
import statistics

import torch
import triton
import triton.language as tl
from candidates.ledger16 import make_launch
from cold_time import cold_us
from gather_envelope import run as gather

from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference
from profiling.runners.attention.sparse_shared_kv_mqa_attention import make_umma_launch


@triton.jit
def _empty(X):
    tl.store(X, tl.program_id(0))


p = argparse.ArgumentParser()
p.add_argument("--soft-parts", action="store_true")
p.add_argument("--controls", action="store_true")
p.add_argument("--profile-all", action="store_true")
p.add_argument("--profile-rung", type=int, default=None)
p.add_argument("--rows", type=int, default=2048)
p.add_argument("--prefix", type=int, default=131072)
p.add_argument("--heads", type=int, default=16)
p.add_argument("--reps", type=int, default=3)
o = p.parse_args()
r = o.rows
prefix = o.prefix
c = prefix + r
h = o.heads
a = make_inputs(r, c, h, 256, 192, 16, 128, 0)
q, kv, ids, tab, req, pos, out = a
expect = torch.stack([reference(a, 16, row) for row in (0, r // 2, r - 1)])
if o.soft_parts:
    import numpy as np

    rng = np.random.default_rng(218)
    opts = (
        [("QK", make_launch(a, 16, rung=1))]
        + [
            (n, make_launch(a, 16, rung=2, tap=i))
            for i, n in enumerate(["rowmax", "linear_sum", "exp_sum", "fp8_P"])
        ]
        + [("production", make_umma_launch(a, 16))]
    )
    results = {n: [] for n, _ in opts}
    for name, f in opts:
        f()
        torch.cuda.synchronize()
        if name == "production":
            check_output(out[[0, r // 2, r - 1]], expect)
    for rep in range(5):
        for ix in rng.permutation(len(opts)):
            name, f = opts[ix]
            results[name].append(cold_us(f))
    for name, times in results.items():
        print("SOFT", name, statistics.median(times), times, flush=True)
elif o.profile_all:
    funcs = [make_launch(a, 16, rung=s) for s in [-2, -1, 0, 1, 2, 3, 4]]
    for f in funcs:
        f()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for f in funcs:
        f()
        torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
elif o.controls:
    sink = torch.empty((), device=q.device, dtype=torch.int32)
    opts = [
        ("empty", lambda: _empty[(1,)](sink)),
        ("empty-grid", lambda: _empty[(r,)](sink)),
        ("scaffold", make_launch(a, 16, rung=-2)),
        ("metadata", make_launch(a, 16, rung=-1)),
        ("gather", make_launch(a, 16, rung=0)),
        ("QK", make_launch(a, 16, rung=1)),
        ("P", make_launch(a, 16, rung=2)),
        ("PV-witness", make_launch(a, 16, rung=3)),
        ("PV-no-epi-runtime", make_launch(a, 16, rung=5, store=False)),
        ("PV-epi-runtime", make_launch(a, 16, rung=5, store=True)),
        ("full", make_umma_launch(a, 16)),
    ]
    for name, f in opts:
        f()
        torch.cuda.synchronize()
        if name in ("PV-epi-runtime", "full"):
            check_output(out[[0, r // 2, r - 1]], expect)
    import numpy as np

    rng = np.random.default_rng(375)
    res = {name: [] for name, _ in opts}
    for j in range(5):
        for ix in rng.permutation(len(opts)):
            name, fn = opts[ix]
            res[name].append(cold_us(fn))
    for name, ts in res.items():
        print("CTRL", name, statistics.median(ts), ts, flush=True)
elif o.profile_rung is not None:
    fn = make_launch(a, 16, rung=o.profile_rung)
    fn()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    fn()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
else:
    if h == 16:
        sink = torch.empty((), device=q.device, dtype=torch.int32)
        print("EMPTY", cold_us(lambda: _empty[(1,)](sink)), flush=True)
        for stage in [0, 1, 2, 3, 4, "registered"]:
            fn = (
                make_umma_launch(a, 16) if stage == "registered" else make_launch(a, 16, rung=stage)
            )
            fn()
            torch.cuda.synchronize()
            if stage in [4, "registered"]:
                check_output(out[[0, r // 2, r - 1]], expect)
            times = [cold_us(fn) for _ in range(o.reps)]
            print("LADDER", h, stage, statistics.median(times), times, flush=True)
    data = []
    for unit in [512, 1024, 2048, 4096]:
        for w in [4, 8]:
            for l2 in [False, True]:
                data.append((gather(r, c, h, unit, w, l2, False, a), unit, w, l2))
    print("ENVELOPE", h, min(data), flush=True)
    n = ((pos[:, None] - ids * 16 + 1).clamp(0, 16) * (ids >= 0)).to(torch.int32)
    phys = tab[req[:, None].long(), ids.clamp_min(0).long()]
    mx = torch.zeros(kv.size(0) // 16, dtype=torch.int32, device=q.device)
    mx.scatter_reduce_(0, phys.flatten().long(), n.flatten(), reduce="amax", include_self=True)
    uni = int(mx.sum().item())
    nt = int(n.sum().item())
    R = uni * 256 + q.numel() + sum(x.numel() * x.element_size() for x in (ids, tab, req, pos))
    W = out.numel() * 2
    print("BYTES", h, uni, nt, R, W, flush=True)
