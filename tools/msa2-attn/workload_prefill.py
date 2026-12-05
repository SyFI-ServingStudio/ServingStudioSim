"""Trace-shaped per-rank prefill benchmarks: independent causal selections per row.

End contexts are explicit. group=0 is one request and group>0 introduces other
requests (sharing only within that group); no actual MiniMax routing trace exists.
"""

import argparse
import csv
import itertools
from pathlib import Path

import torch
from cold_time import cold_us
from gather_envelope import run as gather

from profiling.profilers.cupti_kernel_profiler import default_l2_flush_bytes
from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference
from profiling.runners.attention.sparse_shared_kv_mqa_attention import make_umma_launch
from profiling.runners.attention.sparse_shared_kv_triton import make_launch as triton_launch
from profiling.runners.attention.sparse_shared_kv_trtllm import make_launch as vendor

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--heads", type=int, required=True)
p.add_argument("--rows", type=int, nargs="+", default=[512, 2048, 8192])
p.add_argument("--contexts", type=int, nargs="+", default=[65536, 131072, 262144, 458752])
p.add_argument(
    "--targets", type=Path, help="Workload bucket CSV with deployment, rows and end_context"
)
p.add_argument(
    "--floor-only", action="store_true", help="Measure the checksum-verified gather sweep alone"
)
p.add_argument("--group", type=int, default=0)
p.add_argument("--backends", nargs="+", default=["triton", "vendor", "native"])
p.add_argument("--no-floor", action="store_true")
o = p.parse_args()
print(
    f"CACHE,deviceL2={torch.cuda.get_device_properties(0).L2_cache_size},"
    f"repoDefault={default_l2_flush_bytes(0)},explicit={256 << 20}",
    flush=True,
)
if o.targets:
    with o.targets.open() as f:
        deployment = {16: "tp8", 128: "dp8"}[o.heads]
        targets = [
            (int(t["rows"]), int(t["end_context"]))
            for t in csv.DictReader(f)
            if t["deployment"] == deployment
        ]
else:
    targets = itertools.product(o.rows, o.contexts)
for r, c in targets:
    h = o.heads
    args = make_inputs(r, c, h, 256, 192, 16, 128, o.group)
    q, kv, b, tab, req, pos, out = args
    idx = sorted({0, r // 2, r - 1})
    if not o.floor_only:
        expect = torch.stack([reference(args, 16, i) for i in idx])
    # Count the physical selected KV once for capacity, and once per row for
    # SMEM/L2 traffic. A 16-token-page bitmask preserves causal tails exactly.
    n = ((pos[:, None] - b * 16 + 1).clamp(0, 16) * (b >= 0)).to(torch.int32)
    pages = tab[req[:, None].long(), b.clamp_min(0).long()]
    mx = torch.zeros(kv.shape[0] // 16, dtype=torch.int32, device=q.device)
    mx.scatter_reduce_(0, pages.flatten().long(), n.flatten(), reduce="amax", include_self=True)
    valid = int(n.sum().item())
    uni = int(mx.sum().item())
    reads = uni * 256 + q.numel() + sum(x.numel() * x.element_size() for x in [b, tab, req, pos])
    writes = out.numel() * 2
    print(f"BYTES,{r},{c},{h},{o.group},{valid},{uni},{reads},{writes}", flush=True)
    candidates = {"triton": triton_launch, "vendor": vendor, "native": make_umma_launch}
    if "fa4" in o.backends:
        from profiling.runners.attention.sparse_shared_kv_fa4 import make_launch as fa4_launch

        candidates["fa4"] = fa4_launch
    for name in [] if o.floor_only else o.backends:
        build = candidates[name]
        fn = build(args, 16)
        fn()
        check_output(out[idx], expect)
        us = cold_us(fn)
        print(f"WORKLOAD,{r},{c},{h},{o.group},{name},{us:.3f}", flush=True)
    if not o.no_floor:
        vals = []
        for units, warps, l2 in itertools.product([512, 1024, 2048, 4096], [4, 8], [False, True]):
            us = gather(r, c, h, units, warps, l2, o.floor_only, args)
            vals.append((us, units, warps, l2))
        t, u, w, cache_hint = min(vals)
        print(f"ENVELOPE,{r},{c},{h},{o.group},{t:.3f},{u},{w},{int(cache_hint)}", flush=True)
