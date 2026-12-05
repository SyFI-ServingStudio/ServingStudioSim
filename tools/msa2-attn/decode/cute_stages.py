"""Profile real CuTe role-structured calls on fully independent long-context KV pools."""

import argparse

import torch
from batched import force_displacement, physical_inputs

from profiling.profilers.cupti_kernel_profiler import clear_l2_cache
from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_cute_decode import make_launch
from profiling.runners.attention.sparse_shared_kv_inputs import check_output, reference

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", action="store_true")
p.add_argument("--shape", nargs="+", default=["9:32768:9", "1152:262144:9", "512:262144:1"])
opt = p.parse_args()
force_displacement()
for shape in opt.shape:
    r, c, g = map(int, shape.split(":"))
    args = physical_inputs(r, c, 128, g)
    fn = make_launch(args, 16)
    ex = reference(args, 16, 0)
    fn()
    torch.cuda.synchronize()
    check_output(args[-1][0], ex)
    if opt.profile:
        clear_l2_cache(torch.ones(256 * 2**20 // 4, device="cuda", dtype=torch.float32))
        torch.cuda.cudart().cudaProfilerStart()
        fn()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    else:
        names = [None, "map_pages", "split_kv_kernel"]
        if r == 9:
            names += ["reduction_kernel"]
        for name in names:
            print(
                "CUTESTAGE",
                shape,
                name or "total",
                1000
                * Timer.cupti(
                    fn, warmup=2, min_duration_ms=5, min_rep=12, max_rep=60, kernel_name=name
                ),
                flush=True,
            )
