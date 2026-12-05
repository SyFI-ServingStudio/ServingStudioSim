"""Compare the actual profiler default with explicit 64/256 MiB CUPTI displacements."""

import torch
from cold_time import cold_us

from profiling.profilers.cupti_kernel_profiler import (
    default_l2_flush_bytes,
    profile_kernel_for_duration,
)
from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_mqa_attention import make_umma_launch
from profiling.runners.attention.sparse_shared_kv_trtllm import make_launch as vendor

print(
    "CACHE",
    torch.__version__,
    torch.cuda.get_device_name(),
    torch.cuda.get_device_properties(0).L2_cache_size,
    default_l2_flush_bytes(0),
    flush=True,
)
for h in (16, 128):
    for r, ctx in [(512, 65536), (2048, 131072), (2048, 458752)]:
        args = make_inputs(r, ctx, h, 256, 192, 16, 128, 0)
        for name, build in [("native", make_umma_launch), ("vendor", vendor)]:
            fn = build(args, 16)
            fn()
            torch.cuda.synchronize()
            for flush in (64, None, 256):
                if flush is None:
                    d = profile_kernel_for_duration(
                        fn,
                        num_warmup=2,
                        estimate_iter=6,
                        min_duration_ms=5,
                        min_iter=12,
                        max_iter=48,
                    )
                    us = d.mean_ms * 1e3
                    b = d.clear_l2_bytes
                else:
                    us = cold_us(fn, flush)
                    b = flush << 20
                print(f"FLUSH,{h},{r},{ctx},{name},{b},{us:.3f}", flush=True)
