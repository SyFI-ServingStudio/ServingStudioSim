"""Record Gluon warp-role timestamps as a Perfetto-compatible Proton trace.

The role timeline is diagnostic only. Profile rows always use ordinary CUPTI
without Proton instrumentation. This is not an IKET trace.
"""

import argparse

import torch
from triton import profiler as proton
from triton.profiler.mode import Default

from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_mqa_attention import make_umma_launch
from profiling.runners.attention.sparse_shared_kv_oracle import check_output, reference_rows

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--heads", type=int, default=128)
p.add_argument("--producer", type=int, choices=(0, 1), default=0, help="H16 TMA warp to trace")
p.add_argument("--rows", type=int, default=4)
a = p.parse_args()
args = make_inputs(a.rows, 32768, a.heads, 256, 192, 16, 128, 0)
torch.set_float32_matmul_precision("highest")
expected = reference_rows(args, 16, [0, a.rows - 1])
fn = make_umma_launch(args, 16, traced_producer=a.producer)
proton.start(
    a.out,
    backend="instrumentation",
    data="trace",
    mode=Default(
        granularity="warp",
        buffer_type="shared" if a.heads == 16 else "global",
        buffer_size=32768 if a.heads == 16 else 262144,
    ),
)
fn()
torch.cuda.synchronize()
proton.finalize()
check_output(args[-1][[0, a.rows - 1]], expected)
