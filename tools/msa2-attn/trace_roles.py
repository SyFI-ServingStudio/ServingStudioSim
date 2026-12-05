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

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--heads", type=int, default=128)
p.add_argument("--rows", type=int, default=4)
a = p.parse_args()
args = make_inputs(a.rows, 32768, a.heads, 256, 192, 16, 128, 0)
fn = make_umma_launch(args, 16)
proton.start(
    a.out,
    backend="instrumentation",
    data="trace",
    mode=Default(granularity="warp", buffer_type="global", buffer_size=262144),
)
fn()
torch.cuda.synchronize()
proton.finalize()
