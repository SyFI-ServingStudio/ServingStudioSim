"""Cold flat-key reads and the B200 calibration from the membound-floor library."""

import os
import sys

import triton
import triton.language as tl

sys.path.insert(0, os.environ.get("MEMBOUND_FLOOR_DIR", "/raid/kanzhu/membound-floor"))
from floor_lookup import floor_lookup as floor_lookup  # noqa: E402


@triton.jit
def read_kernel(X, Out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(X + i, i < n, 0, cache_modifier=".cg")
    tl.store(Out + tl.program_id(0), tl.sum(v, 0))
