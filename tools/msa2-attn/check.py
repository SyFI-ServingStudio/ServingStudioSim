"""GPU oracle stress test: causal tails, permuted pages, padding and all-empty splits."""

import torch

from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference
from profiling.runners.attention.sparse_shared_kv_tilelang import compile_kernel
from profiling.runners.attention.sparse_shared_kv_triton import make_launch

for h in (16, 128):
    args = make_inputs(9, 16385, h, 256, 192, 16, 128, 9)
    q, kv, blocks, table, req, pos, out = args
    # The sole valid token on row 1 is in a remote physical page, at the start
    # of its logical block; a negative sentinel is *not* an index into the cache.
    blocks[0].fill_(-1)
    blocks[1].fill_(-1)
    blocks[1, 127] = 3
    pos[1] = 3 * 16
    pos[2] = 21
    blocks[2, 0] = 0
    blocks[2, 1] = 1  # includes many future pages
    blocks[3, ::2] = -1
    expected = torch.stack([reference(args, 16, row) for row in range(9)])
    tilelang = compile_kernel(h, 256, 192, 16, 128)
    for name, launch in [("tilelang", lambda: tilelang(*args)), ("triton", make_launch(args, 16))]:
        launch()
        check_output(out, expected)
        assert torch.equal(out[0], torch.zeros_like(out[0]))
        assert torch.equal(out[1], expected[1])
        print(f"{name} H={h}: all 9 rows, including causal and empty selections, OK", flush=True)
