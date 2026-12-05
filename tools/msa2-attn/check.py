"""GPU oracle stress test: causal tails, permuted pages, padding and all-empty splits."""

import torch

from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference
from profiling.runners.attention.sparse_shared_kv_ping import make_launch as make_ping
from profiling.runners.attention.sparse_shared_kv_pipeline import make_launch as make_pipeline
from profiling.runners.attention.sparse_shared_kv_tilelang import compile_kernel
from profiling.runners.attention.sparse_shared_kv_triton import make_launch
from profiling.runners.attention.sparse_shared_kv_trtllm import make_launch as make_vendor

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
    # Keep the first tile ordinary but set a later selected page's logits high:
    # a thresholded running maximum must fall back and correct old accumulators.
    q[4].fill_(4.0)
    phys = table[req[4].long(), blocks[4, 120].long()].item()
    kv[phys * 16 : (phys + 1) * 16].fill_(3.0)
    expected = torch.stack([reference(args, 16, row) for row in range(9)])
    tilelang = compile_kernel(h, 256, 192, 16, 128)
    native = (
        make_pipeline(args, 16, perpage=True, width=256)
        if h == 16
        else make_ping(args, 16, normal=True)
    )
    for name, launch in [
        ("tilelang", lambda: tilelang(*args)),
        ("triton", make_launch(args, 16)),
        ("sm100_paged_umma", native),
        ("trtllm_selected_pages", make_vendor(args, 16)),
    ]:
        launch()
        check_output(out, expected)
        assert torch.equal(out[0], torch.zeros_like(out[0]))
        assert torch.equal(out[1], expected[1])
        print(f"{name} H={h}: all 9 rows, including causal and empty selections, OK", flush=True)
