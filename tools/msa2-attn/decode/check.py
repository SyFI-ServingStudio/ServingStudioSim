"""Check each selected path and all rows against the shared independent FP32 oracle."""

import argparse

import torch

from profiling.runners.attention.sparse_shared_kv_decode import make_launch as default_launch
from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference


def check(rows, context, heads, group, make_launch=default_launch):
    args = make_inputs(rows, context, heads, 256, 192, 16, 128, group)
    q, kv, blocks, table, req, pos, o = args
    launch = make_launch(args, 16)
    for mode in ("normal", "ragged", "outlier", "empty"):
        if mode == "ragged":
            # Equal visible lengths in a synthetic group must not imply equal masks.
            blocks[::3, ::2] = -1
            pos[::4] = 16
            blocks[::4, 0] = 1
            blocks[-1].fill_(-1)
            blocks[-1, -1] = 0
            pos[-1] = 0
        if mode == "outlier":
            # Large max increase after the first tile forces the rare PV rescale branch.
            blocks[-1, :].fill_(-1)
            blocks[-1, 0] = 0
            blocks[-1, -1] = 1
            pos[-1] = 16
            q[-1].fill_(2)
            phys = int(table[int(req[-1]), 1])
            kv[phys * 16].fill_(96.0)
        if mode == "empty":
            blocks.fill_(-1)
        expect = torch.stack([reference(args, 16, row) for row in range(rows)])
        o.fill_(float("nan"))
        launch()
        check_output(o, expect)
        if mode == "empty":
            assert not o.count_nonzero().item()
        if mode in ("ragged", "outlier"):
            assert torch.equal(o[-1], expect[-1])
        print(f"OK H={heads} rows={rows} group={group} context={context} {mode}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--backend", choices=["split_decode", "cute_paged_decode"], default="split_decode"
    )
    cfg = p.parse_args()
    if cfg.backend == "cute_paged_decode":
        from profiling.runners.attention.sparse_shared_kv_cute_decode import make_launch
    else:
        make_launch = default_launch
    for h in (16, 128):
        for s in [(1, 2065, 1), (9, 32771, 9), (48, 2051, 9), (150, 8195, 1)]:
            check(s[0], s[1], h, s[2], make_launch=make_launch)
