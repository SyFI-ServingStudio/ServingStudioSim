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


def check_signed(rows, heads, group, make_launch):
    """Signed, nearly cancelling values shared by several different queries."""
    args = make_inputs(rows, 8193, heads, 256, 192, 16, 128, group)
    q, kv, ids, tables, requests, pos, out = args
    original = ids.clone()
    ids[3] = torch.arange(128, device=q.device)
    ids[4] = ids[3]
    ids[4, :64] = -1
    ids[5] = ids[3]
    ids[5, 1:-1] = -1
    pages = tables[requests[3], ids[3].long()].long()
    tokens = pages[:, None] * 16 + torch.arange(16, device=q.device)
    step = torch.arange(128, device=q.device) // 4
    values = (1 + step // 2) * torch.where(step % 2 == 0, 1, -1)
    kv.view(torch.uint8)[tokens] = (
        values[:, None, None].expand(128, 16, 256).to(kv.dtype).contiguous().view(torch.uint8)
    )
    signs = torch.where(torch.arange(heads, device=q.device) % 2 == 0, 1, -1)
    q[3:6].copy_(signs[None, :, None].expand_as(q[3:6]).to(q.dtype))
    ids[::7] = -1
    ids[1] = -1
    ids[1, -1] = 1
    pos[1] = 16
    ids[2, ::2] = -1
    pos[2] = 4051
    launch = make_launch(args, 16)
    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for name, selected in (
        ("signed", ids.clone()),
        ("new selections", original),
        ("empty", torch.full_like(ids, -1)),
    ):
        ids.copy_(selected)
        out.fill_(float("nan"))
        graph.replay()
        expected = torch.stack([reference(args, 16, row) for row in range(rows)])
        check_output(out, expected)
        if name == "signed":
            assert torch.equal(out[:2], expected[:2])
        error = (out.float() - expected.float()).norm(dim=-1)
        norm = expected.float().norm(dim=-1)
        worst = (error / norm.clamp_min(1e-30)).max().item()
        print(
            f"OK signed H={heads} rows={rows} group={group} {name}: worst {worst:.5f}", flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--backend",
        choices=["split_decode", "cute_paged_decode", "gluon_paged_tcgen05"],
        default="split_decode",
    )
    p.add_argument("--signed-heads", type=int, choices=[16, 128], nargs="+")
    cfg = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    if cfg.backend == "cute_paged_decode":
        from profiling.runners.attention.sparse_shared_kv_cute_decode import make_launch
    elif cfg.backend == "gluon_paged_tcgen05":
        from profiling.runners.attention.sparse_shared_kv_explorer_gluon import make_launch
    else:
        make_launch = default_launch
    for h in (16, 128):
        for s in [(1, 2065, 1), (9, 32771, 9), (48, 2051, 9), (150, 8195, 1)]:
            check(s[0], s[1], h, s[2], make_launch=make_launch)
    for h in cfg.signed_heads or ():
        for rows, group in ((9, 9), (36, 3), (72, 8), (159, 9)):
            check_signed(rows, h, group, make_launch)
