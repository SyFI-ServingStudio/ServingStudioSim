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


def check_split_cancellation(rows, heads, group, make_launch):
    """Small differences between positive and negative partials must survive merging."""
    from batched import full_reference

    args = make_inputs(rows, 8193, heads, 256, 192, 16, 128, group)
    q, kv, blocks, tables, _, positions, out = args
    page = torch.arange(128, device=q.device)
    offset = torch.arange(16, device=q.device)
    blocks[:] = page
    positions.fill_(2047)
    q.zero_()
    q[:, :, 0].fill_(1)
    tokens = tables[:, :128, None].long() * 16 + offset
    odd = offset % 2 == 1
    # Both halves have the same partition function. Reverse which token has
    # the larger magnitude, so their weighted means differ by less than a BF16 ULP.
    positive = torch.where(odd, 1.125, 1.0)
    negative = torch.where(odd, -1.0, -1.125)
    values = torch.zeros((128, 16, 256), device=q.device)
    values[:, :, 64:] = torch.where((page < 64)[:, None], positive, negative)[:, :, None]
    launch = make_launch(args, 16)
    for delta in (2.0, 1.0, 0.5, 0.25, 0.125, 0.0625):
        values[:, :, 0] = torch.where(odd, delta, 0.0)
        kv.view(torch.uint8)[tokens] = values.to(kv.dtype).view(torch.uint8)
        expected = full_reference(args, 16)
        out.fill_(float("nan"))
        launch()
        check_output(out, expected)
        print(
            f"OK split cancellation H={heads} rows={rows} group={group} delta={delta:g} "
            f"expected={expected[0, 0, 0].item():g} got={out[0, 0, 0].item():g}",
            flush=True,
        )


def check_tile_cancellation(rows, heads, group, make_launch):
    """Check both probability planes inside a tile, including exact zero residuals."""
    from batched import full_reference

    args = make_inputs(rows, 8193, heads, 256, 192, 16, 128, group)
    q, kv, blocks, tables, _, positions, out = args
    pages = torch.arange(128, device=q.device)
    offsets = torch.arange(16, device=q.device)
    tokens = tables[:, pages].long().flatten()[:, None] * 16 + offsets
    blocks[:] = pages
    positions.fill_(2047)
    q.zero_()
    kv.fill_(1)
    launch = make_launch(args, 16)
    out.fill_(float("nan"))
    launch()
    assert torch.equal(out, torch.ones_like(out))
    q[:, :, 0].fill_(1)
    odd = offsets % 2 == 1
    values = torch.zeros((16, 256), device=q.device)
    values[:, 64:] = torch.where(odd, 1.0, -1.0)[:, None]
    for gap in (1.0, 0.5, 0.25, 0.125, 0.0625):
        # The reference in each output channel is tanh(gap / 32).
        values[:, 0] = torch.where(odd, gap, 0.0)
        kv.view(torch.uint8)[tokens] = values.to(kv.dtype).view(torch.uint8)
        out.fill_(float("nan"))
        launch()
        check_output(out, full_reference(args, 16))
    print(f"OK tile cancellation H={heads} rows={rows} group={group}", flush=True)


def check_small_score_cancellation(rows, heads, make_launch):
    """Use the canonical per-row FP32 GEMM order near a zero signed numerator."""
    args = make_inputs(rows, 8193, heads, 256, 192, 16, 128, 9)
    q, kv, ids, tables, _, pos, out = args
    page = torch.arange(128, device=q.device)
    token = torch.arange(16, device=q.device)
    physical = tables[:, :128].long().flatten()[:, None] * 16 + token
    ids[:] = page
    pos.fill_(2047)
    q.zero_()
    launch = make_launch(args, 16)
    for cross_split in (False, True):
        positive = (
            (page[:, None] < 64).expand(128, 16)
            if cross_split
            else (token % 2 == 1).expand(128, 16)
        )
        values = torch.zeros((128, 16, 256), device=q.device)
        values[:, :, 64:] = torch.where(positive, 1.0, -1.0)[:, :, None]
        values[:, :, 0] = torch.where(positive, 2.0**-9, 0.0)
        for amp in (0.5, 2.0**-5, 2.0**-9):
            q[:, :, 0].fill_(amp)
            for distractor, padding in ((False, False), (True, False), (False, True)):
                ids[:] = page
                if padding:
                    ids[:, 1::2] = -1
                raw = values.clone()
                if distractor:
                    raw[0].zero_()
                    raw[0, :, 0] = -48
                kv.view(torch.uint8)[physical] = (
                    raw.repeat(len(tables), 1, 1).to(kv.dtype).view(torch.uint8)
                )
                out.fill_(float("nan"))
                launch()
                expected = torch.stack([reference(args, 16, row) for row in range(rows)])
                try:
                    check_output(out, expected)
                except AssertionError as error:
                    raise AssertionError(
                        f"H{heads}, rows={rows}, amplitude={amp}, cross_split={cross_split}, "
                        f"distractor={distractor}, padded={padding}, first component {out[0, 0, 0].item()} "
                        f"against {expected[0, 0, 0].item()}"
                    ) from error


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
    supported_heads = (128,) if cfg.backend == "gluon_paged_tcgen05" else (16, 128)
    if any(h not in supported_heads for h in cfg.signed_heads or ()):
        p.error(f"{cfg.backend} supports head counts {supported_heads}")
    for h in supported_heads:
        for s in [(1, 2065, 1), (9, 32771, 9), (48, 2051, 9), (150, 8195, 1)]:
            check(s[0], s[1], h, s[2], make_launch=make_launch)
    for h in cfg.signed_heads or ():
        check_small_score_cancellation(9, h, make_launch)
        for rows, group in ((9, 9), (36, 3), (72, 8), (159, 9)):
            check_signed(rows, h, group, make_launch)
            check_split_cancellation(rows, h, group, make_launch)
            check_tile_cancellation(rows, h, group, make_launch)
