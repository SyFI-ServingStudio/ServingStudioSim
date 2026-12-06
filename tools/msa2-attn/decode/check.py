"""Check each selected path and all rows against the shared independent FP32 oracle."""

import argparse

import torch
from check_unit_normal import check_unit_normal

from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_oracle import check_output, reference_rows


def compare(assess, case, actual, expected, *, require_signal=False):
    if assess is not None:
        return assess(case, actual, expected, require_signal=require_signal)
    return check_output(actual, expected, require_signal=require_signal)


def check(
    rows,
    context,
    heads,
    group,
    make_launch=None,
    *,
    assess=None,
    late_query=2.0,
    late_key=96.0,
    exact_singletons=True,
):
    if make_launch is None:
        from profiling.runners.attention.sparse_shared_kv_decode import make_launch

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
            q[-1].fill_(late_query)
            phys = int(table[int(req[-1]), 1])
            kv[phys * 16].fill_(late_key)
        if mode == "empty":
            blocks.fill_(-1)
        expect = reference_rows(args, 16)
        o.fill_(float("nan"))
        launch()
        compare(assess, mode, o, expect, require_signal=mode == "normal")
        if mode == "empty":
            assert not o.count_nonzero().item()
        if exact_singletons and mode in ("ragged", "outlier"):
            assert torch.equal(o[-1], expect.exact[-1])
        print(f"OK H={heads} rows={rows} group={group} context={context} {mode}", flush=True)


def check_signed(
    rows, heads, group, make_launch, *, assess=None, near_unit=False, exact_singletons=True
):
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
    magnitude = (0.875 + (step // 2 % 3) * 0.125) if near_unit else (1 + step // 2)
    values = magnitude * torch.where(step % 2 == 0, 1, -1)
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
        expected = reference_rows(args, 16)
        compare(assess, name, out, expected)
        if exact_singletons and name == "signed":
            assert torch.equal(out[:2], expected.exact[:2])
        error = (out.float() - expected.exact).norm(dim=-1)
        norm = expected.exact.norm(dim=-1)
        worst = (error / norm.clamp_min(1e-30)).max().item()
        print(
            f"OK signed H={heads} rows={rows} group={group} {name}: worst {worst:.5f}", flush=True
        )


def check_split_cancellation(rows, heads, group, make_launch, *, assess=None):
    """Small differences between positive and negative partials must survive merging."""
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
        expected = reference_rows(args, 16)
        out.fill_(float("nan"))
        launch()
        compare(assess, f"split_delta_{delta}", out, expected)
        print(
            f"OK split cancellation H={heads} rows={rows} group={group} delta={delta:g} "
            f"expected={expected.exact[0, 0, 0].item():g} got={out[0, 0, 0].item():g}",
            flush=True,
        )


def check_tile_cancellation(rows, heads, group, make_launch, *, assess=None, exact_unit=True):
    """Check both probability planes inside a tile, including exact zero residuals."""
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
    compare(assess, "unit-values", out, reference_rows(args, 16))
    if exact_unit:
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
        compare(assess, f"tile_gap_{gap}", out, reference_rows(args, 16))
    print(f"OK tile cancellation H={heads} rows={rows} group={group}", flush=True)


def check_duplicate_tail(heads, make_launch, *, assess=None):
    """Two selected copies of the first visible token of logical page one."""
    args = make_inputs(1, 2048, heads, 256, 192, 16, 128, 0)
    q, kv, blocks, tables, _, pos, out = args
    q.zero_()
    kv.fill_(8)
    tables[0] = torch.arange(128, device=q.device)
    tables[0, 1] = 2
    tables[0, 2] = 1
    kv[32:48].fill_(1)
    blocks.fill_(-1)
    pos.fill_(16)
    launch = make_launch(args, 16)
    for count in (1, 2):
        blocks[0, :count] = 1
        out.fill_(float("nan"))
        launch()
        compare(assess, f"count={count}", out, reference_rows(args, 16))


def check_selection(rows, heads, make_launch, *, assess=None):
    """Fingerprint request, physical page, token and channel across graph replays."""
    args = make_inputs(rows, 2051, heads, 256, 192, 16, 128, 3)
    q, kv, blocks, tables, req, positions, out = args
    device = q.device
    q.zero_()
    blocks.fill_(-1)
    blocks[:, :3] = torch.tensor([1, 0, 1], device=device)
    # Page 1 occurs twice and is fully valid. Page 2 contributes one or
    # several tokens. Poison unused pages and the causal tail distinctly.
    blocks[:, -1] = 2
    positions.copy_(32 + torch.arange(rows, device=device) % 16)
    positions[::7] = 0
    blocks[1::7].fill_(-1)
    kv.fill_(64.0)
    offsets = torch.arange(16, device=device)
    channel = torch.arange(192, device=device)
    for page in range(3):
        physical = tables[:, page].long()[:, None] * 16 + offsets
        request = torch.arange(len(tables), device=device)[:, None, None]
        value = ((request * 5 + page * 7 + offsets[None, :, None] + channel) % 17 - 8).float()
        if page == 2:
            value[:, 1:] += 48
        data = torch.zeros((*physical.shape, 256), device=device)
        data[:, :, 64:] = value
        kv.view(torch.uint8)[physical] = data.to(kv.dtype).view(torch.uint8)
    launch = make_launch(args, 16)
    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for case in ("initial", "new-map"):
        if case == "new-map":
            req.copy_(req.flip(0))
            tables.copy_(tables.roll(1, dims=1))
            blocks[:, 0] = 0
            positions[::4] = 3
        out.fill_(float("nan"))
        graph.replay()
        compare(assess, case, out, reference_rows(args, 16))


def check_small_score_cancellation(rows, heads, make_launch, *, assess=None):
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
                expected = reference_rows(args, 16)
                try:
                    case = (
                        f"amp={amp}/grouped={cross_split}/distractor={distractor}/padded={padding}"
                    )
                    stats = compare(assess, case, out, expected)
                    print(
                        f"cancellation H={heads} rows={rows} amp={amp} grouped={cross_split} "
                        f"distractor={distractor} padded={padding} {stats}",
                        flush=True,
                    )
                except AssertionError as error:
                    raise AssertionError(
                        f"H{heads}, rows={rows}, amplitude={amp}, cross_split={cross_split}, "
                        f"distractor={distractor}, padded={padding}, "
                        f"first component {out[0, 0, 0].item()} "
                        f"against {expected.exact[0, 0, 0].item()}"
                    ) from error


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--backend",
        choices=["triton", "split_decode", "cute_paged_decode", "gluon_paged_tcgen05"],
        default="split_decode",
    )
    p.add_argument("--signed-heads", type=int, choices=[16, 128], nargs="+")
    cfg = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    if cfg.backend == "cute_paged_decode":
        from profiling.runners.attention.sparse_shared_kv_cute_decode import make_launch
    elif cfg.backend == "gluon_paged_tcgen05":
        from profiling.runners.attention.sparse_shared_kv_explorer_gluon import make_launch
    elif cfg.backend == "triton":
        from profiling.runners.attention.sparse_shared_kv_triton import make_launch
    else:
        from profiling.runners.attention.sparse_shared_kv_decode import make_launch
    supported_heads = (16, 128)
    if any(h not in supported_heads for h in cfg.signed_heads or ()):
        p.error(f"{cfg.backend} supports head counts {supported_heads}")
    for h in supported_heads:
        for s in [(1, 2065, 1), (9, 32771, 9), (48, 2051, 9), (150, 8195, 1)]:
            check(s[0], s[1], h, s[2], make_launch=make_launch)
    for h in cfg.signed_heads or ():
        for rows in (9, 36, 72, 243):
            check_unit_normal(rows, h, make_launch)
        check_duplicate_tail(h, make_launch)
        check_selection(150, h, make_launch)
        check_small_score_cancellation(9, h, make_launch)
        for rows, group in ((9, 9), (36, 3), (72, 8), (159, 9)):
            check_signed(rows, h, group, make_launch)
            check_split_cancellation(rows, h, group, make_launch)
            check_tile_cancellation(rows, h, group, make_launch)
