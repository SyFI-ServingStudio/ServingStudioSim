"""Check a registered native prefill implementation against independent FP32 attention."""

import argparse
import csv
import sys

import torch

from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_oracle import check_output as qualify
from profiling.runners.attention.sparse_shared_kv_oracle import reference_rows


def check(backend):
    torch.set_float32_matmul_precision("highest")
    if backend == "sm100_paged_umma":
        from profiling.runners.attention.sparse_shared_kv_mqa_attention import (
            make_umma_launch as build,
        )

        heads = 16
    else:
        from profiling.runners.attention.sparse_shared_kv_fa4 import make_launch as build

        heads = 128

    writer = None

    def both(case, args):
        nonlocal writer
        expected = reference_rows(args, 16)
        output = args[-1]
        metrics = qualify(output, expected)
        legacy = expected.exact.bfloat16()
        error = (output.float() - legacy.float()).norm(dim=-1)
        scale = legacy.float().norm(dim=-1)
        row = dict(
            case=case,
            max_unconditional_l2=float((error / scale.clamp_min(1e-30)).max()),
            **metrics,
        )
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row)
            writer.writeheader()
        writer.writerow(row)
        return legacy

    # Include odd tile counts, a partial tile, multiple request tables, and an
    # initially empty tile followed by a valid one. Reduce errors per head.
    for context in (1, 33, 129, 257, 2049, 16385, 133120):
        args = make_inputs(12, context, heads, 256, 192, 16, 128, 3)
        q, kv, ids, table, req, pos, out = args
        ids[0].fill_(-1)
        ids[1].fill_(-1)
        ids[1, -1] = 0
        pos[1] = 0
        ids[2, ::2] = -1
        ids[3, :-1] = -1
        if context >= 2049:
            # A late maximum affects only half of the heads. Then force another
            # correction several rotations later while an adjacent row uses a
            # different page table. Neither the order nor the scale is assumed.
            q[4, ::2].fill_(8)
            q[4, 1::2].fill_(-8)
            for col, value in ((35, 2), (100, 5)):
                physical = int(table[req[4], ids[4, col]])
                kv[physical * 16 : (physical + 1) * 16].fill_(value)
            ids[5].fill_(-1)
            ids[5, -2:] = torch.tensor([0, 1], device=q.device)
            pos[5] = 18
            # A positive page ID can still identify a wholly future tile.
            ids[7].fill_(-1)
            ids[7, 0] = 1
            pos[7] = 0
            q[6:].copy_((q[6:].float() * 16).to(q.dtype))
        launch = build(args, 16)
        for rep in range(3):
            launch()
            expected = both(f"context/{context}/{rep}", args)
            assert torch.equal(out[0], expected[0]) and torch.equal(out[1], expected[1])
        print(f"{backend} H{heads} context={context} all rows and heads passed", flush=True)

    # Multiplicity matters even when both slots point at the causal tail.
    args = make_inputs(4, 128, heads, 256, 192, 16, 8, 0)
    q, kv, ids, table, _, pos, out = args
    q.zero_()
    kv.fill_(8)
    ids.fill_(-1)
    ids[:, :2] = 2
    table[0] = torch.arange(table.shape[1], device=q.device)
    kv[32:48].fill_(1)
    pos.fill_(32)
    build(args, 16)()
    expected = both("duplicate-causal-tail", args)
    assert torch.equal(out, expected) and bool((out == 1).all())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["sm100_paged_umma", "fa4_paged_prefill"])
    options = parser.parse_args()
    check(options.backend)
