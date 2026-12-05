"""Check a registered native prefill implementation against independent FP32 attention."""

import argparse
import csv
import sys

import torch

from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference
from profiling.runners.attention.sparse_shared_kv_oracle import check_output as qualify
from profiling.runners.attention.sparse_shared_kv_oracle import evaluate, reference_rows


def check(backend, require_native_extreme=False):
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

    def both(case, args, mode="default", *, blocking=True):
        nonlocal writer
        expected = reference_rows(args, 16, score_mode=mode)
        output = args[-1]
        metrics = (qualify if blocking else evaluate)(output, expected)
        legacy = expected.exact.bfloat16()
        error = (output.float() - legacy.float()).norm(dim=-1)
        scale = legacy.float().norm(dim=-1)
        row = dict(
            case=case,
            mode=mode,
            blocking=blocking,
            max_unconditional_l2=float((error / scale.clamp_min(1e-30)).max()),
            **metrics,
        )
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row)
            writer.writeheader()
        writer.writerow(row)
        return legacy

    # Common positive or negative offsets exceeding the FP16 finite range
    # cancel from softmax. Keep the value suffix random so a constant output
    # cannot pass this check.
    for magnitude in (8, 192, 448):
        args = make_inputs(9, 32768, heads, 256, 192, 16, 128, 9)
        q, kv, ids, table, req, pos, out = args
        ids[0].fill_(-1)
        ids[1].fill_(-1)
        ids[1, 126] = 1
        pos[1] = 16
        ids[2, ::3] = -1
        ids[3, 1::3] = -1
        launch = build(args, 16)
        for sign in (1, -1):
            q[:, :, :64].fill_(sign * magnitude)
            kv[:, :64].fill_(magnitude)
            launch()
            mode = "default" if magnitude < 448 else ("centered" if heads == 16 else "ordered")
            expected = both(f"offset/{sign * magnitude}", args, mode, blocking=magnitude <= 8)
            if magnitude <= 8:
                assert torch.equal(out[:2], expected[:2])
            if magnitude == 448:
                native = torch.stack([reference(args, 16, row) for row in range(len(q))])
                error = (out.float() - native.float()).norm(dim=-1)
                scale = native.float().norm(dim=-1).clamp_min(1e-30)
                max_error = (error / scale).max().item()
                print(f"{backend} default cuBLAS extreme-fixture error {max_error:.4%}", flush=True)
                if require_native_extreme:
                    check_output(out, native)
            print(
                f"{backend} signed common logit offset {sign * 4 * magnitude**2} measured",
                flush=True,
            )
        if magnitude == 448:
            q.fill_(448)
            kv.fill_(448)
            launch()
            both("constant-max", args, blocking=False)
            print(f"{backend} constant maximum E4M3 input measured", flush=True)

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

    # With two keys, the 192 products of 1/4 sum to 48 in the centered
    # dot. An ordered FP32 sum rounds each away after the common prefix.
    q.fill_(1)
    q[:, :, :64].fill_(448)
    kv.zero_()
    kv[:, :64].fill_(448)
    kv[1, 64:].fill_(0.25)
    ids.fill_(-1)
    ids[:, -1] = 0
    pos.fill_(1)
    build(args, 16)()
    both("two-token-common-offset", args, "centered" if heads == 16 else "ordered", blocking=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["sm100_paged_umma", "fa4_paged_prefill"])
    parser.add_argument(
        "--require-native-extreme",
        action="store_true",
        help="Also enforce the native cuBLAS oracle on the extreme offset fixture.",
    )
    options = parser.parse_args()
    check(options.backend, options.require_native_extreme)
