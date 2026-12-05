"""Check a registered native prefill implementation against independent FP32 attention."""

import argparse

import torch

from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference


def check(backend, require_native_extreme=False):
    if backend == "sm100_paged_umma":
        from profiling.runners.attention.sparse_shared_kv_mqa_attention import (
            make_umma_launch as build,
        )

        heads = 16
    else:
        from profiling.runners.attention.sparse_shared_kv_fa4 import make_launch as build

        heads = 128

    # Common positive or negative offsets exceeding the FP16 finite range
    # cancel from softmax. Keep the value suffix random so a constant output
    # cannot pass this check.
    for magnitude in (192, 448):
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
            expected = torch.stack(
                [
                    reference(
                        args,
                        16,
                        row,
                        ordered_dot=magnitude == 448 and heads == 128,
                        center_keys=magnitude == 448 and heads == 16,
                    )
                    for row in range(len(q))
                ]
            )
            launch()
            check_output(out, expected)
            assert torch.equal(out[:2], expected[:2])
            if magnitude == 448:
                native = torch.stack([reference(args, 16, row) for row in range(len(q))])
                error = (out.float() - native.float()).norm(dim=-1)
                scale = native.float().norm(dim=-1).clamp_min(1e-30)
                max_error = (error / scale).max().item()
                print(f"{backend} default cuBLAS extreme-fixture error {max_error:.4%}", flush=True)
                if heads == 128 or require_native_extreme:
                    check_output(out, native)
            print(
                f"{backend} signed common logit offset {sign * 4 * magnitude**2} passed", flush=True
            )
        if magnitude == 448:
            q.fill_(448)
            kv.fill_(448)
            expected = torch.stack([reference(args, 16, row) for row in range(len(q))])
            launch()
            check_output(out, expected)
            assert torch.equal(out[:2], expected[:2])
            print(f"{backend} constant maximum E4M3 input passed", flush=True)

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
        expected = torch.stack([reference(args, 16, row) for row in range(len(q))])
        launch = build(args, 16)
        for _ in range(3):
            launch()
            check_output(out, expected)
            assert torch.equal(out[0], expected[0]) and torch.equal(out[1], expected[1])
        print(f"{backend} H{heads} context={context} all rows and heads passed", flush=True)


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
