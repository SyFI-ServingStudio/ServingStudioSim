"""Deterministic ID, graph, and block-score checks for the paged MXFP4 indexer."""

import argparse
import json

import torch
from rounding import quant
from validate_decode import reference_cases, validate

from profiling.runners.attention.block_indexer_stream import PreparedStreamIndexer
from profiling.runners.attention.fused_block_indexer_decode import (
    _select_reference,
    check,
    dequant,
    operands,
)


def precision(context, rows):
    """Check the score gate before mandatory blocks get reserved ranks."""
    torch.set_float32_matmul_precision("highest")
    data = operands(1, context, rows)
    q, qs, cache, table, ends, ids = data
    gen = torch.Generator(device=q.device).manual_seed(917)

    def normalized(shape):
        x = torch.randn(shape, device=q.device, generator=gen)
        return x * x.square().mean(-1, keepdim=True).rsqrt()

    xq = normalized((1, rows, 16, 128))
    xk = normalized((table.shape[1] * 64, 128))
    q[:], qs[:] = quant(xq)
    packed, scales = quant(xk)
    cache[table[0].long()] = torch.cat((packed.reshape(-1, 4096), scales.reshape(-1, 256)), -1)
    run = PreparedStreamIndexer(
        *data,
        context,
    )
    run()
    positions = sorted({0, 1, min(8, rows - 1), rows // 2, rows - 1})
    recall = check(data, row_indices=positions)
    keys = dequant(packed, scales)
    total_error = total_ref = original_error = original_ref = 0
    max_gate = raw_count = common_ids = total_ids = 0
    for row in positions:
        end = int(ends[0, row])
        n = (end + 15) // 16
        complete_keys = end // 4
        rank = run._ranks[0, row].view(torch.uint16).flatten()[:n].long()
        bits = rank ^ torch.where(rank & 0x8000 != 0, 0x8000, 0xFFFF)
        actual = bits.short().view(torch.float16).float()[1:-1]

        def scores(query, key):
            out = torch.full((n * 4,), -torch.inf, device=q.device)
            out[:complete_keys] = (query @ key[:complete_keys].T).amax(0)
            return out.reshape(n, 4).amax(1) * (128**-0.5)

        query = dequant(q[0, row], qs[0, row])
        ref = scores(query, keys)[1:-1]
        scale = scores(query.abs(), keys.abs())[1:-1]
        diff = actual - ref
        assert torch.equal(actual, ref.half().float())
        gate = (diff.abs() / (1 / 64 + (5 / 64) * scale)).amax().item()
        max_gate = max(max_gate, gate)
        total_error += diff.square().sum().item()
        total_ref += ref.square().sum().item()
        raw = scores(xq[0, row], xk)
        expected = _select_reference(raw)
        common_ids += int(torch.isin(ids[0, row], expected).sum())
        total_ids += expected.numel()
        original_error += (actual - raw[1:-1]).square().sum().item()
        original_ref += raw[1:-1].square().sum().item()
        raw_count += actual.numel()
    relative_l2 = (total_error / total_ref) ** 0.5
    assert max_gate <= 1 and relative_l2 <= 0.06
    return dict(
        context=context,
        rows=rows,
        tested_rows=positions,
        valid_natural_scores=raw_count,
        exact_half_scores=True,
        fp32_score_id_recall=recall,
        gate_ratio=max_gate,
        relative_l2=relative_l2,
        original_fp32_id_recall=common_ids / total_ids,
        original_fp32_score_relative_l2=(original_error / original_ref) ** 0.5,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", action="store_true")
    parser.add_argument("--precision", action="store_true")
    args = parser.parse_args()
    if args.cases:
        # Exercise the same twenty adversarial and structural inputs as round 1,
        # for both geometries of the new persistent grid.
        def prepared(*xs, mode):
            v = {"split": 1, "cooperative": 2}[mode]
            return PreparedStreamIndexer(*xs, variant=v)

        for b, c, r, pattern in reference_cases():
            for mode in ("split", "cooperative"):
                result = validate(
                    b,
                    c,
                    r,
                    pattern,
                    mode,
                    graph=pattern in ("ragged", "multiwave") or r == 5,
                    factory=prepared,
                )
                result["variant"] = {"split": 1, "cooperative": 2}[mode]
                result.pop("mode")
                result.pop("launches")
                print(json.dumps(result), flush=True)
    if args.precision:
        for context, rows in [(104000, 9), (94000, 2048), (166000, 8192)]:
            print(json.dumps(precision(context, rows)), flush=True)
