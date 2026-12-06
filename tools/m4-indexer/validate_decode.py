"""Check selected IDs, ragged pages, precision and CUDA graph replay on a reserved GPU."""

from __future__ import annotations

import argparse
import json

import torch

from profiling.runners.attention.block_indexer_native import PreparedIndexer
from profiling.runners.attention.fused_block_indexer_decode import check, operands


def validate(
    batch: int, context: int, rows: int, pattern: str, mode: str, graph: bool, factory=None
):
    data = operands(batch, context, rows)
    q, qs, cache, table, ends, out = data
    if pattern == "ragged":
        for b in range(batch - 1):
            last = max(rows, context // (b + 2)) if b else rows
            ends[b] = torch.arange(1 - rows, 1, device=q.device) + last
            table[b, (last + 255) // 256 :] = -1
    if pattern in ("ties", "overflow", "positive_overflow"):
        q.fill_(0x22)
        qs.fill_(127)
        cache[:, :4096].fill_(0xAA)
        cache[:, 4096:].fill_(140 if "overflow" in pattern else 127)
        if "overflow" in pattern:
            qs.fill_(140)
        if pattern == "positive_overflow":
            cache[:, :4096].fill_(0x22)
    if pattern == "wide_scales":
        g = torch.Generator(device=q.device).manual_seed(3)
        qs.random_(119, 136, generator=g)
        cache[:, 4096:].random_(119, 136, generator=g)
    if pattern == "concentrated":
        # Put the highest natural scores in one page and the very last full tiles.
        q.fill_(0x22)
        qs.fill_(127)
        cache[:, :4096].fill_(0xAA)
        cache[:, 4096:].fill_(127)
        cache[table[:, -8:].long().flatten(), :4096] = 0x77
    run = (factory or PreparedIndexer)(q, qs, cache, table, ends, out, context, mode=mode)
    run()
    recall = check(data, range(batch))
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        q.zero_()
        out.fill_(-123)
        g.replay()
        check(data, range(batch))
    return dict(
        batch=batch,
        context=context,
        rows=rows,
        pattern=pattern,
        mode=mode,
        launches=1 if context <= 2048 or (factory is None and run.plan.mode == 1) else 2,
        fp32_score_recall=recall,
        graph=graph,
    )


def reference_cases():
    return [
        (2, 1, 9, "ties"),
        (3, 2048, 9, "ragged"),
        (3, 2049, 9, "ragged"),
        (2, 65537, 9, "ties"),
        (2, 262146, 9, "overflow"),
        (3, 185003, 9, "concentrated"),
        (3, 104003, 9, "wide_scales"),
        (2, 262147, 9, "positive_overflow"),
        (301, 2063, 9, "multiwave"),
        (1, 1048576, 1, "ties"),
        (1, 1048575, 9, "random"),
        *((2, 65531 + n, n, "random") for n in range(1, 10)),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    cases = reference_cases()
    if args.compact:
        cases = cases[:4] + [cases[-1]]
    for b, c, n, pattern in cases:
        for mode in ("split", "cooperative"):
            print(
                json.dumps(
                    validate(
                        b, c, n, pattern, mode, graph=pattern in ("ragged", "multiwave") or n == 5
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
