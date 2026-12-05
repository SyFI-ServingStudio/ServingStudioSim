"""Time full indexer boundaries on the same MXFP4 cache and causal row ends."""

from __future__ import annotations

import json

import torch
from work import STREAM_DECODE_TARGETS, STREAM_PREFILL_TARGETS

from profiling.profilers.timer import Timer
from profiling.runners.attention.candidate_block_max_tilelang import _call_any_block
from profiling.runners.attention.fused_block_indexer_decode import check, dequant, operands

DECODE = [(b, 9, c) for b, c in STREAM_DECODE_TARGETS]
PREFILL = [(1, r, c) for r, c in STREAM_PREFILL_TARGETS]


def checked_rows(data):
    q, qs, keys, table, ends, out = data
    rows = ends.shape[1]
    if rows <= 9:
        return check(data)
    positions = sorted({0, 1, 7, 8, rows // 3, rows // 2, rows - 2, rows - 1})
    return check(
        (q[:, positions], qs[:, positions], keys, table, ends[:, positions], out[:, positions])
    )


def cold(fn, rep=15):
    return 1000 * Timer.cupti(fn, warmup=2, rep=rep, clear_l2_bytes=256 << 20)


def incumbent(data, context):
    """The three incumbent leaves use the original weighted-ReLU timing proxy."""
    import deep_gemm
    from deep_select.interface import topk

    q, qs, cache, table, ends, out = data
    b, r = ends.shape
    n, keys = b * r, context // 4
    weights = torch.randn(
        (n, 16),
        generator=torch.Generator(device=q.device).manual_seed(419),
        device=q.device,
        dtype=torch.bfloat16,
    )
    q_fp = q.view(torch.int8).reshape(n, 16, 64)
    q_sf = qs.view(torch.int32).reshape(n, 16)
    lengths = (ends.flatten() // 4).contiguous()
    zeros = torch.zeros_like(lengths)
    ids = torch.empty_like(out).view(n, 128)
    if r <= 9:
        index = torch.arange(b, dtype=torch.int32, device=q.device).repeat_interleave(r)
        tab = table.repeat_interleave(r, dim=0)
        paged_lengths = lengths.view(n, 1)
        meta = deep_gemm.get_paged_mqa_logits_metadata(
            paged_lengths, 64, deep_gemm.get_num_sms(), indices=index
        )
        kv = cache.view(-1, 64, 1, 68)

        def logits():
            return deep_gemm.fp8_fp4_paged_mqa_logits(
                (q_fp[:, None], q_sf[:, None]),
                kv,
                weights,
                paged_lengths,
                tab,
                meta,
                1 << 18,
                indices=index,
            )[:, :keys]
    else:
        assert b == 1
        # The incumbent leaf accepts contiguous logical K and scales. Give it the
        # resident layout it expects without charging it for gathering paged cache.
        pages = cache[table[0].long()]
        kv = pages[:, :4096].reshape(-1, 64)[:keys].view(torch.int8).contiguous()
        sf = pages[:, 4096:].reshape(-1, 4)[:keys].view(torch.int32).reshape(-1).contiguous()

        def logits():
            return deep_gemm.fp8_fp4_mqa_logits(
                (q_fp, q_sf), (kv, sf), weights, zeros, lengths, max_seqlen_k=keys
            )

    def reduce(x):
        return _call_any_block(torch, x, lengths, 4)

    def select(x, lens):
        return topk(
            x,
            128,
            False,
            end=lens,
            indices_type=torch.int32,
            sorted_index=True,
            output_idx=ids,
            output_idx_offset=zeros,
            idx_oob_fill_value=-1,
            return_value=False,
        )

    def chain():
        return select(*reduce(logits()))

    x = logits()
    for j in sorted({0, n // 2, n - 1}):
        req, row = divmod(j, r)
        pages = cache[table[req].long()]
        k = dequant(pages[:, :4096].reshape(-1, 64), pages[:, 4096:].reshape(-1, 4))
        valid = int(lengths[j])
        want = (
            (dequant(q[req, row], qs[req, row]) @ k[:valid].T).relu() * weights[j].float()[:, None]
        ).sum(0)
        got = x[j, :valid].float()
        assert (got - want).square().sum() / (
            1e-20 + got.square().sum() + want.square().sum()
        ) < 1e-3
    vals, lens = reduce(x)
    chain()
    for j in sorted({0, n // 2, n - 1}):
        got = vals[j, ids[j].long()].sort(descending=True).values
        assert torch.equal(got, vals[j, : int(lens[j])].topk(128).values)
    return dict(
        chain_us=cold(chain),
        logits_us=cold(logits),
        block_max_us=cold(lambda: reduce(x)),
        topk_us=cold(lambda: select(vals, lens)),
    )


if __name__ == "__main__":
    import argparse

    from profiling.runners.attention.block_indexer_stream import PreparedStreamIndexer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["decode", "prefill"], required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    cases = DECODE if args.phase == "decode" else PREFILL
    for b, r, c in cases[args.shard :: args.shards]:
        data = operands(b, c, r)
        run = PreparedStreamIndexer(*data, c)
        run()
        recall = checked_rows(data)
        new = cold(run)
        result = incumbent(data, c)
        print(
            json.dumps(
                dict(batch=b, rows=r, context=c, fused_us=new, fp32_recall=recall, **result)
            ),
            flush=True,
        )
