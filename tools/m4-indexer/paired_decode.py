"""Cold measurements of both decode boundaries on identical resident byte-packed operands."""

import argparse
import json

import torch
from work import DECODE_TARGETS

from profiling.profilers.timer import Timer
from profiling.runners.attention.block_indexer_native import PreparedIndexer
from profiling.runners.attention.candidate_block_max_tilelang import _call_any_block
from profiling.runners.attention.fused_block_indexer_decode import check, dequant, operands


def benchmark(b, c, indexer_only=False, request_ends=None):
    r = 9
    extent = max(request_ends) if request_ends else c
    data = operands(b, extent, r)
    q, qs, cache, table, ends, out = data
    if request_ends:
        for request, length in enumerate(request_ends):
            ends[request] += length - extent
            table[request, (length // 4 + 63) // 64 :] = -1

    def cold(fn):
        return round(1000 * Timer.cupti(fn, clear_l2_bytes=256 << 20, rep=17), 4)

    times = {}
    for mode in ("split", "cooperative"):
        fused = PreparedIndexer(q, qs, cache, table, ends, out, extent, mode=mode)
        fused()
        recall = check(data, range(b) if request_ends else None)
        times[mode] = cold(fused)
    mode = min(times, key=times.get)
    result = dict(
        batch=b, context=c, recall=recall, fused_us=times[mode], mode=mode, backend_us=times
    )
    if request_ends:
        result["request_ends"] = request_ends
    if indexer_only:
        return result
    import deep_gemm
    from deep_select.interface import topk

    q_fp = q.view(torch.int8).view(b * r, 1, 16, 64)
    q_sf = qs.view(torch.int32).view(b * r, 1, 16)
    kcache = cache.view(-1, 64, 1, 68)
    klen = (ends // 4).view(-1, 1).contiguous()
    row_tables = table.repeat_interleave(r, dim=0)
    indices = torch.arange(b, dtype=torch.int32, device="cuda").repeat_interleave(r)
    weights = torch.randn(
        b * r, 16, device="cuda", generator=torch.Generator(device="cuda").manual_seed(419)
    ).bfloat16()
    valid_lens = klen.flatten()
    offsets = torch.zeros(b * r, dtype=torch.int32, device="cuda")
    out_old = torch.empty_like(out).view(-1, 128)
    max_keys = extent // 4

    def metadata():
        return deep_gemm.get_paged_mqa_logits_metadata(
            klen, 64, deep_gemm.get_num_sms(), indices=indices
        )

    schedule = metadata()

    def logits():
        return deep_gemm.fp8_fp4_paged_mqa_logits(
            (q_fp, q_sf), kcache, weights, klen, row_tables, schedule, 1 << 18, indices=indices
        )[:, :max_keys]

    def blockmax(candidate_logits):
        return _call_any_block(torch, candidate_logits, valid_lens, 4)

    def select(s, v):
        return topk(
            s,
            128,
            False,
            end=v,
            indices_type=torch.int32,
            sorted_index=True,
            output_idx=out_old,
            output_idx_offset=offsets,
            idx_oob_fill_value=-1,
            return_value=False,
        )

    def chain():
        s, v = blockmax(logits())
        return select(s, v)

    scores = logits()
    for req, qr in [(0, 0), (b - 1, r - 1)]:
        pages = cache[table[req].long()]
        keys = dequant(pages[:, :4096].reshape(-1, 64), pages[:, 4096:].reshape(-1, 4))
        j = req * r + qr
        n = int(valid_lens[j])
        want = (
            (dequant(q[req, qr], qs[req, qr]) @ keys[:n].T).relu() * weights[j].float()[:, None]
        ).sum(0)
        x = scores[j, :n].float()
        diff = ((x - want).square().sum() / (1e-20 + x.square().sum() + want.square().sum())).item()
        if diff > 1e-3:
            raise ValueError(f"incumbent weighted logits differ at {j}: {diff}")
    s, v = blockmax(scores)
    chain()
    for j in sorted({0, b * r // 2, b * r - 1}):
        n = int(v[j])
        ids = out_old[j].long()
        if not torch.equal(s[j, ids].sort(descending=True).values, s[j, :n].topk(128).values):
            raise ValueError(f"incumbent selection differs at {j}")
    result.update(
        paired_chain_us=cold(chain),
        previous_logits_us=cold(logits),
        previous_block_max_us=cold(lambda: blockmax(scores)),
        previous_select_us=cold(lambda: select(s, v)),
        shared_schedule_us=cold(metadata),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--indexer-only", action="store_true")
    parser.add_argument("--ragged", action="store_true")
    a = parser.parse_args()
    if a.ragged:
        for mean, lengths in [
            (168000, [100800, 235200]),
            (163000, [81500, 114100, 146700, 195600, 277100]),
            (154000, [61600, 77000, 92400, 107800, 123200, 138600, 169400, 215600, 254100, 300300]),
        ]:
            assert sum(lengths) == len(lengths) * mean
            print(json.dumps(benchmark(len(lengths), mean, a.indexer_only, lengths)), flush=True)
    else:
        for b, c in DECODE_TARGETS[a.shard :: a.shards]:
            print(json.dumps(benchmark(b, c, a.indexer_only)), flush=True)
