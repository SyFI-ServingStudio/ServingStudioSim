"""Cold-L2 floor, ablations, and warp timelines of the persistent indexer."""

import argparse
import gzip
import json
from pathlib import Path

import torch
from floors import floor_lookup, read_kernel
from paired_stream import checked_rows, cold

from profiling.profilers.timer import Timer
from profiling.runners.attention.block_indexer_stream import PreparedStreamIndexer
from profiling.runners.attention.fused_block_indexer_decode import operands


def flat_read(byte_count, device):
    words = (byte_count + 3) // 4
    src = torch.ones(words, dtype=torch.int32, device=device)
    timings = []
    for tile in (256, 1024, 4096):
        grid = (words + tile - 1) // tile
        sums = torch.empty(grid, device=device, dtype=torch.int32)

        def read():
            read_kernel[(grid,)](src, sums, words, tile)

        read()
        assert sums.sum().item() == words
        timings.append(cold(read, 9))
    return min(timings)


def surface(read, write):
    # The calibration surface has a finite measured domain.
    try:
        return floor_lookup(read, write)
    except ValueError:
        return None


def mma_calibration():
    from profiling.runners.attention.block_indexer_native import PreparedIndexer

    b, r, c = 10, 9, 154000
    data = operands(b, c, r)
    run = PreparedIndexer(*data, c, mode="split", diagnostics=True)
    us64 = cold(lambda: run(stage=7))
    us128 = cold(lambda: run(stage=8))
    tiles = b * ((c + 511) // 512)
    additional_flops = 64 * tiles * (2 * 128 * (16 * r) * 128)
    return dict(
        repeat64_us=us64, repeat128_us=us128, pflops=additional_flops / ((us128 - us64) * 1e9)
    )


def scheduled_page_bytes(b, r, c, run):
    tile, variant = run._args[1:3]
    shape = run._shape
    groups = variant + 1
    stages = 8 if groups == 2 or tile == 8 else 5
    row_tiles = (r + tile - 1) // tile
    splits = (shape.groups + groups * shape.chunk - 1) // (groups * shape.chunk)
    pages = 0
    for sm in range(shape.sms):
        previous = None
        for index in range(sm, b * row_tiles * splits, shape.sms):
            request, rest = divmod(index, row_tiles * splits)
            split_idx, qt = divmod(rest, row_tiles)
            start = split_idx * shape.chunk
            end = max(1, c - r + min(r, (qt + 1) * tile))
            count = min(shape.chunk, (end + 512 * groups - 1) // (512 * groups) - start)
            if count <= 0:
                continue
            first = start * 2 * groups
            last = min((end // 4 + 63) // 64, (start + count) * 2 * groups)
            tile_id = (request, first, last, count)
            if not (count == stages and previous == tile_id):
                pages += max(0, last - first)
            previous = tile_id
    return pages * 4352


def measure(b, r, c, trace_dir, mma):
    data = operands(b, c, r)
    q, qs, cache, table, ends, out = data
    run = PreparedStreamIndexer(*data, c)
    run()
    recall = checked_rows(data)
    phases = []
    for stage in range(4):
        ablation = PreparedStreamIndexer(*data, c, stage=stage)
        phases.append(cold(lambda: ablation(1)))
    score = cold(lambda: run(1))
    select_cold = cold(lambda: run(2))
    total = cold(run)

    def constituent(name):
        return Timer.cupti(run, warmup=2, rep=19, clear_l2_bytes=256 << 20, kernel_name=name) * 1000

    in_chain_score = constituent("5scoreI")
    in_chain_select = constituent("5mergeI")
    key_bytes = b * (c // 4) * 68
    reads = key_bytes + q.numel() + qs.numel() + table.numel() * 4 + ends.numel() * 4
    writes = out.numel() * 4
    score_bytes = run._ranks.numel() * 4
    dots = b * sum(max(1, c - i) // 4 for i in range(r)) * 2 * 16 * 128
    run()
    checked_rows(data)
    gather = {}
    empty = ends.clone()
    saved = table.clone()
    diag = PreparedStreamIndexer(*data, c, stage=0)
    for pattern in ("empty_rows", "aliased_pages", "contiguous_pages", "scattered_pages"):
        ends.copy_(empty)
        table.copy_(saved)
        if pattern == "empty_rows":
            ends.fill_(1)
        elif pattern == "aliased_pages":
            table.copy_(saved[:, :1].expand_as(table))
        elif pattern == "contiguous_pages":
            table.copy_(
                torch.arange(table.numel(), dtype=table.dtype, device=table.device).view_as(table)
            )
        gather[pattern] = cold(lambda: diag(1))
    torch.cuda.synchronize()
    device = q.device
    result = dict(
        batch=b,
        rows=r,
        context=c,
        fp32_id_recall=recall,
        cache_bytes=key_bytes,
        read_bytes=reads,
        out_bytes=writes,
        compact_score_bytes=score_bytes,
        dot_flops=dots,
        scheduled_paged_k_bytes=scheduled_page_bytes(b, r, c, run),
        mma_calibration=mma,
        mma_floor_us=dots / (mma["pflops"] * 1e9),
        library_key_floor_us=surface(key_bytes, 0),
        library_io_floor_us=surface(reads, writes),
        library_select_io_floor_us=surface(score_bytes, writes),
        flat_key_read_us=flat_read(key_bytes, device),
        flat_select_read_us=flat_read(score_bytes, device),
        # Differences between consecutive levels include pipeline overlap.
        load_us=phases[0],
        load_mma_us=phases[1],
        load_mma_tmem_us=phases[2],
        load_mma_tmem_max_us=phases[3],
        score_us=score,
        select_cold_us=select_cold,
        in_chain_score_us=in_chain_score,
        in_chain_select_us=in_chain_select,
        total_us=total,
        loader_controls=gather,
    )
    if trace_dir is not None:
        traced = PreparedStreamIndexer(*data, c, diagnostics_trace=True)
        traced()
        checked_rows(data)
        trace_dir.mkdir(exist_ok=True, parents=True)
        path = trace_dir / f"trace-{b}-{r}-{c}.json.gz"
        with gzip.open(path, "wt") as f:
            json.dump(
                dict(
                    scorer=traced.score_trace[:16].cpu().tolist(),
                    merge=traced.merge_trace[:16].cpu().tolist(),
                ),
                f,
                separators=(",", ":"),
            )
        result["trace"] = path.name
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace-dir", type=Path)
    args = p.parse_args()
    mma = mma_calibration()
    for b, r, c in [
        (10, 9, 154000),
        (31, 9, 150000),
        (100, 9, 120000),
        (270, 9, 160000),
        (2000, 9, 131072),
        (1, 2048, 64000),
        (1, 2048, 448000),
        (1, 8192, 94000),
        (1, 8192, 166000),
        (1, 8192, 448000),
    ]:
        print(json.dumps(measure(b, r, c, args.trace_dir, mma)), flush=True)
