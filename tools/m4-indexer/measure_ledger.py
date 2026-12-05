"""Cold cache floors and phase ablations for the actual selected launch schedule."""

import argparse
import json
from pathlib import Path

import torch
from floors import floor_lookup, read_kernel
from work import DECODE_TARGETS

from profiling.profilers.timer import Timer
from profiling.runners.attention.block_indexer_native import PreparedIndexer
from profiling.runners.attention.fused_block_indexer_decode import check, operands


def measure(b, c, trace_dir, rep):
    rows = 9
    data = operands(b, c, rows)
    q, qs, cache, table, ends, out = data

    def us(f, **kw):
        return round(1000 * Timer.cupti(f, rep=rep, clear_l2_bytes=256 << 20, **kw), 4)

    times = {}
    for mode in ("split", "cooperative"):
        candidate = PreparedIndexer(q, qs, cache, table, ends, out, c, mode=mode)
        candidate()
        recall = check(data)
        times[mode] = us(candidate)
    path = min(times, key=times.get)
    run = PreparedIndexer(q, qs, cache, table, ends, out, c, mode=path)
    diag = PreparedIndexer(q, qs, cache, table, ends, out, c, mode=path, diagnostics=True)

    def stage(j):
        return lambda: diag(stage=j)

    diag()
    check(data)
    steps = [us(stage(j)) for j in range(6)]
    # Keep the CTA grid fixed. These controls separate launch and setup,
    # repeated loads from a single page per request, distinct contiguous
    # pages, and the original scattered physical pages. Each call starts cold.
    saved_table, saved_ends = table.clone(), ends.clone()
    ends.fill_(1)
    empty = us(stage(0))
    ends.copy_(saved_ends)
    table.copy_(saved_table[:, :1].expand_as(table))
    alias = us(stage(0))
    table.copy_(torch.arange(table.numel(), device=q.device, dtype=table.dtype).view_as(table))
    contiguous = us(stage(0))
    table.copy_(saved_table)
    run()
    check(data)
    raw = b * (c // 4) * 68
    words = raw // 4
    rd = torch.ones(words, dtype=torch.int32, device="cuda")
    copy = []
    for tile in (256, 1024, 4096):
        n = (words + tile - 1) // tile
        out_rd = torch.empty(n, dtype=torch.int32, device="cuda")

        def read():
            read_kernel[(n,)](rd, out_rd, words, tile)

        read()
        assert out_rd.sum().item() == words
        copy.append(us(read))
    # Capture the separate diagnostic binary's full boundary; stamps are never in the reported time.
    sc = torch.zeros((b, diag.plan.splits, 16, 5), dtype=torch.int64, device="cuda")
    mt = 512 if path == "cooperative" else diag.plan.merge_threads
    me = torch.zeros((b * rows, mt // 32, 5), dtype=torch.int64, device="cuda")

    def stamped():
        diag(stage=6, score_trace=sc, merge_trace=me)

    us(stamped)
    check(data)
    trace_dir.mkdir(parents=True, exist_ok=True)
    name = f"globaltimer-{b}-{c}.json"
    (trace_dir / name).write_text(
        json.dumps(dict(scoring=sc[:1, :8].cpu().tolist(), selection=me[:3].cpu().tolist())) + "\n"
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    g.replay()
    check(data)
    mma = [us(stage(j)) for j in (7, 8)] if (b, c) == (10, 154000) else None
    parts = (
        {}
        if path == "cooperative"
        else {
            "score_us": us(run, kernel_name="5scoreI"),
            "select_us": us(run, kernel_name="5mergeI"),
        }
    )
    return dict(
        batch=b,
        context=c,
        mode=path,
        backend_us=times,
        mma_repeat_us=mma,
        kernel_parts=parts,
        splits=diag.plan.splits,
        cache_bytes=raw,
        floor_library_us=round(floor_lookup(raw, 0), 4),
        cold_reads_us=copy,
        score_fp32_recall=recall,
        loader_controls_us=dict(
            empty=empty, aliased=alias, contiguous=contiguous, scattered=steps[0]
        ),
        phase_us=steps,
        production_us=us(run),
        graph_us=us(g.replay),
        trace=name,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--rep", type=int, default=13)
    a = p.parse_args()
    for b, c in DECODE_TARGETS[a.shard :: a.shards]:
        print(json.dumps(measure(b, c, a.trace_dir, a.rep)), flush=True)
