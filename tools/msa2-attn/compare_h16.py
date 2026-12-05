"""Compare H16 prefill revisions on the same cold B200 inputs."""

import argparse
import csv
import importlib.util
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from cold_time import cold_us

from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs
from profiling.runners.attention.sparse_shared_kv_mqa_attention import make_umma_launch


def check_all_rows(args, outputs):
    q, kv, blocks, table, req, pos, _ = args
    offsets = torch.arange(16, device=q.device)
    largest = [0.0] * len(outputs)
    for start in range(0, len(q), 32):
        rows = slice(start, start + 32)
        ids = blocks[rows]
        valid = (ids[:, :, None] >= 0) & (16 * ids[:, :, None] + offsets <= pos[rows, None, None])
        pages = table[req[rows, None].long(), ids.clamp_min(0).long()].long()
        physical = (pages[:, :, None] * 16 + offsets).flatten(1)
        keys = kv.view(torch.uint8)[physical].view(kv.dtype).float()
        scores = (q[rows].float() @ keys.transpose(1, 2)) * (1 / 16)
        scores.masked_fill_(~valid.flatten(1)[:, None, :], -torch.inf)
        expected = (scores.softmax(-1).nan_to_num() @ keys[:, :, 64:]).bfloat16()
        scale = expected.float().norm(dim=-1).clamp_min(1e-30)
        for i, output in enumerate(outputs):
            check_output(output[rows], expected)
            err = (output[rows].float() - expected.float()).norm(dim=-1)
            largest[i] = max(largest[i], (err / scale).max().item())
    return largest


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("prior_prefill", path)
    module = importlib.util.module_from_spec(spec)
    # Both Triton and CuTe resolve JIT functions via their defining module.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.make_launch


def compare_pair(args, launches, rng, repeats):
    launches[0]()
    prior_output = args[-1].clone()
    launches[1]()
    errors = check_all_rows(args, (prior_output, args[-1]))
    del prior_output
    windows = [[], []]
    for _ in range(repeats):
        for i in rng.permutation(2):
            windows[i].append(round(cold_us(launches[i]), 4))
    return [statistics.median(w) for w in windows], errors, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Original sparse_shared_kv_pipeline.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--headline", action="store_true")
    options = parser.parse_args()
    old = load_baseline(options.baseline)
    torch.backends.cuda.matmul.allow_tf32 = False
    targets = [
        (rows, context, kind)
        for rows in (512, 2048, 8192)
        for context in (65536, 131072, 262144, 458752)
        for kind in ("prefix", "end")
    ]
    if options.headline:
        targets = [(2048, 131072, "prefix")]
    rng = np.random.default_rng(194)
    with options.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "rows",
                "prefix",
                "end_context",
                "context_basis",
                "before_us",
                "after_us",
                "before_max_head_error",
                "max_head_error",
                "before_windows_us",
                "after_windows_us",
            ]
        )
        for rows, context, kind in targets:
            end = context + rows if kind == "prefix" else context
            args = make_inputs(rows, end, 16, 256, 192, 16, 128, 0)
            baseline = old(args, 16, perpage=True, width=256, swiz=128, lookup=2, soft=3)
            launches = [baseline, make_umma_launch(args, 16)]
            repeats = 5 if (rows, context) == (2048, 131072) else 3
            medians, errors, times = compare_pair(args, launches, rng, repeats)
            writer.writerow([rows, end - rows, end, kind, *medians, *errors, *times])
            file.flush()
            print(kind, rows, end, medians, errors, flush=True)


if __name__ == "__main__":
    main()
