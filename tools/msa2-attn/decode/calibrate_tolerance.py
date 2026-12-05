"""Choose one absolute tolerance from independent FP8 arithmetic, without launching a candidate."""

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from workload_bench import DEFAULT_INPUTS, workload_inputs

from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_oracle import (
    RTOL,
    normalized_error,
    reference_rows,
)


def main(out):
    torch.backends.cuda.matmul.allow_tf32 = False
    excesses = []
    with out.open("w", buffering=1) as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case",
                "heads",
                "elements",
                "sample",
                "p50_abs_s",
                "p95_abs_s",
                "p99_abs_s",
                "max_abs_s",
                "max_abs",
                "max_excess",
            ]
        )

        def observe(args, label):
            r = reference_rows(args, 16)
            # Full FP32 QK, softmax denominator and PV. One E4M3 plane at
            # the row maximum is the least favorable normalizing anchor for
            # small weights among max-shifted tiles. Include the BF16 store.
            diff = (r.fp8.bfloat16().float() - r.exact).abs()
            scaled = normalized_error(diff, r.magnitude).flatten()
            sample = scaled[:: max(1, math.ceil(len(scaled) / 65536))]
            excess = float((diff - RTOL * r.magnitude).clamp_min(0).max())
            excesses.append(excess)
            writer.writerow(
                [
                    label,
                    args[0].shape[1],
                    diff.numel(),
                    len(sample),
                    *sample.quantile(sample.new_tensor([0.5, 0.95, 0.99])).tolist(),
                    float(scaled.max()),
                    float(diff.max()),
                    excess,
                ]
            )

        for index, step in enumerate(json.loads(DEFAULT_INPUTS.read_text())):
            h = 16 if step["deployment"] == "tp8" else 128
            for dist in ("bounded", "unit-normal"):
                observe(workload_inputs(step["lengths"], h, 6343, dist), f"workload/{index}/{dist}")
        for seed in (7219, 8167):
            for h in (16, 128):
                for rows in (9, 36, 72, 243):
                    args = make_inputs(rows, 8193, h, 256, 192, 16, 128, 9)
                    q, kv, ids, _, _, pos, _ = args
                    ids[:] = torch.arange(128, device=q.device)
                    pos.fill_(2047)
                    gen = torch.Generator(device=q.device).manual_seed(seed)
                    for tensor in (q, kv):
                        for block in tensor.split(2048):
                            block.copy_(
                                torch.randn(
                                    block.shape,
                                    device=q.device,
                                    dtype=torch.bfloat16,
                                    generator=gen,
                                )
                            )
                    q[::9].copy_((q[::9].float() * 16).to(q.dtype))
                    observe(args, f"scaled-query/{seed}/{rows}")
    atol = 2.0 ** math.ceil(math.log2(max(2**-10, 2 * max(excesses))))
    print(f"cases={len(excesses)} rtol={RTOL} max_format_excess={max(excesses):g} atol={atol:g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
