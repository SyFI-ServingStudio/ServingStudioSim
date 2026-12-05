"""Single-rank production MegaMoE, explicit 256 MiB displacement before each graph replay."""

import csv
import os
import statistics
import time
from pathlib import Path

import torch
from moe_row import publish
from profiling.runners.moe import mega_moe_reference as reference
from deep_gemm.utils import cast_back_from_fp4, cast_back_from_fp8
from deep_gemm.testing import calc_diff
import torch.distributed as dist
from profiling.runners.moe.mega_moe_deepgemm import _Layer


def spot_check(layer, inputs, output):
    # Check actual large-M dispatch and numerical output, including the final row.
    ids = torch.tensor([0, len(output) // 2, len(output) - 1], device="cuda")
    x = cast_back_from_fp8(
        inputs["x_fp8"].view(torch.uint8)[ids].view(inputs["x_fp8"].dtype),
        inputs["x_sf"][ids],
        gran_k=32,
        use_packed_ue8m0=True,
    )
    top = inputs["topk_idx"][ids]
    weights = inputs["topk_weights"][ids]
    expected = torch.zeros_like(x)
    a, b, c, d = layer._raw_routed
    for e in top.unique(sorted=True).tolist():
        expected += reference.expert_partial(
            torch,
            x,
            top,
            weights,
            cast_back_from_fp4(a[e], b[e], gran_k=32)[None],
            cast_back_from_fp4(c[e], d[e], gran_k=32)[None],
            e,
            10.0,
        )
    a, b, c, d = layer._raw_shared
    expected += reference.shared_experts(
        torch,
        x,
        cast_back_from_fp8(a, b, gran_k=32, use_packed_ue8m0=True),
        cast_back_from_fp8(c, d, gran_k=32, use_packed_ue8m0=True),
        10.0,
    )
    delta = float(calc_diff(output[ids].float(), expected))
    assert delta < 0.002, delta
    return delta


def main():
    print(torch.cuda.get_device_name(), torch.cuda.device_count(), flush=True)
    assert torch.cuda.get_device_name().endswith("B200")
    rendezvous = Path("work") / f"nccl-{os.getpid()}-{time.time_ns()}"
    dist.init_process_group("nccl", init_method=rendezvous.resolve().as_uri(), rank=0, world_size=1)
    layer = _Layer(0, 1, 7168, 5120, 384, 1, 4)
    try:
        layer.check(256)
        flush = torch.empty(256 << 20, device="cuda", dtype=torch.uint8)
        exists = Path("moe_large_samples.csv").exists()
        with open("moe_large_samples.csv", "a", buffering=1) as f:
            w = csv.writer(f)
            if not exists:
                w.writerow(
                    [
                        "rows",
                        "repetition",
                        "ms",
                        "min_expert_rows",
                        "max_expert_rows",
                        "tile_m",
                        "correctness_diff",
                    ]
                )
            for m in (65536, 12288, 16384, 24576, 32768, 49152, 18432, 36864, 73728):
                if Path("ep1_moe_large.csv").exists() and any(
                    int(r["num_tokens"]) == m for r in csv.DictReader(open("ep1_moe_large.csv"))
                ):
                    continue
                layer.allocate(m)
                inputs = layer._inputs(m)
                counts = inputs["topk_idx"].flatten().bincount(minlength=384)
                low, high = counts.min().item(), counts.max().item()
                block = layer._block_m(m)
                y = torch.empty((m, 7168), device="cuda", dtype=torch.bfloat16)
                layer._write_inputs(inputs, m, block)
                layer._call(y)
                torch.cuda.synchronize()
                diff = max(layer.check_diff, spot_check(layer, inputs, y))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    layer._call(y)
                times = []
                for rep in range(10):
                    layer._write_inputs(inputs, m, block)
                    flush.fill_(rep)
                    t0, t1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    t0.record()
                    graph.replay()
                    t1.record()
                    t1.synchronize()
                    times.append(t0.elapsed_time(t1))
                    w.writerow([m, rep, times[-1], low, high, block, diff])
                publish(m, times, counts.cpu().tolist(), diff, block, torch)
                print(m, statistics.median(times), min(times), max(times), flush=True)
                del graph, inputs, y
    finally:
        layer.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
