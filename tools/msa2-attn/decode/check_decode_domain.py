"""Check the registered decode paths on heterogeneous rank steps and captured tensor views."""

import argparse
import json
from pathlib import Path

import torch
from workload_bench import workload_inputs, workload_step

from profiling.runners.attention.sparse_shared_kv_cute_decode import make_launch as cute
from profiling.runners.attention.sparse_shared_kv_explorer_gluon import make_launch as gluon
from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_oracle import evaluate, reference_rows

TARGETS = {
    16: ((1, 185), (2, 168), (5, 163), (10, 154)),
    128: ((1, 186), (2, 162), (81, 118), (99, 147)),
}


def unit_rms(tensor):
    for part in tensor.split(65536):
        values = part.float()
        part.copy_(values * values.square().mean(-1, keepdim=True).clamp_min(1e-8).rsqrt())


def make_strided(tensor):
    shape = (*tensor.shape[:-1], 2 * tensor.shape[-1] + 1)
    buffer = torch.empty(shape, device=tensor.device, dtype=tensor.dtype)
    view = buffer[..., 1::2]
    view.copy_(tensor)
    return view


def run(build, heads, seed, record):
    deployment = "dp8" if heads == 128 else "tp8"
    for requests, mean_k in TARGETS[heads]:
        lengths = workload_step(deployment, requests, mean_k)["lengths"]
        args = workload_inputs(lengths, heads, seed, "unit-normal")
        q, kv, blocks, table, _, pos, out = args
        call = build(args, 16)
        for stage in (
            "unit-normal",
            "unit-RMS",
            "8-sigma-channel",
            "graph-remap",
            "shared-offset-8",
            "saturation-448",
        ):
            if stage == "unit-RMS":
                unit_rms(q)
                unit_rms(kv)
            elif stage == "8-sigma-channel":
                q[:, :, 0].fill_(8)
                kv[:, 0].fill_(8)
            elif stage == "graph-remap":
                with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
                    call()
                blocks[::4, ::3] = -1
                blocks[0].fill_(-1)
                blocks[1].fill_(-1)
                blocks[1, -1] = 1
                pos[1] = 16
                blocks[2].fill_(-1)
                blocks[2, -2:] = 1
                pos[2] = 18
                table.copy_(table.flip(1))
            elif stage in ("shared-offset-8", "saturation-448"):
                amplitude = 8 if stage == "shared-offset-8" else 448
                q[:, :, :64].fill_(amplitude)
                kv[:, :64].fill_(amplitude)
            out.fill_(float("nan"))
            if stage == "graph-remap":
                graph.replay()
            else:
                call()
            record(f"{requests}x9@{mean_k}/{stage}", args, stage == "saturation-448")

    # Cover shape-based staging in the registered CuTe wrapper, including a
    # short selection matrix and an unaligned, noncontiguous destination.
    if build is cute:
        for rows in (9, 36, 160):
            args = list(make_inputs(rows, 4097, heads, 256, 192, 16, 7, 1))
            args = tuple(make_strided(t) for t in args)
            graph = torch.cuda.CUDAGraph()
            call = build(args, 16)
            call()
            with torch.cuda.graph(graph):
                call()
            args[2][:, 1:] = -1
            args[2][0].fill_(-1)
            args[3].copy_(args[3].flip(1))
            args[-1].fill_(float("nan"))
            graph.replay()
            record(f"strided-graph/{rows}/7-pages", args)

    for rows in (9, 36, 1152):
        signed_cancellation(build, heads, rows, record)


def signed_cancellation(build, heads, rows, record):
    # Reuse request zero so every query sees the same exact signed witness.
    # At H128 these three sizes exercise the small, split and persistent paths.
    args = make_inputs(rows, 8193, heads, 256, 192, 16, 128, 9)
    q, kv, blocks, tables, req, pos, out = args
    req.zero_()
    blocks[:] = torch.arange(128, device=q.device)
    pos.fill_(2047)
    q.zero_()
    q[:, :, 0] = 0.5
    token = torch.arange(2048, device=q.device)
    physical = tables[0, token // 16].long() * 16 + token % 16
    values = torch.zeros((2048, 256), device=q.device)
    odd = token % 2 == 1
    values[:, 0] = torch.where(odd, 2.0**-9, 0.0)
    values[:, 64:] = torch.where(odd, 1.0, -1.0)[:, None]
    kv.view(torch.uint8)[physical] = values.to(kv.dtype).view(torch.uint8)
    out.fill_(float("nan"))
    build(args, 16)()
    case = "alternating-signed-2048"
    record(case if rows == 9 else f"{case}/rows={rows}", args, True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--backend", choices=("cute", "gluon"), default="cute")
    p.add_argument("--heads", choices=(16, 128), type=int, nargs="+", default=[16, 128])
    p.add_argument("--seed", type=int, default=9749)
    opts = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    failures = []
    with opts.out.open("w", buffering=1) as result:
        for heads in opts.heads:

            def record(case, args, diagnostic=False, heads=heads):
                ref = reference_rows(args, 16)
                out = args[-1]
                stats = evaluate(out, ref, require_signal=not diagnostic)
                entry = dict(
                    backend=opts.backend,
                    heads_per_rank=heads,
                    case=case,
                    seed=opts.seed,
                    report_only=diagnostic,
                    **stats,
                )
                if case.startswith("alternating-signed-2048"):
                    entry.update(
                        output=out[0, 0, 0].item(),
                        reference=ref.exact[0, 0, 0].item(),
                        magnitude=ref.magnitude[0, 0, 0].item(),
                        all_zero_heads=int((out == 0).all(dim=-1).sum()),
                    )
                result.write(json.dumps(entry) + "\n")
                if not diagnostic and any(
                    stats[key] for key in ("primary_fail", "secondary_fail", "zeroed_heads")
                ):
                    failures.append((heads, case))

            run(cute if opts.backend == "cute" else gluon, heads, opts.seed, record)
    if failures:
        raise AssertionError(f"FP32 qualification failed for {failures}")


if __name__ == "__main__":
    main()
