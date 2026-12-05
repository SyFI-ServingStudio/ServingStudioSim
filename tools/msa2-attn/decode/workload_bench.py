"""Replay selected workload rank-steps with disjoint physical caches and per-request lengths."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from batched import force_displacement, two_cta

from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_oracle import check_output, reference_rows

DEFAULT_INPUTS = Path(__file__).with_name("evidence") / "workload-step-inputs.json"


def workload_step(deployment, requests, mean_k):
    for step in json.loads(DEFAULT_INPUTS.read_text()):
        if (
            step["deployment"] == deployment
            and step["requests"] == requests
            and step["target_mean"] == 1024 * mean_k
        ):
            return step
    raise ValueError(f"No {deployment} verify step for {requests} requests at {mean_k} Ki tokens")


def workload_metadata(lengths, seed):
    rng = np.random.default_rng(seed)
    counts = (np.asarray(lengths) + 15) // 16
    pages = int(counts.sum())
    t = np.zeros((len(lengths), counts.max()), dtype=np.int32)
    permutation = rng.permutation(pages).astype(np.int32)
    cursor = 0
    for i, n in enumerate(counts):
        t[i, :n] = permutation[cursor : cursor + n]
        cursor += n
    req = np.repeat(np.arange(len(lengths), dtype=np.int32), 9)
    pos = np.repeat(np.asarray(lengths, dtype=np.int32) - 9, 9) + np.tile(
        np.arange(9, dtype=np.int32), len(lengths)
    )
    ids = np.full((len(pos), 128), -1, dtype=np.int32)
    for i, p in enumerate(pos):
        last = int(p) // 16
        if last < 128:
            ids[i, : last + 1] = np.arange(last + 1)
        else:
            ids[i] = rng.permutation(
                np.r_[0, last - 1, last, rng.choice(last - 2, 125, replace=False) + 1]
            )
    return pages, ids, t, req, pos


def workload_inputs(lengths, heads, seed, kv_distribution="bounded"):
    pages, ids, t, req, pos = workload_metadata(lengths, seed)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    kv = (
        torch.randint(
            0, 256, (pages * 16, 256), device="cuda", dtype=torch.uint8, generator=generator
        )
        .bitwise_and_(0xBF)
        .view(torch.float8_e4m3fn)
    )
    q = torch.randn(
        (len(pos), heads, 256), device="cuda", dtype=torch.bfloat16, generator=generator
    ).to(kv.dtype)
    if kv_distribution == "unit-normal":
        # Preserve the query and page placement from the matched bounded draw.
        normal = torch.Generator(device=kv.device).manual_seed(seed + 1)
        for chunk in kv.split(65536):
            chunk.copy_(
                torch.randn(chunk.shape, dtype=torch.float32, device=kv.device, generator=normal)
            )
    elif kv_distribution != "bounded":
        raise ValueError(f"Unknown KV distribution {kv_distribution}")
    out = torch.empty((len(pos), heads, 192), dtype=torch.bfloat16, device=q.device)
    return (q, kv, *(torch.as_tensor(x, device=q.device) for x in (ids, t, req, pos)), out)


def byte_counts(inputs):
    q, _, ids, table, req, pos, out = inputs
    blocks = ids.cpu().numpy().astype(np.int64)
    lengths = np.clip(pos.cpu().numpy()[:, None] - blocks * 16 + 1, 0, 16)
    selected = (blocks >= 0) & (lengths > 0)
    # Independent physical tables make each (request, logical page) distinct.
    keys = (req.cpu().numpy()[:, None].astype(np.int64) * table.shape[1] + blocks)[selected]
    valid = lengths[selected]
    order = np.argsort(keys)
    starts = np.r_[0, np.flatnonzero(np.diff(keys[order])) + 1]
    unique_tokens = np.maximum.reduceat(valid[order], starts).sum() if keys.size else 0
    cells = len(starts) if keys.size else 0
    read = q.nbytes + unique_tokens * 256 + ids.nbytes + req.nbytes + pos.nbytes + cells * 4
    flops = 2 * q.shape[1] * (256 + 192) * valid.sum()
    return int(read), out.nbytes, int(flops)


def main():
    from profiling.runners.attention import (
        sparse_shared_kv_cute_decode,
        sparse_shared_kv_decode,
        sparse_shared_kv_explorer_gluon,
        sparse_shared_kv_triton,
    )

    builders = {
        "cute": sparse_shared_kv_cute_decode.make_launch,
        "cute_2cta": two_cta,
        "split": sparse_shared_kv_decode.make_launch,
        "gluon": sparse_shared_kv_explorer_gluon.make_launch,
        "triton": sparse_shared_kv_triton.make_launch,
    }
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--inputs",
        type=Path,
        default=DEFAULT_INPUTS,
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--deployment", choices=["dp8", "tp8"], required=True)
    p.add_argument("--backends", choices=builders, nargs="+", required=True)
    p.add_argument("--seed", type=int, default=3945)
    p.add_argument("--kv-distribution", choices=["bounded", "unit-normal"], default="bounded")
    args = p.parse_args()
    force_displacement()
    torch.backends.cuda.matmul.allow_tf32 = False
    failures = []
    with args.out.open("w", buffering=1) as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "regime deployment requests target_ctx_K actual_mean actual_max pct_time pct_count "
                "trace run step seed read_B write_B logical_flops backend repeat us kv_distribution"
            ).split()
        )
        for s in json.loads(args.inputs.read_text()):
            if s["deployment"] != args.deployment:
                continue
            lengths = s["lengths"]
            h = 128 if args.deployment == "dp8" else 16
            inputs = workload_inputs(lengths, h, args.seed, args.kv_distribution)
            size = byte_counts(inputs)
            expected = reference_rows(inputs, 16)
            calls = []
            for name in args.backends:
                fn = builders[name](inputs, 16)
                inputs[-1].fill_(float("nan"))
                fn()
                try:
                    check_output(inputs[-1], expected, require_signal=True)
                except AssertionError as error:
                    failure = (name, s["regime"], len(lengths), s["target_mean"], str(error))
                    failures.append(failure)
                    print("ORACLE_FAILED", *failure, flush=True)
                    continue
                calls.append((name, fn))
            for rep in range(3):
                for name, fn in calls if rep != 1 else reversed(calls):
                    us = 1000 * Timer.cupti(fn, warmup=3, min_duration_ms=5, min_rep=12, max_rep=64)
                    writer.writerow(
                        [
                            s["regime"],
                            args.deployment,
                            len(lengths),
                            s["target_mean"] // 1024,
                            round(np.mean(lengths), 2),
                            max(lengths),
                            s["weight"],
                            s["count_pct"],
                            s["trace"],
                            s["run"],
                            s["step"],
                            args.seed,
                            *size,
                            name,
                            rep,
                            round(us, 4),
                            args.kv_distribution,
                        ]
                    )
            print("WORKLOAD", s["regime"], len(lengths), s["target_mean"], flush=True)
            del inputs, calls, fn, expected
    if failures:
        raise AssertionError(f"{len(failures)} backend/shape oracle failures: {failures}")


if __name__ == "__main__":
    main()
