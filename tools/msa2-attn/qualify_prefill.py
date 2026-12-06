"""Qualify registered prefill against the decode oracle at the captured workload shapes."""

import argparse
import csv
import statistics
import sys
from pathlib import Path

import torch
from cold_time import cold_us
from robust_prefill import draw_activations, qualify

from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_oracle import evaluate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "decode"))
from check import (  # noqa: E402
    check,
    check_duplicate_tail,
    check_selection,
    check_signed,
    check_small_score_cancellation,
    check_split_cancellation,
    check_tile_cancellation,
)
from check_unit_normal import check_unit_normal  # noqa: E402


def structural(heads, build):
    records = []
    families = [
        ("short", check, (1, 2065, heads, 1)),
        ("causal", check, (9, 32771, heads, 9)),
        ("mapping", check_selection, (150, heads)),
        ("requests", check, (150, 8195, heads, 1)),
        ("duplicate", check_duplicate_tail, (heads,)),
        ("signed", check_signed, (36, heads, 3)),
        ("split", check_split_cancellation, (72, heads, 8)),
        ("tile", check_tile_cancellation, (9, heads, 9)),
        ("cancellation", check_small_score_cancellation, (9, heads)),
        ("unit_normal", check_unit_normal, (36, heads)),
    ]
    # Keep the decode fixtures' page geometry. Prefill uses contribution and
    # conditioned-L2 errors on O(1) logits and imposes no bitwise value gate.
    options = {
        check: dict(late_query=1.0, late_key=1.125, exact_singletons=False),
        check_signed: dict(near_unit=True, exact_singletons=False),
        check_tile_cancellation: dict(exact_unit=False),
        check_unit_normal: dict(scales=(1, 1.125)),
    }
    for family, fn, fixed in families:

        def assess(case, actual, expected, **kwargs):
            metrics = evaluate(actual, expected, **kwargs)
            error = (actual.float() - expected.exact).norm(dim=-1)
            norm = expected.exact.norm(dim=-1).clamp_min(1e-30)
            records.append(
                dict(
                    family=family,
                    case=case,
                    max_unconditional_l2=float((error / norm).max()),
                    **metrics,
                )
            )

        fn(*fixed, build, assess=assess, **options.get(fn, {}))
    return records


def workloads(heads, build):
    with (HERE / "profile/h16-prefill/workload-targets.csv").open() as stream:
        for i, target in enumerate(csv.DictReader(stream)):
            if target["deployment"] != ("tp8" if heads == 16 else "dp8"):
                continue
            rows, end = int(target["rows"]), int(target["end_context"])
            args = make_inputs(rows, end, heads, 256, 192, 16, 128, 0)
            fn = build(args, 16)
            for distribution in ("rmsnorm", "unit_normal"):
                draw_activations(args, distribution, seed=32971 + i)
                args[-1].fill_(float("nan"))
                fn()
                stats = qualify(args, distribution)
                failed = any(stats[k] for k in ("primary_fail", "secondary_fail", "zeroed_heads"))
                yield dict(
                    **target,
                    distribution=distribution,
                    median_us="" if failed else statistics.median(cold_us(fn) for _ in range(3)),
                    **stats,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("heads", type=int, choices=(16, 128))
    p.add_argument("suite", choices=("structural", "workload"))
    p.add_argument("out", type=Path)
    opts = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    if opts.heads == 16:
        from profiling.runners.attention.sparse_shared_kv_mqa_attention import (
            make_umma_launch as build,
        )
    else:
        from profiling.runners.attention.sparse_shared_kv_fa4 import make_launch as build
    rows = (structural if opts.suite == "structural" else workloads)(opts.heads, build)
    writer = None
    failures = 0
    with opts.out.open("w", newline="") as stream:
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            failures += int(any(row[k] for k in ("primary_fail", "secondary_fail", "zeroed_heads")))
    if failures:
        raise SystemExit(f"{failures} cases failed qualification; see {opts.out}")


if __name__ == "__main__":
    main()
