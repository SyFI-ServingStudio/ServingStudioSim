"""Run the registrar's frozen-artifact, registered-backend and workload qualification."""

import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import math
import sys
from functools import partial
from pathlib import Path

import torch
from batched import force_displacement
from check import (
    check,
    check_duplicate_tail,
    check_selection,
    check_signed,
    check_small_score_cancellation,
    check_split_cancellation,
    check_tile_cancellation,
)
from check_freeze import verify
from check_unit_normal import check_unit_normal
from probability_reference import probability_model
from workload_bench import DEFAULT_INPUTS, workload_inputs

from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_oracle import (
    evaluate,
    normalized_error,
    reference_rows,
)

HERE = Path(__file__).resolve().parent
ATTENTION = "profiling.runners.attention"


def load_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def builders(options):
    if options.suite.startswith("prefill"):
        # Import runner dependencies from precisely the prefill checkout in a fresh
        # process. The independent oracle above always belongs to the registrar.
        package = importlib.import_module(ATTENTION)
        package.__path__.insert(0, str(options.prefill.resolve() / "profiling/runners/attention"))
        umma = importlib.import_module(f"{ATTENTION}.sparse_shared_kv_mqa_attention")
        result = {"sm100_paged_umma": (umma.make_umma_launch, (16, 128))}
        for name, module, heads in [
            ("triton", "triton", (16, 128)),
            ("trtllm_selected_pages", "trtllm", (16, 128)),
            ("fa4_paged_prefill", "fa4", (128,)),
        ]:
            result[name] = (
                importlib.import_module(f"{ATTENTION}.sparse_shared_kv_{module}").make_launch,
                heads,
            )
        return result

    result = {}
    # Pin standalone modules as well as complete manifests. Do not discover new
    # releases by glob or silently accept a replacement kernel with the same name.
    lines = (HERE / "evidence/stream-final/h16-withdrawal.txt").read_text().splitlines()
    for line in lines:
        if not line.startswith("FAIL "):
            continue
        _, filename, digest, _ = line.split(maxsplit=3)
        path = options.frozen / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen SHA-256 mismatch: {path}")
        if path.name == "kernel.py":
            verify(path.parent, audit_only=True)
        name = path.parent.name if path.name == "kernel.py" else path.stem
        result[name] = (load_path(path, f"registrar_{name}").make_launch, (16,))
    if len(result) != 9:
        raise ValueError("Expected exactly nine pinned H16 Gluon artifacts")
    for name, module, heads in [
        ("cute_paged_decode", "cute_decode", (128,)),
        ("split_decode", "decode", (16, 128)),
        ("triton", "triton", (16, 128)),
    ]:
        result[name] = (
            importlib.import_module(f"{ATTENTION}.sparse_shared_kv_{module}").make_launch,
            heads,
        )
    manifest = options.flashmla / "SHA256SUMS"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != (
        "2ff8641f8d7446d28df1e01d463c14d83ba22a845b9483f8f734173018e351ef"
    ):
        raise ValueError("FlashMLA freeze does not match the audited manifest")
    for line in manifest.read_text().splitlines():
        sha, filename = line.split()
        if hashlib.sha256((options.flashmla / filename).read_bytes()).hexdigest() != sha:
            raise ValueError(f"FlashMLA manifest mismatch: {filename}")
    result["flashmla_port"] = (
        load_path(options.flashmla / "backend.py", "registrar_flashmla").make_launch,
        (16, 128),
    )
    return result


class Report:
    def __init__(self, path, suite):
        self.file = path.open("w", buffering=1)
        self.suite = suite
        self.failed = False

    def write(self, backend, heads_per_rank, case, **record):
        if (
            record.get("error")
            or not record.get("report_only")
            and any(record.get(k, 0) for k in ("primary_fail", "secondary_fail", "zeroed_heads"))
        ):
            self.failed = True
        record = {
            k: str(v) if isinstance(v, float) and not math.isfinite(v) else v
            for k, v in record.items()
        }
        self.file.write(
            json.dumps(
                dict(
                    suite=self.suite,
                    backend=backend,
                    heads_per_rank=heads_per_rank,
                    case=case,
                    **record,
                )
            )
            + "\n"
        )

    def measure(
        self,
        backend,
        heads,
        case,
        actual,
        ref,
        *,
        require_signal=False,
        distribution=False,
        report_only=False,
    ):
        stats = evaluate(actual, ref, require_signal=require_signal)
        if report_only:
            stats["report_only"] = True
        if distribution:
            diff = (actual.float() - ref.exact).abs()
            peak = normalized_error(diff, ref.magnitude).argmax()
            stats.update(
                peak_ratio_abs=float(diff.flatten()[peak]),
                peak_ratio_s=float(ref.magnitude.flatten()[peak]),
            )
            # Deterministic, evenly spaced elements; exact maxima use all elements.
            for name, error in (
                ("format", (ref.fp8.bfloat16().float() - ref.exact).abs()),
                ("kernel", (actual.float() - ref.exact).abs()),
            ):
                relative = normalized_error(error, ref.magnitude).flatten()
                stride = max(1, (relative.numel() + 65535) // 65536)
                sample = relative[::stride]
                stats[f"{name}_sample"] = len(sample)
                for q, value in zip(
                    (50, 95, 99),
                    sample.quantile(sample.new_tensor([0.5, 0.95, 0.99])).tolist(),
                    strict=True,
                ):
                    stats[f"{name}_p{q}"] = value
        if "amp=" in case or case == "p-encoding/periodic":
            stats.update(
                first_out=float(actual[0, 0, 0]),
                first_ref=float(ref.exact[0, 0, 0]),
                first_s=float(ref.magnitude[0, 0, 0]),
                first_fp8=float(ref.fp8[0, 0, 0]),
            )
        self.write(backend, heads, case, **stats)
        return stats


def encoding_probe(args, backend, build):
    """Repeat a nonuniform score pattern in every page. Every tile/split sees
    the same maximum, including both alternating softmax warpgroups. Nonzero
    value channels keep the compensated replay path on its FP8 fast path.
    """
    q, kv, blocks, _, _, pos, _ = args
    q.zero_()
    q[:, :, 0].fill_(1)
    kv.zero_()
    lanes = torch.arange(len(kv), device=q.device) % 4
    key = torch.tensor([0.0, -1.0, -4.0, -8.0], device=q.device)[lanes]
    kv[:, 0].copy_(key)
    kv[:, 64:].copy_((lanes + 1)[:, None])
    blocks[:] = torch.arange(blocks.shape[1], device=q.device)
    pos.fill_(blocks.shape[1] * 16 - 1)
    return reference_rows(args, 16, p_model=probability_model(backend, build, args))


def fixtures(name, build, h, report, prefill):
    def record(case, actual, ref, **kwargs):
        diagnostic = not prefill and (
            family in ("cancellation", "cancellation-72", "split")
            or (family == "tile" and case != "unit-values")
        )
        return report.measure(
            name, h, f"{family}/{case}", actual, ref, report_only=diagnostic, **kwargs
        )

    families = [
        ("cancellation", check_small_score_cancellation, (9, h)),
        ("single-row", check, (1, 2065, h, 1)),
        ("causal", check, (9, 32771, h, 9)),
        ("multi-request", check, (150, 8195, h, 1)),
        ("duplicate-tail", check_duplicate_tail, (h,)),
        ("mapping", check_selection, (150, h)),
        ("graph", check_signed, (36, h, 3)),
        ("split", check_split_cancellation, (72, h, 8)),
        ("tile", check_tile_cancellation, (9, h, 9)),
    ]
    if not prefill:
        families.append(("cancellation-72", check_small_score_cancellation, (72, h)))
    for family, test, inputs in families:
        try:
            test(*inputs, build, assess=record)
        except (AssertionError, RuntimeError, ValueError) as exc:
            report.write(name, h, family, error=repr(exc))
    args = make_inputs(9, 8193, h, 256, 192, 16, 128, 0 if prefill else 9)
    family = "p-encoding"
    ref = encoding_probe(args, name, build)
    args[-1].fill_(float("nan"))
    build(args, 16)()
    record("periodic", args[-1], ref, require_signal=True)
    if prefill:
        prefill_stress(name, build, h, report)


def prefill_stress(name, build, h, report):
    # Preserve the prefill registrar's FP32 score order on extreme common
    # offsets, for which different cuBLAS reduction trees disagree.
    for magnitude in (192.0, 448.0):
        a = make_inputs(9, 32768, h, 256, 192, 16, 128, 9)
        q, kv, blocks, _, _, pos, out = a
        blocks[:2].fill_(-1)
        blocks[1, -2] = 1
        pos[1] = 16
        blocks[2, ::3] = -1
        blocks[3, 1::3] = -1
        kv[:, :64].fill_(magnitude)
        launch = build(a, 16)
        for sign in (1, -1):
            q[:, :, :64].fill_(sign * magnitude)
            out.fill_(float("nan"))
            launch()
            mode = ("centered" if h == 16 else "ordered") if magnitude == 448 else "default"
            ref = reference_rows(a, 16, score_mode=mode)
            report.measure(name, h, f"common-offset/{int(sign * magnitude)}/{mode}", out, ref)
        if magnitude == 448:
            q.fill_(448)
            kv.fill_(448)
            out.fill_(float("nan"))
            launch()
            report.measure(name, h, "constant-448", out, reference_rows(a, 16))

    for context in (1, 33, 129, 257, 2049, 16385, 133120):
        a = make_inputs(12, context, h, 256, 192, 16, 128, 3)
        q, kv, ids, table, req, pos, out = a
        ids[:2].fill_(-1)
        ids[1, -1] = 0
        pos[1] = 0
        ids[2, ::2] = -1
        ids[3, :-1] = -1
        if context >= 2049:
            q[4, ::2].fill_(8)
            q[4, 1::2].fill_(-8)
            for col, value in ((35, 2), (100, 5)):
                physical = int(table[req[4], ids[4, col]])
                kv[physical * 16 : (physical + 1) * 16].fill_(value)
            ids[5].fill_(-1)
            ids[5, -2:] = torch.tensor([0, 1], device=q.device)
            pos[5] = 18
            ids[7].fill_(-1)
            ids[7, 0] = 1
            pos[7] = 0
            q[6:].copy_((q[6:].float() * 16).to(q.dtype))
        out.fill_(float("nan"))
        build(a, 16)()
        report.measure(name, h, f"prefill-registrar/{context}", out, reference_rows(a, 16))


def workloads(options, candidates, report):
    prefill = options.suite == "prefill-workload"
    if prefill:
        with (
            options.prefill / "tools/msa2-attn/profile/h16-prefill/workload-targets.csv"
        ).open() as f:
            steps = list(csv.DictReader(f))
    else:
        steps = json.loads(DEFAULT_INPUTS.read_text())
    if options.paired_timings:
        force_displacement()
        times = options.paired_timings.open("w", buffering=1)
        writer = csv.writer(times)
        writer.writerow(
            [
                "step",
                "regime",
                "requests",
                "time_share_pct",
                "count_share_pct",
                "repeat",
                "backend",
                "us",
            ]
        )
    for step_id, step in enumerate(steps):
        h = 128 if step["deployment"] == "dp8" else 16
        if not any(h in heads for _, heads in candidates.values()):
            continue
        for dist in ("bounded",) if prefill else ("bounded", "unit-normal"):
            if prefill:
                args = make_inputs(
                    int(step["rows"]), int(step["end_context"]), h, 256, 192, 16, 128, 0
                )
            else:
                args = workload_inputs(step["lengths"], h, 1729, dist)
            rows = len(args[0])
            ref = reference_rows(args, 16)
            case = f"{step_id}/{step['regime']}/{rows}/{dist}"
            calls = []
            for name, (build, heads) in candidates.items():
                if h not in heads:
                    continue
                try:
                    args[-1].fill_(float("nan"))
                    launch = build(args, 16)
                    launch()
                    out = args[-1]
                    stats = report.measure(
                        name, h, case, out, ref, require_signal=True, distribution=True
                    )
                    model = probability_model(name, build, args)
                    if model is not None:
                        probe_rows = sorted({0, rows // 2, rows - 1})
                        arithmetic_ref = reference_rows(args, 16, probe_rows, p_model=model)
                        report.measure(
                            name,
                            h,
                            f"{case}/tile-p",
                            args[-1][probe_rows],
                            arithmetic_ref,
                            require_signal=True,
                        )
                    if (
                        options.paired_timings
                        and dist == "bounded"
                        and name in ("h16_compensated_replay", "h16_compensated_adaptive")
                        and not any(
                            stats[k] for k in ("primary_fail", "secondary_fail", "zeroed_heads")
                        )
                    ):
                        calls.append((name, launch))
                except (AssertionError, RuntimeError, ValueError) as exc:
                    report.write(name, h, case, error=repr(exc))
            if len(calls) == 2:
                for rep in range(4):
                    for name, launch in calls if rep % 2 == 0 else reversed(calls):
                        us = 1000 * Timer.cupti(
                            launch, warmup=3, min_duration_ms=5, min_rep=12, max_rep=64
                        )
                        writer.writerow(
                            [
                                step_id,
                                step["regime"],
                                step["requests"],
                                step["weight"],
                                step["count_pct"],
                                rep,
                                name,
                                us,
                            ]
                        )
            del calls
            print("WORKLOAD", case, flush=True)
            del ref, args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "suite",
        choices=["decode", "decode-normal", "decode-workload", "prefill", "prefill-workload"],
    )
    p.add_argument("out", type=Path)
    p.add_argument("--frozen", type=Path, default=Path("../m4-explore/x-gluon-dec/frozen"))
    p.add_argument(
        "--flashmla", type=Path, default=Path("../m4-explore/x-flashmla-dec/frozen_final")
    )
    p.add_argument("--prefill", type=Path, default=Path("../wt-m4-attn"))
    p.add_argument("--backend", nargs="+")
    p.add_argument(
        "--paired-timings", type=Path, help="Cold-L2 paired TP8 timings for replay and adaptive"
    )
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    candidates = builders(args)
    if args.backend:
        candidates = {name: candidates[name] for name in args.backend}
    report = Report(args.out, args.suite)
    if args.suite == "decode-normal":
        for name, (build, heads) in candidates.items():
            for h in heads:
                for rows in (9, 36, 72, 243):
                    check_unit_normal(
                        rows,
                        h,
                        build,
                        partial(report.measure, name, h, distribution=True),
                        probability_schedule=partial(probability_model, name, build),
                    )
    elif args.suite.endswith("workload"):
        workloads(args, candidates, report)
    else:
        for name, (build, heads) in candidates.items():
            for h in heads:
                print("CHECK", name, h, flush=True)
                try:
                    fixtures(name, build, h, report, args.suite == "prefill")
                except (AssertionError, RuntimeError, ValueError) as exc:
                    report.write(name, h, "fixture", error=repr(exc))
    report.file.close()
    return int(report.failed)


if __name__ == "__main__":
    raise SystemExit(main())
