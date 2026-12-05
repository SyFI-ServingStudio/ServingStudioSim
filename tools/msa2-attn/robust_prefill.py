"""Cold B200 prefill timing and FP32 qualification at the trace medians.

Use the pinned profiler image. Each case keeps the allocation, request map, and
selection addresses fixed. Stratify the random pages by tile to make it possible
to force a strict maximum increase on every tile without changing the addresses.
"""

import argparse
import csv
import importlib
import math
import statistics
from pathlib import Path

import torch
from cold_time import cold_us

from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_oracle import (
    Reference,
    evaluate,
    quantize_weight,
    reference_rows,
)


def quantized_p(score, value, heads):
    # Express each tile in units of the row maximum, independent of the order
    # in which the kernel accumulates it. The H128 MMA also sums rounded P.
    row_max = score.amax(-1, keepdim=True)
    row_max = torch.where(row_max.isfinite(), row_max, 0)
    anchor = torch.full_like(row_max, -1e30)
    block_anchor = torch.full_like(row_max, -(2.0**24))
    numerator = torch.zeros_like(value[:, :1, :]).expand(-1, heads, -1).clone()
    denominator = torch.zeros_like(anchor)
    growth = 0
    rebases = torch.zeros((), device=score.device, dtype=torch.int64)
    previous_peak = anchor
    for i, tile in enumerate(score.split(128, dim=-1)):
        peak = tile.amax(-1, keepdim=True)
        if i:
            growth += int((peak > previous_peak).sum())
        previous_peak = torch.maximum(previous_peak, peak)
        if heads == 16:
            anchor = torch.maximum(anchor, peak)
            exponent = (tile - anchor) * math.log2(math.e) + 5
            lift = ((anchor - row_max) * math.log2(math.e) - 5).exp2()
        else:
            # Each 128-token tile carries a binary scale into both PV and P·1.
            tile_exp = (peak * math.log2(math.e)).floor()
            tile_exp = torch.where(peak.isfinite(), tile_exp, 0)
            exponent = tile * math.log2(math.e) - tile_exp + 5
            lut = torch.arange(tile.shape[-1], device=tile.device) % 4 < 2
            exponent = torch.where(lut, (exponent * 32).round() / 32, exponent)
            advance = peak.isfinite() & (tile_exp > block_anchor + 64)
            rebases += (advance & (block_anchor > -(2.0**24))).sum()
            block_anchor = torch.where(advance, tile_exp + 64, block_anchor)
            scaled_exp = block_anchor + (tile_exp - block_anchor).clamp_min(-126)
            lift = (scaled_exp - row_max * math.log2(math.e) - 5).exp2()
            lift = torch.where(peak.isfinite(), lift, 0)
        weight = exponent.exp2()
        rounded = quantize_weight(weight, "e4m3")
        numerator += (rounded @ value[:, i * 128 : (i + 1) * 128]) * lift
        mass = rounded if heads == 128 else weight
        denominator += mass.sum(-1, keepdim=True) * lift
    return numerator / denominator.clamp_min(1e-30), growth, int(rebases)


def batch_reference(args, sl):
    q, kv, blocks, tables, requests, pos, _ = args
    ids = blocks[sl]
    offsets = torch.arange(16, device=q.device)
    valid = (ids[:, :, None] >= 0) & (16 * ids[:, :, None] + offsets <= pos[sl, None, None])
    pages = tables[requests[sl, None].long(), ids.clamp_min(0).long()].long()
    physical = (pages[:, :, None] * 16 + offsets).flatten(1)
    k = kv.view(torch.uint8)[physical].view(kv.dtype)
    query = q[sl]
    rows, heads, _ = query.shape
    scores = query.float() @ k.float().transpose(1, 2)
    scores *= 1 / 16
    scores.masked_fill_(~valid.flatten(1)[:, None, :], -torch.inf)
    value = k[:, :, 64:].float()
    p = scores.softmax(-1).nan_to_num(0.0)
    exact = p @ value
    magnitude = p @ value.abs()
    fp8, growth, rebases = quantized_p(scores, value, heads)
    return Reference(exact, magnitude, fp8), growth, rebases


def qualify(args, case, gain=1.25):
    q, *_, out = args
    ref_rows = [0, len(q) // 2, len(q) - 1]
    direct = reference_rows(args, 16, ref_rows)
    totals = {}
    legacy = 0.0
    growth = 0
    rebases = 0
    for start in range(0, len(q), 32):
        sl = slice(start, start + 32)
        ref, changes, batch_rebases = batch_reference(args, sl)
        rebases += batch_rebases
        growth += changes
        for j, r in enumerate(ref_rows):
            if start <= r < start + 32:
                # Compaction can change the last few bits in the FP32 PV
                # reduction.
                for name in ("exact", "magnitude"):
                    torch.testing.assert_close(
                        getattr(ref, name)[r - start],
                        getattr(direct, name)[j],
                        atol=3e-5,
                        rtol=1e-4,
                    )
        metrics = evaluate(out[sl], ref, require_signal=True)
        for key, v in metrics.items():
            totals[key] = (
                max(totals.get(key, 0), v) if key.startswith("max_") else totals.get(key, 0) + v
            )
        rounded = ref.exact.bfloat16().float()
        err = (out[sl].float() - rounded).norm(dim=-1) / rounded.norm(dim=-1).clamp_min(1e-30)
        legacy = max(legacy, err.max().item())
    totals["max_unconditional_l2"] = legacy
    totals["growth_transitions"] = growth
    if q.shape[1] == 128:
        totals["noninitial_anchor_changes"] = rebases
    if case in ("rms_growth", "zero_trigger", "one", "ten_pct", "all"):
        changed_rows = {
            "rms_growth": len(q),
            "zero_trigger": 0,
            "all": len(q),
            "one": 1,
            "ten_pct": (len(q) + 9) // 10,
        }[case]
        assert growth == changed_rows * q.shape[1] * (15 if case == "rms_growth" else 1)
    if case == "staggered":
        assert growth == len(q) * (q.shape[1] // 16) * 15
    if case.startswith("gain_"):
        rows, heads = q.shape[:2]
        changed = {
            "gain_zero": 0,
            "gain_one": 1,
            "gain_ten_pct": (rows + 9) // 10,
            "gain_all": rows,
        }
        expected = (
            rows * (heads + 14 * (heads // 16))
            if case == "gain_staggered"
            else heads * changed[case]
        )
        assert growth == expected
        if heads == 128:
            if gain == 1.25:
                assert rebases == 0
            elif gain == 1.75:
                expected_rebases = (
                    rows * (heads // 16) * 15 if case == "gain_staggered" else heads * changed[case]
                )
                assert rebases == expected_rebases
    return totals


def draw_activations(args, distribution, seed=29481):
    """No released gamma was available. Use a deterministic near-one gain profile."""
    generator = torch.Generator(device=args[0].device).manual_seed(seed)
    gamma = torch.linspace(0.875, 1.125, 256, device=args[0].device)
    for tensor in args[:2]:
        for chunk in tensor.view(-1, 256).split(8192):
            values = torch.randn(chunk.shape, device=chunk.device, generator=generator)
            if distribution == "rmsnorm":
                values *= values.square().mean(-1, keepdim=True).rsqrt()
                values *= gamma
            elif distribution != "unit_normal":
                raise ValueError(distribution)
            chunk.copy_(values)


def make_cases(rows, context, heads, gain=1.25):

    args = make_inputs(rows, context, heads, 256, 192, 16, 128, 0)
    q, kv, ids, tab, _, pos, _ = args
    stripes = torch.arange(128, device=q.device) // 8
    last_group = ((pos // 16)[:, None] - stripes) // 16
    ids.copy_(torch.minimum(ids // 16, last_group) * 16 + stripes)
    draw_activations(args, "rmsnorm")
    original_q = q.clone()
    original_k = kv.clone()

    def install(case):
        q.copy_(original_q)
        kv.copy_(original_k)
        if case == "unit_normal":
            draw_activations(args, "unit_normal")
        elif case != "normal":
            # Controlled workloads keep physical addresses fixed across cases.
            stripe = torch.arange(tab.shape[1], device=q.device) % 16
            if case.startswith("gain_"):
                # Center each vector on zero. Applying the test gain to a vector
                # of unit RMS makes both signs exactly representable in E4M3.
                channel = torch.arange(256, device=q.device)
                base = gain * (1 - 2 * (channel % 2))
                if case == "gain_staggered":
                    group = torch.arange(16, device=q.device)[:, None]
                    signs = base * torch.where(channel // 16 == group, -1.0, 1.0)
                    q.copy_(signs[torch.arange(heads, device=q.device) % 16])
                    signs[0] = -base
                    keys = signs[stripe]
                else:
                    q.copy_(gain * (1 - 2 * ((channel // 2) % 2)))
                    if case == "gain_one":
                        q[rows // 2].copy_(base)
                    elif case == "gain_ten_pct":
                        q[::10].copy_(base)
                    elif case == "gain_all":
                        q.copy_(base)
                    elif case != "gain_zero":
                        raise ValueError(case)
                    keys = torch.where(stripe[:, None] < 8, -base, base)
                kv.view(torch.uint8).view(-1, 16, 256)[tab[0].long()] = keys.to(kv.dtype).view(
                    torch.uint8
                )[:, None, :]
            elif case == "staggered":
                # Sixteen orthogonal unit-RMS sign vectors. Every warp sees a
                # fresh head cross the rescale threshold on each later tile.
                indices = torch.arange(256, device=q.device)
                words = torch.arange(16, device=q.device)[:, None] & indices[None, :]
                parity = words ^ (words >> 2)
                parity = (parity ^ (parity >> 1)) & 1
                signs = (1 - 2 * parity).to(kv.dtype)
                q.copy_(
                    signs.view(torch.uint8)[torch.arange(heads, device=q.device) % 16].view(q.dtype)
                )
                kv.view(torch.uint8).view(-1, 16, 256)[tab[0].long()] = signs.view(torch.uint8)[
                    stripe, None, :
                ]
            elif case == "rms_growth":
                q.fill_(1)
                channel = torch.arange(256, device=q.device)
                vals = torch.where(channel[None, :] < 17 * stripe[:, None], 1.0, -1.0)
                kv.view(torch.uint8).view(-1, 16, 256)[tab[0].long()] = vals.to(kv.dtype).view(
                    torch.uint8
                )[:, None, :]
            else:
                # Neutral heads have zero dot against the controlled rotary
                # prefix. Active heads move from -8 to +8 on tile eight.
                # All queries have unit RMS. The value suffix remains random.
                q.zero_()
                q[:, :, :64:2].fill_(2)
                q[:, :, 1:64:2].fill_(-2)
                if case == "one":
                    q[rows // 2, :, :64].fill_(2)
                elif case == "ten_pct":
                    q[::10, :, :64].fill_(2)
                elif case == "all":
                    q[:, :, :64].fill_(2)
                elif case != "zero_trigger":
                    raise ValueError(case)
                vals = torch.where(stripe < 8, -1.0, 1.0)
                kv.view(torch.uint8).view(-1, 16, 256)[tab[0].long(), :, :64] = vals.to(
                    kv.dtype
                ).view(torch.uint8)[:, None, None]

    return args, install


TARGETS = {
    16: [
        (512, 65536),
        (2048, 133120),
        (8093, 24549),
        (8093, 48936),
        (8093, 96240),
        (8093, 170148),
        (2761, 94571),
        (2752, 184992),
    ],
    128: [
        (512, 65536),
        (2048, 133120),
        (8192, 24576),
        (8192, 48000),
        (8192, 90112),
        (8192, 172032),
        (2695, 95232),
        (2752, 184864),
    ],
}
CASES = ("normal", "one", "ten_pct", "all", "rms_growth", "unit_normal", "zero_trigger")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("heads", type=int, choices=[16, 128])
    p.add_argument("out", type=Path)
    p.add_argument("--module", help="Alternate FA4 package for independent comparison")
    p.add_argument(
        "--cases",
        nargs="+",
        choices=(
            *CASES,
            "staggered",
            "gain_zero",
            "gain_one",
            "gain_ten_pct",
            "gain_all",
            "gain_staggered",
        ),
        default=(*CASES, "staggered"),
    )
    p.add_argument(
        "--match-tp8",
        action="store_true",
        help="Run the six TP8 trace medians at this head count for a matched geometry comparison",
    )
    p.add_argument("--gain", type=float, choices=(1.25, 1.75), default=1.25)
    p.add_argument("--limit", type=int)
    p.add_argument("--repeats", type=int, default=7)
    opts = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    heads = opts.heads
    if opts.module:
        build = importlib.import_module(opts.module).make_launch
    elif heads == 16:
        from profiling.runners.attention.sparse_shared_kv_mqa_attention import (
            make_umma_launch as build,
        )
    else:
        from profiling.runners.attention.sparse_shared_kv_fa4 import make_launch as build
    cases = opts.cases
    failures = []
    with opts.out.open("w", newline="") as f:
        writer = None
        targets = TARGETS[16][2:] if opts.match_tp8 else TARGETS[heads]
        for rows, end in targets[: opts.limit]:
            args, install = make_cases(rows, end, heads, opts.gain)
            launch = build(args, 16)
            results = {}
            windows = {case: [] for case in cases}
            for case in cases:
                install(case)
                launch()
                metrics = qualify(args, case, opts.gain)
                metrics["checked_heads"] = metrics.pop("heads")
                results[case] = dict(
                    heads=heads, rows=rows, end_context=end, case=case, score_mode="fp32", **metrics
                )
                print(
                    "QA",
                    rows,
                    end,
                    case,
                    metrics["primary_fail"],
                    metrics["secondary_fail"],
                    metrics["max_unconditional_l2"],
                    flush=True,
                )
            for rep in range(opts.repeats):
                for i in range(len(cases)):
                    case = cases[(i + rep) % len(cases)]
                    if any(
                        results[case][k] for k in ("primary_fail", "secondary_fail", "zeroed_heads")
                    ):
                        continue
                    install(case)
                    windows[case].append(cold_us(launch))
            for case in cases:
                times = windows[case]
                if not times:
                    failures.append((rows, end, case))
                record = dict(
                    **results[case],
                    median_us=statistics.median(times) if times else "",
                    windows_us=" ".join(f"{v:.4f}" for v in times),
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=record)
                    writer.writeheader()
                writer.writerow(record)
            f.flush()
    if failures:
        raise SystemExit(f"Prefill qualification failed for {failures}")


if __name__ == "__main__":
    main()
