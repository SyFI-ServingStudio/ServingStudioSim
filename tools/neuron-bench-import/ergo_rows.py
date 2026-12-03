"""Seed profile.db with the Neuron rows of Amazon Ergo (FP8 experts) on Trainium2 LNC2 cores.

Every cell the `ergo_neuron_fp8` arch can ask for, at world 64 and attn_tp in {4, 8, 16, 32, 64}:

- compute kinds (`gqa_proj`, `gqa_decode`, `gqa_prefill`, `moe_partial`, `dense_ffn_partial`,
  `lm_head`, `embed`), backend ``neuron_est``: a Trainium2 LNC2 roofline (`estimate`) whose
  efficiencies are calibrated on the GLM-5.3-Flash rows the glm5-trn2 engine measured (see
  CALIBRATION); ``backend_version`` ``est:roofline`` (``verified = 0``);
- collectives the GLM rows do not cover (64 ranks over the world; 16 ranks one core per chip),
  backend ``neuron_cc``: scaled from the measured 32- / 8-rank rows (``derived:ergo-scale``).

Measured Ergo rows (`--bench FILE.jsonl`, the ergo-trn2 kernel benches; schema in
ergo-trn2 docs/INTERFACES.md "Simulator rows") replace the estimate of the same cell
(``imported:<file>:<line>``, ``verified = 1``) and rescale the estimates of the same series
(kind + config) by the measured / estimated ratio, interpolated log-log over the first shape
axis (``est:scaled(n=..)``). ``--report`` writes the measured / estimated table per kind.

    uv run --no-sync python tools/neuron-bench-import/ergo_rows.py [--bench x.jsonl ...] \\
        [--report doc/pr/trn2-ergo/l1_coverage.json] [--db profiling/profile.db] [--dry-run]
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from import_bench import ImportRow, insert, jsonl  # noqa: E402

# ── model (Amazon-FMR/Ergo config.json) ──────────────────────────────────────
H = 8192
HEADS, KV_HEADS, HD = 64, 8, 128
WINDOW = 512
EXPERTS, TOPK, MOE_I, SHARED_I, DENSE_I = 256, 8, 4096, 8192, 32768
VOCAB = 262144
WORLD = 64
TPS = (4, 8, 16, 32, 64)
CPS_C1 = (2, 4, 8, 16)

# ── Rust grids (simulator/src/timing/kernels/neuron_grid.rs) ─────────────────
TOKENS = [1 << i for i in range(14)]
GQA_ROWS = [1 << i for i in range(16)]
DECODE_ROWS = [1 << i for i in range(11)]
CHUNK = [128, 256, 512, 1024, 2048, 4096, 8192]
GQA_CONTEXT = [128, 512, 1024, 2048, 4096, 8192, 32768, 65536, 131072, 262144, 524288, 1048576]
FFN_ROWS = [1 << i for i in range(17)]  # FFN_ROWS_FINE
HEAD_ROWS = [1 << i for i in range(11)]  # Rust HEAD_ROWS

# ── Trainium2 LNC2 core (gpu/spec.json Trainium2-LNC2) ───────────────────────
PEAK_BF16 = 158e12
HBM = 725e9  # 2.9 TB/s per chip / 4

# CALIBRATION (GLM-5.3-Flash rows measured by glm5-trn2, profile.db at sim b1b91185, times the
# R18 service fit's kind_time_scale, without the region/prefill device factors which the arch
# applies on top):
# - decode MoE: moe_partial dense_local at 32 rows, 1.195 ms x 0.3945 = 0.471 ms for 227 MB of
#   FP8 expert weights -> 482 GB/s = 0.66 of HBM;
# - dense BF16-activation GEMM: dense_ffn_partial at 16384 rows, 155 GFLOP in 3.0 ms = 0.33 of
#   the BF16 peak; lm_head at 256 rows, 162 GFLOP in 2.39 ms = 0.43 -> 0.35;
# - weight-streaming GEMV (lm_head at 1 row): 79 MB in 0.225 ms -> 0.49 of HBM;
# - smallest region rows ~0.05 ms -> per-call floor.
# Not calibrated (no GLM equivalent): GQA flash attention (PE 0.35 prefill, HBM 0.5 decode).
# GLM's measured *prefill* MoE (cte_hybrid, FP8 upcast in-graph) reached only ~0.15 of the BF16
# peak; a what-if `moe_partial@1024=2.3` reproduces that level on Ergo.
EFF_HBM_EXPERT = 0.66
EFF_HBM_WEIGHT = 0.55
EFF_HBM_KV = 0.5
EFF_PE_GEMM = 0.35
EFF_PE_ATTN = 0.35
FLOOR_MS = 0.05
BF16, FP32 = 2, 4


def _t(flops: float, nbytes: float, pe_eff: float, hbm_eff: float, floor: float = FLOOR_MS):
    pe = flops / (pe_eff * PEAK_BF16)
    mem = nbytes / (hbm_eff * HBM)
    return max(pe, mem) * 1e3 + floor


def touched_experts(n_rows: int, local: int) -> float:
    """Expected max over the world's ranks of the local experts that receive >= 1 route."""
    p = 1.0 - (1.0 - TOPK / EXPERTS) ** n_rows  # one expert touched
    ranks = EXPERTS // local
    # P(max <= k) = P(Binom(local, p) <= k) ** ranks
    cdf, out, prev = 0.0, 0.0, 0.0
    for k in range(local + 1):
        cdf += math.comb(local, k) * p**k * (1 - p) ** (local - k)
        cur = min(cdf, 1.0) ** ranks
        out += k * (cur - prev)
        prev = cur
    return out


def key_visits(t: int, c: int, window: int) -> tuple[float, float]:
    """(query-key pairs, distinct keys read) of T new rows at the end of a C-token context."""
    c = max(c, t)
    if window:
        lo, hi, w = c - t + 1, c, window
        if hi <= w:
            pairs = (lo + hi) * t / 2
        elif lo >= w:
            pairs = t * w
        else:
            pairs = (lo + w) * (w - lo + 1) / 2 + (hi - w) * w
        return pairs, min(c, t + window)
    return t * (c - t) + t * (t + 1) / 2, c


# ── measured fits (ergo-trn2 kernel benches) ─────────────────────────────────
# Attention: docs/perf/attention.md (ergo-trn2 jobs j10 / j15, commit 02a718dc / a81a9c4c), per rank and layer:
#   global decode block c0(tq) + 1.39 B ctx / 1e6 ms; CP partial attention 0.03 + 1.39 B ctx / 1e6;
#   local decode block c0(tq) + 0.0021 B; global prefill core 0.09 + k1 T P / 1e9 + k2 T^2 / 2e9;
#   local prefill core ~0.29 / 0.15 / 0.04 ms per 1k tokens (tq 8 / 4 / 1); prefill qkv 0.24 ms/1k, o_proj
#   0.12 ms/1k, kv_write 0.022 ms/1k at tq 8.
# MoE: docs/INTERFACES.md "Measured kernel times" (jobs j7 / j13 / j14, v2 expert_ffn): a call = 16 us + per work
#   item (one local expert x <= 32 rows: 143 us at I_l 4096; x 128-row tile: 173 us).
DEC_C0 = {8: 0.084, 4: 0.065, 2: 0.058, 1: 0.052}       # global decode block constant (proj + launch)
LOC_C0 = {8: 0.098, 4: 0.076, 2: 0.067, 1: 0.056}       # local decode block constant
PRE_K = {8: (66.2, 41.6), 4: (34.5, 21.8), 2: (20.0, 16.0), 1: (10.2, 13.8)}
LOC_PRE = {8: 0.29, 4: 0.15, 2: 0.08, 1: 0.04}          # ms per 1k tokens
CP_PARTIAL_C = 0.03
GLOBAL_DEC_SLOPE = 0.91  # decode_gather v4 (j72, attention.md): ~560 GB/s of KV; was 1.39 (nkilib, j10/j15)
PROJ_C0 = {tq: DEC_C0[tq] - CP_PARTIAL_C for tq in DEC_C0}
MOE_CALL, MOE_ITEM_DEC, MOE_ITEM_128 = 0.016, 0.143, 0.158  # j14 decode, j17 prefill tiles
# per expert-TP width I_l: (t_call, t_item <= 32 rows, t_item 128-row tile) ms (INTERFACES j14/j17; 128-row tiles
# measured at 4096 and 1024, others scaled by I_l with the 1024 point's overhead)
MOE_ITEMS = {4096: (0.070, 0.1455, 0.174),  # j106: 142-149 us per active expert (q-blocked down)
              # decode ~70 us base + 155 us/item; prefill 166-182 us/128-row item (j74)
             2048: (0.075, 0.082, 0.105), 1024: (0.075, 0.056, 0.066),  # j84: ETP base 40-110 us
            
             512: (0.045, 0.037, 0.045),  # j106: 37 us/item + ~45 us fixed per layer in one region
             256: (0.018, 0.0213, 0.026), 64: (0.020, 0.0184, 0.020)}
# BF16 shard calls (j17, T <= 32): I_l 128 -> 48 us, 512 -> 69 us, 2048 -> 166 us
BF16_SMALL = {128: 0.048, 512: 0.069, 2048: 0.166}
GEMM_TFS = 145e12   # plain BF16 GEMM on one LNC2 core (attention.md)
DMA_BPS = 650e9     # HBM->SBUF with 8 KiB runs (INTERFACES.md j14)


def _moe_routed_ms(n: int, local: int, inter: int = 4096, samples: int = 300) -> float:
    """Busiest core of the world: 16 us + its items, uniform top-8 routing (Monte Carlo, fixed seed)."""
    import random
    rng = random.Random(1234 + n)
    samples = max(40, samples * 4 // local)
    ranks = EXPERTS // local  # EP groups (an expert-TP group's ranks all run the group's experts)
    p = TOPK / EXPERTS
    call, it_dec, it_128 = MOE_ITEMS[inter]
    tot = 0.0
    for _ in range(samples):
        worst = 0.0
        for _r in range(ranks):
            t = 0.0
            for _e in range(local):
                if n * p < 30:
                    r = sum(1 for _ in range(n) if rng.random() < p) if n < 400 else int(rng.gauss(n * p, (n * p * (1 - p)) ** 0.5) + 0.5)
                else:
                    r = max(0, int(rng.gauss(n * p, (n * p * (1 - p)) ** 0.5) + 0.5))
                if r == 0:
                    continue
                t += it_dec if r <= 32 else math.ceil(r / 128) * it_128
            worst = max(worst, t)
        tot += worst
    if n > 256 and inter == 4096:
        call = 0.100  # j74 prefill call overhead
    return call + tot / samples


_MOE_CACHE: dict = {}


def _tq(a):
    return min(8, max(1, a["num_q_heads"]))


def estimate(kind: str, a: dict) -> tuple[float, float, float]:
    """(time_ms, flops, bytes) of one call on one rank; see `source()` for what each rests on."""
    if kind == "gqa_proj":
        n, qh, kvh = a["num_tokens"], a["num_q_heads"], a["num_kv_heads"]
        w = (qh + 2 * kvh) * HD * H + qh * HD * H
        flops = 2 * n * w
        nbytes = w * BF16 + n * H * BF16 * 3
        per_k = 0.24 * (qh + 2) / 10 + 0.12 * qh / 8 + 0.022  # ms per 1k rows (qkv + o_proj + kv write)
        c0 = PROJ_C0.get(qh, PROJ_C0[1] * max(qh, 1))
        return c0 + per_k * n / 1000.0, flops, nbytes
    if kind in ("gqa_decode", "gqa_prefill"):
        qh, kvh, win, c = a["num_q_heads"], a["num_kv_heads"], a["window"], a["context_len"]
        tq = _tq(a)
        if kind == "gqa_decode":
            b = a["batch_size"]
            keys = min(c, win) if win else c
            flops = 4 * b * keys * qh * HD
            nbytes = b * keys * kvh * HD * 2 * BF16
            if win:
                t = (LOC_C0[tq] - PROJ_C0[tq]) + 0.0021 * b
            else:
                t = CP_PARTIAL_C + GLOBAL_DEC_SLOPE * b * c / 1e6 * kvh
            return t, flops, nbytes
        t_rows = a["num_tokens"]
        pairs, read = key_visits(t_rows, c, win)
        flops = 4 * pairs * qh * HD
        nbytes = read * kvh * HD * 2 * BF16
        if win:
            t = LOC_PRE[tq] * t_rows / 1000.0 + 0.02
        else:
            k1, k2 = PRE_K[tq]
            p = max(c - t_rows, 0)
            t = 0.09 + k1 * t_rows * p / 1e9 + k2 * t_rows**2 / 2e9
        return t, flops, nbytes
    if kind == "moe_partial":
        n, le, inter, sh = (a["num_tokens"], a["local_experts"], a["intermediate_size"],
                            a["shared_intermediate_size"])
        key = (n, le, inter)
        if key not in _MOE_CACHE:
            _MOE_CACHE[key] = _moe_routed_ms(n, le, inter)
        routed = _MOE_CACHE[key]
        own = math.ceil(n / WORLD)
        # router on own rows (fp32-exact BF16 GEMM) + shared-expert 1/world column shard over all rows (BF16)
        r_fl = 2 * own * H * EXPERTS
        s_w = 2 * H * sh
        s_fl = 2 * n * s_w
        shared = 0.0
        if sh:
            shared = max(BF16_SMALL.get(sh, 0.048), s_fl / GEMM_TFS * 1e3 + 0.02)
        extra = shared + 0.015  # router 14-16 us measured (lead 2026-12-02)
        # option-A prefill combine: route_owner_sum 2.0 ms per 2048 owned tokens per core (j74),
        # owners spread over the world
        extra += 2.0 * (n / WORLD) / 2048 if n > 256 else 0.0
        flops = 2 * n * TOPK * le / EXPERTS * 2 * H * inter + r_fl + s_fl
        nbytes = le * 2 * H * inter + s_w * BF16
        return routed + extra, flops, nbytes
    if kind == "dense_ffn_partial":
        n, inter = a["num_tokens"], a["intermediate_size"]
        w = 2 * H * inter
        flops = 2 * n * w
        nbytes = w * BF16 + n * H * BF16 * 2 + n * inter * BF16
        small = BF16_SMALL.get(inter, 0.0)  # measured T <= 32 call (j17)
        return max(small, max(flops / GEMM_TFS, nbytes / DMA_BPS) * 1e3 + 0.02), flops, nbytes
    if kind == "lm_head":
        n, v = a["num_tokens"], a["vocab_size"]
        flops = 2 * n * H * v
        nbytes = v * H * BF16 + n * v * FP32
        return max(flops / GEMM_TFS, nbytes / DMA_BPS) * 1e3 + 0.03, flops, nbytes
    if kind == "embed":
        n = a["num_tokens"]
        nbytes = n * H * BF16 * 2 + n * 8
        return nbytes / (0.5 * DMA_BPS) * 1e3 + 0.02, 0.0, nbytes
    raise KeyError(kind)


def source(kind: str, a: dict) -> str:
    """Provenance tag of an estimate row: `fit:<jobs>` = a fit of ergo-trn2 device measurements at these
    shapes' kernel; `est:roofline` = Trainium2 roofline at measured GEMM / DMA rates."""
    if kind in ("gqa_decode", "gqa_prefill"):
        return "fit:attn-j10-j15-j72"
    if kind == "gqa_proj":
        return "fit:attn-j10"
    if kind == "moe_partial":
        return "fit:moe-j14-j17-j74-j84+router"
    if kind == "dense_ffn_partial" and a["intermediate_size"] in BF16_SMALL:
        return "fit:moe-j17(T<=32)+est:roofline"
    return "est:roofline"


def cells():
    """(kind, args) of every compute cell, all layouts."""
    for tp in TPS:
        qh, kvh = HEADS // tp, max(KV_HEADS // tp, 1)
        for n in GQA_ROWS:
            yield "gqa_proj", dict(
                num_tokens=n, hidden_size=H, num_q_heads=qh, num_kv_heads=kvh, head_dim=HD,
                dtype="bf16", weight_dtype="bf16",
            )
        for win in (WINDOW, 0):
            for c in GQA_CONTEXT:
                for b in DECODE_ROWS:
                    yield "gqa_decode", dict(
                        batch_size=b, context_len=c, num_q_heads=qh, num_kv_heads=kvh,
                        head_dim=HD, window=win, dtype="bf16",
                    )
                for t in CHUNK:
                    yield "gqa_prefill", dict(
                        num_tokens=t, context_len=c, num_q_heads=qh, num_kv_heads=kvh,
                        head_dim=HD, window=win, dtype="bf16",
                    )
        inters = {DENSE_I // WORLD, -(-DENSE_I // tp), -(-SHARED_I // tp)}
        for inter in sorted(inters):
            for n in FFN_ROWS:
                yield "dense_ffn_partial", dict(
                    num_tokens=n, hidden_size=H, intermediate_size=inter, dtype="bf16",
                    weight_dtype="bf16",
                )
    for vl in sorted({-(-VOCAB // t) for t in TPS + (WORLD,)}):
        for n in HEAD_ROWS:
            yield "lm_head", dict(num_tokens=n, hidden_size=H, vocab_size=vl, hc_mult=1, dtype="bf16")
        for n in TOKENS:
            yield "embed", dict(num_tokens=n, hidden_size=H, vocab_size=vl, hc_mult=1, dtype="bf16")
    for etp in (1, 2, 4, 8, 16, 64):
        for sh in (SHARED_I // WORLD, 0):
            for n in FFN_ROWS:
                yield "moe_partial", dict(
                    num_tokens=n, hidden_size=H, num_experts=EXPERTS, top_k=TOPK,
                    local_experts=EXPERTS // (WORLD // etp), intermediate_size=MOE_I // etp,
                    shared_intermediate_size=sh, dtype="bf16", weight_dtype="fp8_e4m3",
                )


def comm_rows():
    """64-rank (c4) and 16-rank (c1) collectives scaled from the measured trn2-flashnext rows."""
    from families import collectives

    meas = {}
    for r in collectives.rows(HERE / "data" / "trn2_flashnext_collectives.jsonl"):
        meas[(r.kind, r.args["num_gpus"], r.args["fabric"], r.args["message_size_bytes"])] = r
    out = []
    for op in ("all_gather", "reduce_scatter"):
        for (src_n, dst_n, fab) in ((32, 64, "neuron_c4"), (8, 16, "neuron_c1")):
            lat = meas[(op, src_n, fab, 16384)].time_ms
            for (k, n, f, m), r in meas.items():
                if (k, n, f) != (op, src_n, fab):
                    continue
                if op == "all_gather":
                    t = lat * 1.25 + (r.time_ms - lat) * (dst_n - 1) / (src_n - 1)
                else:
                    t = r.time_ms * 1.25
                args = dict(num_gpus=dst_n, message_size_bytes=m, dtype="bf16", fabric=fab)
                out.append(
                    ImportRow(op, "neuron_cc", args, t, "derived:ergo-scale",
                              bytes=collectives.bus_bytes(op, dst_n, m), comm=True)
                )
    return out


# j85 collectives (ergo-trn2 INTERFACES "Rank maps for collectives"; us at per-rank input bytes). Keys use the sim's
# fabric naming: (op, ranks, fabric). tp8_s4 = one core per chip over 8 chips -> (8, neuron_c1); cp4_s16 = stride-16
# CP4 across 4 chips -> (4, neuron_c1). Cells: log-log interpolation, constant below / linear in bytes above.
J85 = {
    ("all_gather", 8, "neuron_c1"): [(65536, 45.9), (4194304, 631.0)],
    ("reduce_scatter", 8, "neuron_c1"): [(131072, 50.0), (1048576, 65.7)],
    ("all_gather", 4, "neuron_c1"): [(16384, 29.2), (1048576, 94.7)],
    ("reduce_scatter", 4, "neuron_c1"): [(262144, 38.4)],
}
COMM_BYTES = [16384, 262144, 1048576, 4194304, 16777216]


def _j85(points, m):
    pts = sorted(points)
    if m <= pts[0][0]:
        return pts[0][1]
    if m >= pts[-1][0]:
        if len(pts) == 1:
            return pts[0][1] * max(1.0, (m / pts[0][0]) ** 0.3)
        return pts[-1][1] * m / pts[-1][0] if m > pts[-1][0] * 4 else pts[-1][1] * (m / pts[-1][0]) ** 0.8
    return _interp(pts, m)


def j85_rows():
    from families import collectives
    out = []
    for (op, n, fab), pts in J85.items():
        for m in COMM_BYTES:
            args = dict(num_gpus=n, message_size_bytes=m, dtype="bf16", fabric=fab)
            out.append(ImportRow(op, "neuron_cc", args, _j85(pts, m) / 1000.0, "imported:j85",
                                 bytes=collectives.bus_bytes(op, n, m), comm=True))
    return out


AXIS = {"gqa_decode": "batch_size", "gqa_prefill": "num_tokens"}


def _series(kind, args):
    x = AXIS.get(kind, "num_tokens")
    rest = {k: v for k, v in args.items() if k != x}
    return x, json.dumps(rest, sort_keys=True)


def _interp(points, x):
    pts = sorted(points)
    xs = [p[0] for p in pts]
    if x <= xs[0]:
        return pts[0][1]
    if x >= xs[-1]:
        return pts[-1][1]
    i = bisect.bisect_left(xs, x)
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    f = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
    return math.exp(math.log(y0) + f * (math.log(y1) - math.log(y0)))


def bench_rows(paths):
    """Measured rows: {kind, impl?, args..., device_ms} lines (see INTERFACES.md)."""
    out = []
    for path in paths:
        for line, r in jsonl(Path(path)):
            ms = r.get("device_ms")
            if r.get("error") or not ms or float(ms) <= 0:
                continue
            kind = r["kind"]
            args = dict(r["args"])
            out.append(ImportRow(kind, "neuron_est", args, float(ms),
                                 f"imported:{Path(path).name}:{line}"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", action="append", default=[])
    ap.add_argument("--db", type=Path, default=ROOT / "profiling" / "profile.db")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    est = {}
    for kind, args in cells():
        t, fl, nb = estimate(kind, args)
        r = ImportRow(kind, "neuron_est", args, t, source(kind, args), flops=fl, bytes=nb)
        est[r.key] = r
    measured = {r.key: r for r in bench_rows(a.bench)}
    # ratio series from measured cells
    ratios = defaultdict(list)
    for key, m in measured.items():
        e = est.get(key)
        if e is None:
            e_t = estimate(m.kind, m.args)[0]
        else:
            e_t = e.time_ms
        x, s = _series(m.kind, m.args)
        ratios[(m.kind, s)].append((m.args[x], m.time_ms / e_t))
    rows = []
    for key, e in est.items():
        if key in measured:
            m = measured[key]
            rows.append(ImportRow(m.kind, m.backend, m.args, m.time_ms, m.source,
                                  flops=e.flops, bytes=e.bytes))
            continue
        x, s = _series(e.kind, e.args)
        pts = ratios.get((e.kind, s))
        if pts:
            f = _interp(pts, e.args[x])
            rows.append(ImportRow(e.kind, e.backend, e.args, e.time_ms * f,
                                  f"est:scaled(n={len(pts)})", flops=e.flops, bytes=e.bytes))
        else:
            rows.append(e)
    rows.extend(m for k, m in measured.items() if k not in est)
    rows.extend(comm_rows())
    rows.extend(j85_rows())
    counts = insert(rows, a.db, a.dry_run)
    summary = defaultdict(lambda: defaultdict(int))
    for r in rows:
        origin = r.source.split(":")[0] + ":" + r.source.split(":")[1].split("(")[0]
        summary[f"{r.kind}:{r.backend}"][origin] += 1
    for k, v in sorted(summary.items()):
        print(f"{k:32s} " + "  ".join(f"{o} {n}" for o, n in sorted(v.items())))
    print(f"{'(dry run) ' if a.dry_run else ''}{sum(counts.values())} rows -> {a.db}")
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps({"kinds": {k: dict(v) for k, v in sorted(summary.items())},
                                        "bench": a.bench}, indent=1) + "\n")


if __name__ == "__main__":
    main()
