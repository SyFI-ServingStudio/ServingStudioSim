"""Combine source-window denominators and EP1-only slot ledgers at matched speeds."""

from collections import defaultdict
import datetime
import math
from functools import lru_cache
from common import *
from accounting import D, weights, category, useful, CFG
import numpy as np

DEN = 64 * 7200000
LABEL = "ESTIMATED EP64"


def j(path):
    return json.loads(path.read_text())


def utc(p):
    return datetime.datetime.fromtimestamp(p.stat().st_mtime, datetime.timezone.utc).isoformat()


def realblocks(src, out, r):
    s = j(next((src / "raw/cost_manifest").glob("*.json")))["sections"][0]
    u = j(out / "usage.json")
    n = int(r["exact_window_output_tokens"])
    result = np.array(u["slot_ms"]) @ weights(s) * 64 / n
    wait = float(r["gpu_ms_output"]) - sum(result)
    assert wait >= -3e-5, (src, wait)
    result[-1] = max(0.0, wait)
    return result


def capacity(r):
    cfg = next(
        c
        for c in records(SOURCE / "capacity.csv")
        if c["layout"] == r["layout"] and c["ep"] == "64" and c["seq_len"] == "131072"
    )
    # Per independent target KV pool. TP attention replicates MQA KV on each
    # member. Owner/DP has one private pool per rank.
    phys_mult = 64 / int(cfg["pools"])
    bpt = float(cfg["target_bytes_per_request_per_gpu"]) / 131072
    assert 18000 < bpt < 19500
    return float(r["target_KV_GB"]) * 64 * 1e9, phys_mult, bpt


def endpoint(r, copies, docs):
    src = runpath(r)
    out = path_for(r)
    p = out / f"price{copies}"
    audit = j(p / "usage.json")
    n = int(r["exact_window_output_tokens"]) * copies
    sec = j(p / "manifest.json")["sections"][0]
    coef = weights(sec)
    slots = np.asarray(audit["slot_ms"])
    ideal, near, outside = slots.T @ coef / n
    assert math.isclose(sum(ideal), audit["total_ms"] / n, rel_tol=3e-6)
    assert ideal[D.index("comm")] == 0 and ideal[-1] == 0
    real = realblocks(src, out, r) if copies == 1 else None
    w = audit["weight"]
    gf = sum(useful(audit["geo"]).values()) / 1e9 / n
    cap, mult, bpt = capacity(r)
    need = audit["sum_kv_tokens"] / w * bpt
    draft = audit["sum_draft_tokens"] / w * 20480 if int(r["k"]) else 0.0
    key = str(src.relative_to(SOURCE))
    base = dict(
        trace=r["trace"],
        k=int(r["k"]),
        layout=r["layout"],
        concurrency=int(r["concurrency"]),
        copies=copies,
        run=key,
        source_sha256=sha(src / "metrics.json"),
        source_mtime=utc(src / "metrics.json"),
        real_timing=LABEL if copies == 1 else "",
        ideal_timing="单卡 B200 EP1",
        eligible=eligible(r),
        draft_fits=r["draft_fits"],
        actual_output_tokens=n,
        source_output_tokens=int(r["exact_window_output_tokens"]),
        window_steps=audit["nsteps"],
        weighted_steps=w,
        mixed_pct=100 * audit["mixed"] / w,
        req_step=audit["sum_req"] / w,
        rows_step=audit["sum_rows"] / w,
        max_rows=audit["max_rows"],
        rows_per_output=audit["geo"][0] / n,
        GF_per_output=gf,
        floor=gf / 4160,
        real_cost=sum(real) if real is not None else "",
        ideal_cost=sum(ideal),
        effective_TF=gf / sum(ideal),
        floor_multiple=sum(ideal) * 4160 / gf,
        useful_rows_per_expert=audit["sum_rows"] / w * 4 / 384,
        logical_target_KV_bytes=need,
        peak_logical_target_KV_bytes=audit["peak_kv_tokens"] * bpt,
        layout_KV_bytes=need * mult,
        target_budget_bytes=cap,
        peak_target_fits=(audit["peak_kv_tokens"] * bpt * mult <= cap),
        logical_draft_KV_bytes=draft,
        layout_KV_replicas=mult,
        real_speed=float(r["user_tok_s"]) if copies == 1 else "",
        usd_1k_req=float(r["usd_1k_req"]) if r["usd_1k_req"] and copies == 1 else "",
        throughput=n / (DEN / 1000) if copies == 1 else "",
        ideal_outside=sum(outside),
    )
    # Effective output per executed request, including one-token admissions.
    base["effective_AL"] = n / audit["sum_req"]
    leaves = []
    for i, s in enumerate(sec["slots"]):
        f = coef[i].sum() / n
        if slots[i, 0] > 0:
            leaves.append(
                dict(
                    run=key,
                    copies=copies,
                    k=r["k"],
                    slot=s["name"],
                    kind=s["kind"],
                    block=category(s),
                    EP1_cost=slots[i, 0] * f,
                    neighbor_priced=slots[i, 1] * f,
                    outside_grid=slots[i, 2] * f,
                )
            )
    docs.extend(leaves)
    return base, real, ideal


def all_results(closed=False):
    rows = source_rows()
    docs = []
    out = {}
    ledger = []
    kernels = []
    for r, copies in __import__("price_runs").jobs(rows):
        src = path_for(r)
        p = src / f"price{copies}"
        if not (p / "done").exists():
            continue
        if (p / "done").read_text() != pricing_fingerprint(r):
            continue
        assert j(src / "verified.json")["source_sha256"] == sha(runpath(r) / "metrics.json"), (
            runpath(r)
        )
        point, real, ideal = endpoint(r, copies, kernels)
        docs.append(point)
        for i, b in enumerate(D):
            ledger.append(
                dict(
                    run=point["run"],
                    copies=copies,
                    block=b,
                    real=real[i] if real is not None else "",
                    real_label=LABEL if real is not None else "",
                    ideal=ideal[i],
                )
            )
        if copies == 1:
            out[runpath(r)] = (point, real, ideal)
    write(HERE / "batch.csv", docs)
    write(HERE / "endpoint_blocks.csv", ledger)
    write(HERE / "ideal_kernels.csv", kernels)
    bars = []
    blocks = []
    for tr, k, ly, target, state, a, b, w in selections(rows):
        rec = dict(trace=tr, k=int(k), layout=ly, target=target, state=state, cohort="full", N=64)
        if not a:
            vmax = max(
                (
                    float(z["user_tok_s"])
                    for z in rows
                    if eligible(z) and (z["trace"], z["k"], z["layout"]) == (tr, k, ly)
                ),
                default=None,
            )
            bars.append({**rec, "speed": vmax})
            continue
        if runpath(a) not in out or runpath(b) not in out:
            bars.append(
                {
                    **rec,
                    "state": "未归约",
                    "run_lo": str(runpath(a).relative_to(SOURCE)),
                    "run_hi": str(runpath(b).relative_to(SOURCE)),
                    "weight_slow": w,
                }
            )
            continue
        lo, lr, li = out[runpath(a)]
        hi, hr, hi_i = out[runpath(b)]
        # The source frontier interpolates output RATE. Mix GPU time and useful
        # work per wall second before dividing by this common output rate.
        token_hi = w * hi["throughput"] / ((1 - w) * lo["throughput"] + w * hi["throughput"])
        step_hi = (
            w * hi["weighted_steps"] / ((1 - w) * lo["weighted_steps"] + w * hi["weighted_steps"])
        )

        def mix(x, y, f):
            return (1 - f) * x + f * y

        real = mix(lr, hr, token_hi)
        ideal = mix(li, hi_i, token_hi)
        gf = mix(lo["GF_per_output"], hi["GF_per_output"], token_hi)
        rec.update(
            speed=mix(lo["real_speed"], hi["real_speed"], w),
            weight_slow=w,
            output_weight_slow=token_hi,
            step_weight_slow=step_hi,
            run_lo=lo["run"],
            run_hi=hi["run"],
            real_label=LABEL,
            ideal_label="单卡 B200 EP1",
            real=sum(real),
            ideal=sum(ideal),
            ratio=sum(real) / sum(ideal),
            gap=sum(real) - sum(ideal),
            GF_per_output=gf,
            floor=gf / 4160,
            floor_multiple=sum(ideal) * 4160 / gf,
            effective_TF=gf / sum(ideal),
            throughput=1000 / sum(real),
            fraction_1589=(1000 / sum(real)) / 1589,
            req_step=mix(lo["req_step"], hi["req_step"], step_hi),
            rows_step=mix(lo["rows_step"], hi["rows_step"], step_hi),
            KV_TB=mix(lo["logical_target_KV_bytes"], hi["logical_target_KV_bytes"], step_hi) / 1e12,
        )
        bars.append(rec)
        blocks.extend(gaps(rec, real, ideal))
    # Display both matched full workloads and the Step-2 fit-subset quoted in the brief.
    runs8 = {
        (r["trace"], r["layout"], r["cohort"], r["k"], r["concurrency"]): r
        for r in records(HERE.parent / "step2/points.csv")
    }
    work8 = records(OLD / "useful_flops.csv")
    grouped = defaultdict(list)
    for v in records(OLD / "blocks.csv"):
        if v["stage"] == "decode" and v["layout"] == "owner_g8" and v["point"] == "knee":
            grouped[v["trace"], v["k"], v["cohort"]].append(v)
    for (tr, k, co), vs in grouped.items():
        q = vs[0]
        w = float(q["weight_hi"])
        vmap = {v["block"]: v for v in vs}
        real, ideal = [np.array([float(vmap[t][side]) for t in D]) for side in ("real", "ideal")]
        gf = float(
            next(
                x
                for x in work8
                if (x["stage"], x["trace"], x["cohort"], x["k"], x["point"], x["layout"], x["side"])
                == ("decode", tr, co, k, "knee", "owner_g8", "ideal")
            )["total_GF_per_unit_token"]
        )
        rr = [runs8[tr, "owner_g8", co, k, q[x].split("_c")[-1]] for x in ("run_lo", "run_hi")]
        batch = (
            sum(a * float(v["avg_batch"]) for v, a in zip(rr, (1 - w, w)))
            if "avg_batch" in rr[0]
            else sum(a * float(v["batch_mean"]) for v, a in zip(rr, (1 - w, w)))
        )
        rec = dict(
            trace=tr,
            k=int(k),
            layout="owner_g8",
            target="knee",
            cohort=co,
            N=8,
            state="Step 2",
            speed=float(q["speed"]),
            real=sum(real),
            ideal=sum(ideal),
            run_lo=q["run_lo"],
            run_hi=q["run_hi"],
            weight_slow=w,
            real_label="Step 2 八卡模拟",
            ideal_label="单卡 B200 EP1",
            ratio=sum(real) / sum(ideal),
            gap=sum(real) - sum(ideal),
            GF_per_output=gf,
            floor=gf / 4160,
            floor_multiple=sum(ideal) * 4160 / gf,
            effective_TF=gf / sum(ideal),
            req_step=batch,
            rows_step=batch * (1 + int(k)),
            throughput=1000 / sum(real),
        )
        bars.append(rec)
        blocks.extend(gaps(rec, real, ideal))
    comparisons = []
    for r in bars:
        if r["N"] != 64 or "ideal" not in r:
            continue
        base = next(
            v
            for v in bars
            if v["N"] == 8
            and v["trace"] == r["trace"]
            and v["k"] == r["k"]
            and v["cohort"] == "full"
        )
        comparisons.append(
            dict(
                trace=r["trace"],
                layout=r["layout"],
                k=r["k"],
                target=r["target"],
                reference=base["run_lo"] + " | " + base["run_hi"],
                real_label=LABEL,
                ideal8=base["ideal"],
                ideal64=r["ideal"],
                floor8=base["floor"],
                floor64=r["floor"],
                ideal_excess_removed=1
                - (r["ideal"] - r["floor"]) / (base["ideal"] - base["floor"]),
                deployment_gap8=base["gap"],
                deployment_gap64=r["gap"],
                deployment_gap_removed=1 - r["gap"] / base["gap"],
            )
        )
    write(HERE / "points.csv", bars)
    write(HERE / "blocks.csv", blocks)
    write(HERE / "gap_vs_8.csv", comparisons)
    if closed:
        assert not any(x["state"] == "未归约" for x in bars)
    return bars, docs, blocks, comparisons


def gaps(r, real, ideal):
    ranked = sorted(range(len(D)), key=lambda j: real[j] - ideal[j], reverse=True)
    return [
        dict(
            trace=r["trace"],
            k=r["k"],
            layout=r["layout"],
            N=r["N"],
            cohort=r["cohort"],
            target=r["target"],
            run_lo=r["run_lo"],
            run_hi=r["run_hi"],
            block=D[i],
            real=real[i],
            real_label=r["real_label"],
            ideal=ideal[i],
            ratio=real[i] / ideal[i] if ideal[i] else "",
            ratio_state="有限" if ideal[i] else ("理想为零" if real[i] else "均为零"),
            gap=real[i] - ideal[i],
            abs_gap=abs(real[i] - ideal[i]),
            rank=ranked.index(i) + 1,
        )
        for i in range(len(D))
    ]


if __name__ == "__main__":
    all_results("--closed" in sys.argv)
