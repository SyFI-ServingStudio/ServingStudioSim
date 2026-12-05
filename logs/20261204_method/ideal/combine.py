"""Join the two studies at their published operating points; preserve per-block signs."""

import hashlib
import json
import sys
from datetime import datetime

import numpy as np
from prefill_coverage import check_anchor, upstream_coverage, verify_owner, gemm_components
from prefill import exposed_read_ms
from price_runs import P, D, POINTS, sampled_real_block
from select_points import read, write, selection
from predict import HERE, STEP1, STEP2, WORK


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_record(path):
    return dict(
        file=str(path.relative_to(HERE.parent)),
        sha256=sha(path),
        mtime=datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds"),
    )


def mix(a, b, w):
    return float(a) * (1 - w) + float(b) * w


def pair(a, b):
    return a if a == b else f"{a} + {b}"


def gap(r, i):
    return dict(
        real=r,
        ideal=i,
        real_over_ideal=r / i if i else "",
        ratio_state="defined" if i else "both_zero" if not r else "ideal_zero",
        delta=r - i,
        abs_gap=abs(r - i),
        ideal_slower=int(i > r + 1e-8),
    )


def compare(selection_rows, only_decode=False):
    blocks = []
    bars = []
    audit = []
    leaves = []
    gaps = []
    pre_sources = {}
    p_refs = {}
    if not only_decode:
        check_anchor()
        for f in ("decomposition_and_tiers.csv", "pp4k_cost_and_tiers.csv"):
            pre_sources[f] = {(r["trace"], r["layout"], r["point"]): r for r in read(STEP1 / f)}
        p_refs = {(r["trace"], r["point"]): r for r in read(STEP1 / "ideal_points.csv")}
    runs = {}
    endpoints = []
    for sel in selection_rows:
        st = sel["stage"]
        if only_decode and st == "prefill":
            continue
        key = {
            k: sel.get(k, "")
            for k in (
                "stage",
                "trace",
                "cohort",
                "k",
                "point",
                "target",
                "layout",
                "status",
                "speed",
                "run_lo",
                "run_hi",
                "weight_hi",
            )
        }
        if sel["status"] == "unattainable":
            bars.append(dict(**key))
            continue
        a, b = sel["run_lo"], sel["run_hi"]
        w = float(sel["weight_hi"])
        est = {}
        outside = {}
        if st == "prefill":
            layout = sel["layout"].replace("pp8_4k", "pp8")
            row = pre_sources[sel["source"]][sel["trace"], layout, sel["point"]]
            # An observed peak is compared with the saturated ideal, and labelled separately.
            ref = next(
                v
                for (t, op), v in p_refs.items()
                if t == sel["trace"] and (op == "TTFT 1 s") == (sel["point"] == "TTFT 1 s")
            )
            cats = P
            real = {k: float(row.get(k, 0)) for k in P}
            idle_reads = []
            endpoint = []
            for name in (a, b):
                run = STEP1 / "runs_verified" / name
                detail = run / ("pp-detail.json" if name.startswith("pp4k/") else "detail.json")
                if "_owner_" in name:
                    verify_owner(run)
                endpoint.append(json.loads(detail.read_text()))
                denom = endpoint[-1]["executed_tokens"]
                idle_reads.append(exposed_read_ms(name) * 8000 / denom)
            for col in (*[k for k in P if k != "prefix tier reads"], "total"):
                np.testing.assert_allclose(
                    mix(*(v[col] for v in endpoint), w),
                    float(row[col]),
                    rtol=2e-5,
                    atol=0.002,
                    err_msg=f"{a} {b} {col}",
                )
            rr = mix(*idle_reads, w)
            assert rr <= real["idle"] + 0.02, (a, b, rr, real)
            real["prefix tier reads"] = min(real["idle"], rr)
            real["idle"] -= real["prefix tier reads"]
            ideal = {k: float(ref.get(k, 0)) for k in P}
            ref_lo, ref_hi = (
                f"ideal_reference/packed/ideal/{sel['trace']}_virtual_c{ref[k]}" for k in ("c_lo", "c_hi")
            )
            iw = float(ref["weight_hi"])
            c1, c2 = upstream_coverage(ref_lo), upstream_coverage(ref_hi)
            pmetrics = [
                json.loads((STEP1 / n / "packed-cost.json").read_text())["metrics"] for n in (ref_lo, ref_hi)
            ]
            for col in ("total", *ideal):
                np.testing.assert_allclose(
                    mix(*(v.get(col, 0) for v in pmetrics), iw), float(ref.get(col, 0)), rtol=2e-5, atol=0.002
                )
            outside = {k: mix(c1.get(k, 0), c2.get(k, 0), iw) for k in P}
            key.update(
                ideal_run_lo=ref_lo,
                ideal_run_hi=ref_hi,
                ideal_weight_hi=ref["weight_hi"],
                dram_read_GBps_gpu=row["dram_read_GBps_gpu"],
                ssd_read_GBps_gpu=row["ssd_read_GBps_gpu"],
                ideal_point=ref["point"],
                closed_loop_ideal_cost=ref["realized_total"],
                closed_loop_ideal_MoE=ref["realized_MoE"],
                ideal_pricing="step1 closed-loop point; completed requests repacked to 65536",
                unit="GPU·s/1M prefill tokens",
            )
            np.testing.assert_allclose(sum(real.values()), float(row["total"]), rtol=2e-6, atol=0.001)
            np.testing.assert_allclose(sum(ideal.values()), float(ref["total"]), rtol=2e-6, atol=0.001)
        else:
            for name in {a, b}:
                if name in runs:
                    continue
                folder = WORK / "decode_prices/decode" / name
                entry = json.loads((folder / "result.json").read_text())
                runs[name] = entry
                for block in D:
                    endpoints.append(
                        dict(
                            run=name,
                            block=block,
                            **gap(entry["real"][block], entry["ideal"][block]),
                            ideal_estimated=entry["estimated"][block],
                            ideal_outside=entry["outside"][block],
                            matched_sample_real_if_flagged=(
                                sampled_real_block(name, block)
                                if entry["ideal"][block] > entry["real"][block] + 1e-8
                                else ""
                            ),
                        )
                    )
                orig = STEP2 / "runs" / name / "raw"
                geom = json.loads((WORK / "decode" / name / "usage.json").read_text())
                diag = dict(entry["audit"])
                if "sample_executed" in diag:
                    diag["sample_decode_queries"] = diag.pop("sample_executed")
                diag = {k: v for k, v in diag.items() if v != ""}
                audit.append(
                    dict(
                        run=name,
                        **diag,
                        max_group_rows=geom["max_group_rows"],
                        executed_rows=geom["geom"][0],
                        logit_rows=geom["geom"][1],
                        sum_capped_context=geom["geom"][2],
                        sum_context=geom["geom"][3],
                        cases_sha256=sha(folder / "cases.json"),
                        original_cost_sha256=sha(next((orig / "cost_log").glob("*.parquet"))),
                        real_run_config_sha256=sha(orig / "run_config.yaml"),
                    )
                )
                leaves.extend(dict(run=name, **x) for x in entry["kernels"])
            x, y = runs[a], runs[b]
            cats = D

            def blended(field):
                return {k: mix(x[field][k], y[field][k], w) for k in cats}

            real, ideal, est, outside = map(blended, ["real", "ideal", "estimated", "outside"])
            key.update(
                ideal_run_lo=a,
                ideal_run_hi=b,
                ideal_weight_hi=w,
                speed_lo=POINTS[a]["user_tok_s"],
                speed_hi=POINTS[b]["user_tok_s"],
                ideal_pricing="one-rank replay",
                unit="GPU·ms/output token",
            )
        total_real = sum(real.values())
        total_ideal = sum(ideal.values())
        assert total_real > 0 and total_ideal > 0
        ranked = sorted((k for k in cats if real[k] > ideal[k]), key=lambda k: ideal[k] - real[k])
        bars.append(
            dict(
                **key,
                **gap(total_real, total_ideal),
                top_blocks=" | ".join(ranked[:3]),
                ideal_estimated=sum(est.values()) if est else "",
                ideal_outside=sum(outside.values()) if outside else "",
            )
        )
        for k in cats:
            blocks.append(
                dict(
                    **key,
                    block=k,
                    **gap(real[k], ideal[k]),
                    real_share=real[k] / total_real,
                    ideal_share=ideal[k] / total_ideal,
                    ideal_estimated=est.get(k, ""),
                    ideal_outside=outside.get(k, ""),
                    endpoint_inversion=(
                        " | ".join(
                            n for n in sorted({a, b}) if runs[n]["ideal"][k] > runs[n]["real"][k] + 1e-8
                        )
                        if st == "decode"
                        else ""
                    ),
                    loss_rank=1 + ranked.index(k) if k in ranked else "",
                )
            )
            if blocks[-1]["ideal_slower"]:
                gaps.append(blocks[-1])
    return bars, blocks, audit, leaves, gaps, endpoints


def main():
    only_decode = "--decode-only" in sys.argv
    if not only_decode:
        files = [
            STEP1 / n
            for n in (
                "decomposition_and_tiers.csv",
                "pp4k_cost_and_tiers.csv",
                "ideal_points.csv",
                "ideal_curves.csv",
                "ideal.py",
                "ideal_pricing.csv",
                "runtime_pp/profiling/profile_db/mega_moe.db",
                "ideal_packed.py",
                "ideal_closed_loop_points.csv",
                "owner_moe_reconciliation.csv",
                "cp_final_head.txt",
                "wide_pricing.csv",
                "owner_projection_grid.patch",
            )
        ]
        files += [STEP2 / n for n in ("points.csv", "step_by_batch.csv", "knees.csv", "chart.umd.js")]
        records = [source_record(p) for p in files]
    rows = selection()
    bars, blocks, audit, leaves, gaps, endpoints = compare(rows, only_decode)
    write(HERE / "selection.csv", rows)
    write(HERE / "bars.csv", bars)
    write(HERE / "blocks.csv", blocks)
    write(HERE / "decode_endpoints.csv", sorted(endpoints, key=lambda r: (r["run"], r["block"])))
    write(HERE / "decode_runs.csv", sorted(audit, key=lambda r: r["run"]))
    write(HERE / "decode_kernels.csv", sorted(leaves, key=lambda r: (r["run"], r["slot"])))
    negative_gemm = [c for c in gaps if c["stage"] == "prefill" and c["block"] == "GEMM"]
    if negative_gemm:
        worst = min(negative_gemm, key=lambda c: c["delta"])
        sides = {}
        for side, prefix in [("real", ""), ("ideal", "ideal_")]:
            a, b = worst[prefix + "run_lo"], worst[prefix + "run_hi"]
            lo = gemm_components(a, side == "ideal")
            hi = gemm_components(b, side == "ideal") if b != a else lo
            sides[side] = {
                k: mix(lo.get(k, 0), hi.get(k, 0), float(worst[prefix + "weight_hi"]))
                for k in lo.keys() | hi.keys()
            }
            np.testing.assert_allclose(sum(sides[side].values()), worst[side], rtol=2e-5, atol=0.002)
        rows = [
            dict(
                trace=worst["trace"],
                point=worst["point"],
                layout=worst["layout"],
                component=k,
                **gap(sides["real"].get(k, 0), sides["ideal"].get(k, 0)),
            )
            for k in sorted(sides["real"].keys() | sides["ideal"].keys())
        ]
        write(HERE / "gemm_inversion.csv", rows)
    if gaps:
        write(HERE / "violations.csv", gaps)
    else:
        (HERE / "violations.csv").write_text(
            "stage,trace,cohort,k,point,layout,block,real,ideal,delta,abs_gap,ideal_slower\n"
        )
    print(len(bars), "panels × layouts;", len(blocks), "blocks;", len(gaps), "ideal-slower blocks")
    if not only_decode:
        assert records == [source_record(p) for p in files], "upstream inputs changed during reduction"
        write(HERE / "sources.csv", records)


if __name__ == "__main__":
    main()
