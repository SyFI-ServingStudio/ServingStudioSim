"""Freeze upstream operating points and select speed-matched decode costs."""

import csv
from pathlib import Path

D = Path(__file__).resolve().parent
P = D.parent / "step1"
S = D.parent / "step2"


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def write(file, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with file.open("w") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def dec_name(r):
    return f"{r['trace']}/{r['layout']}_{r['cohort']}_k{r['k']}_c{r['concurrency']}"


def selection():
    points = read(S / "points.csv")
    result = []
    for cohort in ["fit", "full"]:
        for trace in ["agentx", "v31"]:
            for k in ["0", "8"]:
                rows = [
                    r
                    for r in points
                    if (r["trace"], r["cohort"], r["k"]) == (trace, cohort, k)
                    and r["user_tok_s"]
                    and r["decode_step_samples"] != "0"
                ]
                low = min(float(r["usd_1k_req"]) for r in rows)
                knee = max(
                    (r for r in rows if float(r["usd_1k_req"]) <= 1.1 * low),
                    key=lambda r: float(r["user_tok_s"]),
                )
                targets = [("85", 85), ("140", 140), ("knee", float(knee["user_tok_s"]))]
                targets += [("120", 120)] if k == "8" else [("55", 55), ("65", 65)]
                for label, target in targets:
                    for layout in ["tp8", "dp8", "owner_g8", "owner_g4"]:
                        row = dict(
                            stage="decode",
                            trace=trace,
                            cohort=cohort,
                            k=k,
                            point=label,
                            target=target,
                            layout=layout,
                            knee_reference=dec_name(knee) if label == "knee" else "",
                        )
                        # Connect nondominated runs in speed vs output throughput space.
                        frontier = []
                        for r in sorted(
                            (r for r in rows if r["layout"] == layout),
                            key=lambda r: (-float(r["user_tok_s"]), float(r["gpu_ms_output"])),
                        ):
                            if not frontier or float(r["gpu_ms_output"]) < float(
                                frontier[-1]["gpu_ms_output"]
                            ):
                                frontier.append(r)
                        if not frontier or float(frontier[0]["user_tok_s"]) < target - 1e-8:
                            result.append(
                                dict(
                                    **row,
                                    status="unattainable",
                                    speed=max([float(r["user_tok_s"]) for r in frontier], default=0),
                                )
                            )
                            continue
                        lo = next(
                            (r for r in frontier if float(r["user_tok_s"]) <= target + 1e-8), frontier[-1]
                        )
                        hi = frontier[max(0, frontier.index(lo) - 1)]
                        a, b = float(lo["user_tok_s"]), float(hi["user_tok_s"])
                        if a >= target - 1e-8 or lo == hi:
                            hi = lo
                            w = 0.0
                        else:
                            w = (target - a) / (b - a)
                        result.append(
                            dict(
                                **row,
                                status="threshold_only" if a > target + 1e-8 else "matched",
                                speed=max(a, target),
                                run_lo=dec_name(lo),
                                run_hi=dec_name(hi),
                                weight_hi=w,
                            )
                        )
    for campaign, file in [
        ("production", "decomposition_and_tiers.csv"),
        ("pp4k", "pp4k_cost_and_tiers.csv"),
    ]:
        for r in read(P / file):
            name = lambda c: f"{campaign}/{r['trace']}_{r['layout']}_c{c}"
            result.append(
                dict(
                    stage="prefill",
                    trace=r["trace"],
                    cohort="full",
                    k="",
                    point=r["point"],
                    layout=r["layout"] if campaign == "production" else "pp8_4k",
                    status="matched",
                    run_lo=name(r["c_lo"]),
                    run_hi=name(r["c_hi"]),
                    weight_hi=r["weight_hi"],
                    source=file,
                )
            )
    return result


if __name__ == "__main__":
    write(D / "selection.csv", selection())
