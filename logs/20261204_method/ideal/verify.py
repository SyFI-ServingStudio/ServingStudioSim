"""Cross-check the published tables at every charged operating point."""

from collections import defaultdict
from math import isclose
from pathlib import Path
from select_points import read

D = Path(__file__).resolve().parent


def key(r):
    return tuple(r[k] for k in ["stage", "trace", "cohort", "k", "point", "layout"])


def main():
    bars = read(D / "bars.csv")
    cells = defaultdict(list)
    rate = defaultdict(dict)
    counts = {}
    for c in read(D / "blocks.csv"):
        cells[key(c)].append(c)
    for c in read(D / "tflops.csv"):
        rate[key(c), c["side"]][c["block"]] = c
    for c in read(D / "useful_flops.csv"):
        counts[key(c), c["side"]] = c

    def check(x, y):
        assert isclose(float(x), float(y), rel_tol=2e-8, abs_tol=2e-8), (x, y)

    for r in bars:
        k = key(r)
        if not r["real"]:
            assert r["status"] == "unattainable" and k not in cells
            continue
        assert len(cells[k]) == (12 if r["stage"] == "prefill" else 8)
        for c in cells[k]:
            x, y = map(float, (c["real"], c["ideal"]))
            assert x >= 0 and y >= 0, c
            check(c["delta"], x - y)
            check(c["abs_gap"], abs(x - y))
            assert int(c["ideal_slower"]) == (y > x + 1e-8)
            if y:
                check(c["real_over_ideal"], x / y)
            else:
                assert c["ratio_state"] in ("both_zero", "ideal_zero") and not c["real_over_ideal"]
        for side in ("real", "ideal"):
            check(r[side], sum(float(c[side]) for c in cells[k]))
            check(1, sum(float(c[side + "_share"]) for c in cells[k]))
            v = rate[k, side]
            a = v["total"]
            g = counts[k, side]
            check(
                a["tflops_gpu_contribution"],
                sum(float(row["tflops_gpu_contribution"]) for block, row in v.items() if block != "total"),
            )
            check(g["total_GF_per_unit_token"], a["GF_per_unit_token"])
            check(
                g["total_GF_per_unit_token"],
                float(g["total_GF_per_executed_row"]) * float(g["executed_rows_per_unit_token"]),
            )
            for z in v.values():
                tf = float(z["tflops_gpu_contribution"])
                gf = float(z["GF_per_unit_token"])
                check(tf * float(z["charged_gpu_s_per_unit_token"]) * 1000, gf)
                check(z["pct_fp8_peak"], tf / 45)
                check(z["pct_tight_mma"], tf / 41.6)
                if z["block_local_tflops_gpu"]:
                    check(
                        float(z["block_local_tflops_gpu"]) * float(z["block_gpu_s_per_unit_token"]) * 1000, gf
                    )
        if r["stage"] == "decode":
            check(counts[k, "real"]["total_GF_per_unit_token"], counts[k, "ideal"]["total_GF_per_unit_token"])
        else:
            for c in cells[k]:
                if c["block"] in (
                    "collectives",
                    "prefix tier reads",
                    "rank_wait",
                    "stage_bubble",
                    "pipe_transfer_only",
                    "idle",
                ):
                    check(c["ideal"], 0)
    for row in read(D / "endpoint_geometry.csv"):
        n = float(row["rows"])
        logits = float(row["logits_rows"])
        capped = float(row["sum_capped_context"])
        full = float(row["sum_context"])
        assert 0 < logits <= n + 1e-4 and 0 < capped <= 2048 * n + 1 and capped <= full + 1, row
    if (D / "decode_endpoints.csv").exists():
        audited = read(D / "decode_endpoints.csv")
        assert len(audited) == 8 * len(read(D / "decode_runs.csv"))
        for row in audited:
            check(row["delta"], float(row["real"]) - float(row["ideal"]))
            if row["ideal_slower"] == "1":
                assert float(row["matched_sample_real_if_flagged"]) >= 0
    flagged = [(key(r), r["block"]) for rows in cells.values() for r in rows if r["ideal_slower"] == "1"]
    assert set(flagged) == {(key(r), r["block"]) for r in read(D / "violations.csv")}
    print(
        len(bars),
        "layout/point combinations;",
        sum(map(len, cells.values())),
        "cost cells;",
        len(flagged),
        "flagged inversions.",
    )


if __name__ == "__main__":
    main()
