"""Embed Chart.js and the report's exact CSV rows in an offline document."""

import json
from common import HERE, records


def compact(name, fields):
    result = []
    for rec in records(HERE / name):
        row = {}
        for k in fields.split():
            val = rec.get(k, "")
            try:
                val = float(val) if val else None
            except ValueError:
                pass
            row[k] = val
        result.append(row)
    return result


def build():
    payload = {
        "points": compact(
            "points.csv",
            "trace k layout N cohort target state speed real ideal ratio gap req_step rows_step GF_per_output floor floor_multiple effective_TF throughput run_lo run_hi weight_slow KV_TB",
        ),
        "blocks": compact(
            "blocks.csv", "trace k layout N cohort target block real ideal gap abs_gap ratio rank"
        ),
        "batch": compact(
            "batch.csv",
            "trace k layout copies run eligible req_step rows_step ideal_cost effective_TF floor floor_multiple useful_rows_per_expert logical_target_KV_bytes layout_KV_bytes peak_logical_target_KV_bytes target_budget_bytes logical_draft_KV_bytes mixed_pct max_rows",
        ),
        "moe": records(HERE / "moe_roof.csv") if (HERE / "moe_roof.csv").exists() else [],
    }
    lib = (HERE.parent / "step2/chart.umd.js").read_text().split("//# sourceMappingURL=")[0]
    lic = (HERE.parent / "step2/Chart.js-LICENSE.md").read_text()
    html = (
        (HERE / "chart.template.html")
        .read_text()
        .replace("__CHARTJS__", "/*\n" + lic + "\n*/\n" + lib)
        .replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    )
    (HERE / "charts.html").write_text(html)


if __name__ == "__main__":
    build()
