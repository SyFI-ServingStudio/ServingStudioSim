"""'Optimize these 10 shapes' per (regime, deployment, kernel family), pooled over AgentX and v3.1.

Each trace contributes its time shares with equal weight (share within the trace, averaged over the two traces), so
neither trace dominates by run length. Representative shape = the bucket's median B / rows and median context.
Writes logs/20261204_workload/targets_top10.md and targets_top10.csv.
"""
import csv
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import targets as T  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "logs/20261204_workload")
T.SH = ROOT / "shapes"

FAMILIES = {
    # family: (source view, where, bucket exprs, representative exprs, time column, extra per-shape columns)
    "decode/verify attention": ("steps2", "dec_reqs > 0", (T.bcase, T.ccase("ctx_mean")),
                                ("median(dec_reqs)", "median(ctx_mean)"), "t_attn_dec",
                                "round(median(ctx_max / greatest(ctx_mean, 1)), 2)"),
    "decode indexer (logits + block max + top-k)": ("steps2", "dec_reqs > 0", (T.bcase, T.ccase("ctx_mean")),
                                                    ("median(dec_reqs)", "median(ctx_mean)"), "t_idx_dec",
                                                    "round(100 * sum(t_idx_dec_logits) / sum(t_idx_dec), 0)"),
    "prefill attention (per chunk)": ("chunks2", "true", (T.acase, T.ccase("prefix + append")),
                                      ("median(append)", "median(prefix + append)"), "t_attn_pre", "null"),
    "prefill indexer (per rank-step chunk)": ("steps2", "idx_pre_rows > 0", (T.rcase, T.ccase("idx_pre_ctx")),
                                              ("median(idx_pre_rows)", "median(idx_pre_ctx)"), "t_idx_pre",
                                              "round(100 * sum(t_idx_pre_logits) / sum(t_idx_pre), 0)"),
}
EXTRA = {"decode/verify attention": "max/mean ctx in step", "decode indexer (logits + block max + top-k)": "% logits",
         "prefill attention (per chunk)": "", "prefill indexer (per rank-step chunk)": "% logits"}


def main():
    con = duckdb.connect()
    T.ROOT = ROOT
    T.load(con)
    md, rows_out = [], []
    for regime in ("small", "large", "thrash"):
        for dep in ("tp8", "dp8"):
            md.append(f"\n### {regime} / {dep}\n")
            for fam, (view, where, (b1, b2), (r1, r2), tcol, extra) in FAMILIES.items():
                sql = f"""with s as (select trace, {b1} k1, {b2} k2, * from {view}
                          where regime = '{regime}' and dep = '{dep}' and {where}),
                    per as (select trace, k1, k2, sum({tcol}) t, count(*) n from s group by 1, 2, 3),
                    tr as (select trace, sum(t) tt, sum(n) tn from per group by 1),
                    ntr as (select count(*) k from tr),
                    sh as (select k1, k2, sum(t / tt) / (select k from ntr) ts, sum(n / tn) / (select k from ntr) ns
                           from per join tr using (trace) group by 1, 2),
                    rep as (select k1, k2, {r1} r1, {r2} r2, {extra} ex, 1e3 * sum({tcol}) / count(*) us
                            from s group by 1, 2)
                    select k1, k2, cast(r1 as int), round(r2 / 1024, 0), round(100 * ts, 1),
                      round(100 * sum(ts) over (order by ts desc), 1), round(100 * ns, 1), round(us, 1), ex
                    from sh join rep using (k1, k2) order by ts desc limit 10"""
                res = con.sql(sql).fetchall()
                if not res:
                    continue
                first = "B (requests x 9 rows)" if fam.startswith("decode") else "rows"
                md.append(f"\n**{fam}**\n")
                cols = ["bucket", "ctx bucket", first, "ctx (K)", "% time", "cum %", "% count", "us/launch",
                        EXTRA[fam]]
                if not EXTRA[fam]:
                    cols = cols[:-1]
                md.append("| " + " | ".join(cols) + " |")
                md.append("|" + "---|" * len(cols))
                for r in res:
                    r = list(r) if EXTRA[fam] else list(r)[:-1]
                    md.append("| " + " | ".join(T.fmtv(x) for x in r) + " |")
                    rows_out.append([regime, dep, fam] + list(r) + ([] if EXTRA[fam] else [""]))
    (ROOT / "targets_top10.md").write_text("\n".join(md) + "\n")
    with open(ROOT / "targets_top10.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["regime", "deployment", "family", "bucket", "ctx_bucket", "rows_or_B", "ctx_K", "pct_time",
                    "cum_pct", "pct_count", "us_per_launch", "extra"])
        w.writerows(rows_out)
    print("wrote", ROOT / "targets_top10.md")


if __name__ == "__main__":
    main()
