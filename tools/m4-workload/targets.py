"""Aggregate priced shapes of every run into kernel-optimization targets (markdown + CSV).

Input: logs/20261204_workload/shapes/<trace>/<dep>[_kvinf]_c<conc>/{priced_steps,priced_prefill,decode}.parquet
Output: logs/20261204_workload/targets.md (tables) and targets_*.csv (all buckets).

Buckets (per rank-step, one layer):
- decode/verify attention + decode indexer: B = verify requests on the rank in the step, bucket edges
  1,2,4,8,16,32,64,128,256,512,1024 (bucket "9-16" etc.), context = the step's mean request context, power-of-2
  bucket (8K..1M). The kernels see one launch per step: rows = sum of verify rows (9 per request).
- prefill attention: one launch per chunk, (append rows, context = prefix + append) buckets.
- prefill indexer: one chunk per rank-step: (rows, equivalent context) buckets.
Weights: estimated B200 time (price.py: sim's kernel rows, best backend per point), and count.
"""
import csv
import sys
from pathlib import Path

import duckdb

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "logs/20261204_workload")
SH = ROOT / "shapes"

BEDGES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096]
CEDGES = [0, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048577]
AEDGES = [2, 64, 256, 512, 1024, 2048, 4096, 8193]
T0_MS = 3_600_000  # steady window: from 60 min to the end of the run (AgentX 180 min, v3.1 210 min)
# Operating regime of every run (2026-12-04 sweep):
# - small: the arch presets' KV (TP8 44 GB/GPU, DP8 9 GB/GPU) below the prefix-cache knee (hit >= 0.69)
# - thrash: same KV past the knee (prefix hit <= 0.4, TTFT p50 5 s - 10 min): every turn re-prefills its context
# - large: KV unbounded (attn_gpu_memory_gb 1000), hit >= 0.98; stands for EP16+/offload deployments
# - collapsed (excluded): KV unbounded but overloaded, hit 0.3-0.6, TTFT p50 4-16 min
REGIME = {}
for t, lows, highs in (("agentx", (8, 16), (32, 64, 128, 256)), ("v31", (10, 25), (50, 100, 200))):
    for d in ("tp8", "dp8"):
        for c in lows:
            REGIME[(t, f"{d}_c{c}")] = "small"
        for c in highs:
            REGIME[(t, f"{d}_c{c}")] = "thrash"
for t, run in (("agentx", "tp8_kvinf_c256"), ("agentx", "dp8_kvinf_c256"), ("agentx", "dp8_kvinf_c512"),
               ("v31", "tp8_kvinf_c400"), ("v31", "dp8_kvinf_c400"), ("v31", "dp8_kvinf_c1000")):
    REGIME[(t, run)] = "large"


def edges_case(col, edges, fmt):
    parts = []
    for lo, hi in zip(edges, edges[1:]):
        parts.append(f"when {col} >= {lo} and {col} < {hi} then '{fmt(lo, hi)}'")
    return "case " + " ".join(parts) + " else 'other' end"


def kfmt(x):
    return f"{x // 1024}K" if x >= 1024 else str(x)


bcase = edges_case("dec_reqs", BEDGES, lambda lo, hi: f"{lo}" if hi == lo + 1 else f"{lo}-{hi - 1}")
ccase = lambda col: edges_case(col, CEDGES, lambda lo, hi: f"{kfmt(lo)}-{kfmt(hi - 1 if hi == 1048577 else hi)}")
acase = edges_case("append", AEDGES, lambda lo, hi: f"{lo}-{hi - 1}")
rcase = edges_case("idx_pre_rows", AEDGES, lambda lo, hi: f"{lo}-{hi - 1}")


def load(con):
    con.sql(f"""create view steps as select *,
        regexp_extract(filename, 'shapes/([^/]+)/', 1) as trace,
        regexp_extract(filename, 'shapes/[^/]+/([^/]+)/', 1) as run
        from read_parquet('{SH}/*/*/priced_steps.parquet', filename=true)""")
    con.sql(f"""create view chunks as select *,
        regexp_extract(filename, 'shapes/([^/]+)/', 1) as trace,
        regexp_extract(filename, 'shapes/[^/]+/([^/]+)/', 1) as run
        from read_parquet('{SH}/*/*/priced_prefill.parquet', filename=true)""")
    con.sql(f"""create view dec as select *,
        regexp_extract(filename, 'shapes/([^/]+)/', 1) as trace,
        regexp_extract(filename, 'shapes/[^/]+/([^/]+)/', 1) as run
        from read_parquet('{SH}/*/*/decode.parquet', filename=true)""")
    # dep = deployment (tp8 | dp8); regime from the run (REGIME); only t >= T0_MS (steady window).
    con.sql("create table regime_map(run varchar, trace varchar, regime varchar)")
    for (trace, run), reg in REGIME.items():
        con.sql(f"insert into regime_map values ('{run}', '{trace}', '{reg}')")
    for v in ("steps", "chunks", "dec"):
        base = f"select v.*, regexp_extract(v.run, '^(tp8|dp8)', 1) as dep, m.regime, " \
               f"cast(regexp_extract(v.run, '_c([0-9]+)$', 1) as int) as conc from {v} v " \
               f"join regime_map m on m.run = v.run and m.trace = v.trace"
        if v == "steps":
            con.sql(f"create or replace view {v}2 as {base} where v.t_ms >= {T0_MS}")
        else:
            con.sql(f"create or replace view {v}2 as {base} where v.step in "
                    f"(select step from steps s where s.run = v.run and s.trace = v.trace and s.t_ms >= {T0_MS})")


def table(con, sql, cols, out_csv=None, limit=None):
    rows = con.sql(sql).fetchall()
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows(rows)
    if limit:
        rows = rows[:limit]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        md.append("| " + " | ".join(fmtv(x) for x in r) + " |")
    return "\n".join(md)


def fmtv(x):
    if isinstance(x, float):
        return f"{x:.3g}" if abs(x) < 1000 else f"{x:,.0f}"
    return str(x)


def main():
    con = duckdb.connect()
    load(con)
    out = []
    groups = con.sql("select distinct trace, dep, regime from steps2 order by case regime when 'small' then 0 when 'large' then 1 else 2 end, 1, 2 desc").fetchall()
    # run overview
    out.append("## Runs (steady window)\n")
    out.append(table(con, """select trace, run, count(*) rank_steps,
        round(avg(case when dec_reqs > 0 then dec_reqs end), 1) mean_B,
        quantile_cont(case when dec_reqs > 0 then dec_reqs end, 0.5) p50_B,
        quantile_cont(case when dec_reqs > 0 then dec_reqs end, 0.9) p90_B,
        round(sum(ctx_sum) / nullif(sum(dec_reqs), 0) / 1024, 1) mean_ctx_K,
        round(avg(iter_ms), 1) mean_iter_ms,
        round(1e3 * sum(t_attn_dec) / count(distinct iter_id), 1) attn_dec_us_per_iter,
        round(1e3 * sum(t_idx_dec) / count(distinct iter_id), 1) idx_dec_us_per_iter,
        round(1e3 * sum(t_attn_pre) / count(distinct iter_id), 1) attn_pre_us_per_iter,
        round(1e3 * sum(t_idx_pre) / count(distinct iter_id), 1) idx_pre_us_per_iter
        from steps2 group by 1, 2 order by 1, 2""",
                     ["trace", "run", "rank-steps", "mean B", "p50 B", "p90 B", "mean ctx (K)", "iter ms",
                      "attn dec us/iter/layer", "idx dec us", "attn pre us", "idx pre us"]))
    out.append("\nB = verify requests per rank-step; times are one layer on one rank, summed over the rank-steps of an "
               "iteration (DP8: 8 ranks) and divided by iterations.\n")
    for trace, dep, regime in groups:
        w = f"trace = '{trace}' and dep = '{dep}' and regime = '{regime}'"
        tag = f"{regime}_{trace}_{dep}"
        runs = ", ".join(r for (r,) in con.sql(f"select distinct run from steps2 where {w} order by 1").fetchall())
        out.append(f"\n## {regime} / {trace} / {dep} ({runs})\n")
        # context distribution of decode requests (request-step weighted)
        out.append(table(con, f"""select count(*) req_steps,
            round(quantile_cont(kv_len, 0.1) / 1024, 1) p10_K, round(quantile_cont(kv_len, 0.5) / 1024, 1) p50_K,
            round(quantile_cont(kv_len, 0.9) / 1024, 1) p90_K, round(quantile_cont(kv_len, 0.99) / 1024, 1) p99_K,
            round(max(kv_len) / 1024, 1) max_K,
            round(100.0 * avg(case when query_len = 9 then 1 else 0 end), 2) pct_rows9
            from dec2 where {w}""",
                         ["verify request-steps", "ctx p10 (K)", "p50", "p90", "p99", "max", "% with 9 rows"]))
        out.append("\n**Decode/verify attention + decode indexer, by (B, mean ctx) bucket** (top buckets to 90% of attention time):\n")
        sql = f"""with s as (select {bcase} b_bucket, {ccase('ctx_mean')} c_bucket, * from steps2 where {w} and dec_reqs > 0),
            g as (select b_bucket, c_bucket, count(*) n, median(dec_reqs) b_med, median(ctx_mean) c_med,
                  median(ctx_max / greatest(ctx_mean, 1)) max_over_mean,
                  sum(t_attn_dec) ta, sum(t_idx_dec) ti, sum(t_idx_dec_logits) tl, sum(t_idx_dec_blockmax) tb,
                  sum(t_idx_dec_topk) tk from s group by 1, 2),
            tot as (select sum(ta) tot_ta, sum(ti) tot_ti, sum(n) tot_n from g)
            select b_bucket, c_bucket, cast(b_med as int) B, round(c_med / 1024, 1) ctx_K, round(max_over_mean, 2),
              round(100 * n / tot_n, 1) pct_count, round(100 * ta / tot_ta, 1) pct_attn_time,
              round(100 * sum(ta) over (order by ta desc) / tot_ta, 1) cum_attn,
              round(100 * ti / tot_ti, 1) pct_idx_time,
              round(1e3 * ta / n, 1) attn_us, round(1e3 * tl / n, 1) logits_us, round(1e3 * tb / n, 1) bmax_us,
              round(1e3 * tk / n, 1) topk_us
            from g, tot order by ta desc"""
        cols = ["B bucket", "ctx bucket", "B (median)", "ctx (K, median)", "max/mean ctx", "% steps", "% attn time",
                "cum %", "% idx time", "attn us", "idx logits us", "block max us", "top-k us"]
        full = table(con, sql, cols, ROOT / f"targets_{tag}_decode.csv")
        lines = full.split("\n")
        keep = lines[:2]
        for ln in lines[2:]:
            keep.append(ln)
            if float(ln.split("|")[8]) >= 90 or len(keep) >= 14:
                break
        out.append("\n".join(keep))
        out.append("\n**Prefill attention, by (append rows, context) bucket per chunk:**\n")
        sql = f"""with c as (select {acase} a_bucket, {ccase('prefix + append')} c_bucket, * from chunks2 where {w}),
            g as (select a_bucket, c_bucket, count(*) n, median(append) a_med, median(prefix + append) c_med,
                  sum(t_attn_pre) ta from c group by 1, 2),
            tot as (select sum(ta) tot_ta, sum(n) tot_n from g)
            select a_bucket, c_bucket, cast(a_med as int), round(c_med / 1024, 1), round(100 * n / tot_n, 1),
              round(100 * ta / tot_ta, 1), round(100 * sum(ta) over (order by ta desc) / tot_ta, 1),
              round(1e3 * ta / n, 1) from g, tot order by ta desc"""
        cols = ["append bucket", "ctx bucket", "append (median)", "ctx (K, median)", "% chunks", "% time", "cum %",
                "us/chunk"]
        out.append(table(con, sql, cols, ROOT / f"targets_{tag}_prefill_attn.csv", limit=10))
        out.append("\n**Prefill indexer, by (chunk rows, equivalent context) bucket per rank-step:**\n")
        sql = f"""with c as (select {rcase} r_bucket, {ccase('idx_pre_ctx')} c_bucket, * from steps2
                  where {w} and idx_pre_rows > 0),
            g as (select r_bucket, c_bucket, count(*) n, median(idx_pre_rows) r_med, median(idx_pre_ctx) c_med,
                  sum(t_idx_pre) ti, sum(t_idx_pre_logits) tl, sum(t_idx_pre_blockmax) tb, sum(t_idx_pre_topk) tk
                  from c group by 1, 2),
            tot as (select sum(ti) tot_ti, sum(n) tot_n from g)
            select r_bucket, c_bucket, cast(r_med as int), round(c_med / 1024, 1), round(100 * n / tot_n, 1),
              round(100 * ti / tot_ti, 1), round(100 * sum(ti) over (order by ti desc) / tot_ti, 1),
              round(1e3 * tl / n, 1), round(1e3 * tb / n, 1), round(1e3 * tk / n, 1) from g, tot order by ti desc"""
        cols = ["rows bucket", "ctx bucket", "rows (median)", "ctx (K, median)", "% steps", "% time", "cum %",
                "logits us", "block max us", "top-k us"]
        out.append(table(con, sql, cols, ROOT / f"targets_{tag}_prefill_idx.csv", limit=10))
    (ROOT / "targets_tables.md").write_text("\n".join(out) + "\n")
    print("wrote", ROOT / "targets_tables.md")


if __name__ == "__main__":
    main()
