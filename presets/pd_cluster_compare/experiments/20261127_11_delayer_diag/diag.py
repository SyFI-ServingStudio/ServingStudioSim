"""11_delayer_diag: attribute prefillable-but-zero-token rank-passes (window 60-210 min).
Reads raw/prefill_delayer (passes) and raw/prefill_delayer_rank (pass x rank) of each run.
Usage: uv run python logs/20261127_11_delayer_diag/diag.py [run_dir ...]
A rank-pass's time weight is the time to the worker's next pass (the iteration it formed, or the
idle gap of a pass that ran nothing)."""
import glob, sys
import duckdb

import os
W0, W1 = (float(x) * 60e3 for x in os.environ.get("DIAG_WINDOW_MIN", "60,210").split(","))
runs = sys.argv[1:] or sorted(glob.glob("logs/20261127_11_delayer_diag/runs/c*"))
con = duckdb.connect()

for run in runs:
    print(f"\n######## {run}")
    con.execute(f"""
      create or replace temp table p as
        select pass, iteration, time_ms, allow, num_prefillable, actual_execution,
               lead(time_ms) over (order by pass) - time_ms as dt
        from read_parquet('{run}/raw/prefill_delayer/*.parquet');
      create or replace temp table r as
        select r.*, p.dt from read_parquet('{run}/raw/prefill_delayer_rank/*.parquet') r
        join p using (pass) where r.time_ms >= {W0} and r.time_ms < {W1} and p.dt is not null;
      create or replace temp table it as
        select pass, any_value(dt) dt, sum(prefill_tokens) tok, max(prefill_tokens) mx,
               count(*) filter (where prefill_tokens > 0) nr,
               count(*) filter (where prefillable) np
        from r group by pass;
    """)
    q = lambda s: con.execute(s).fetchall()
    npass, prefillable_all = q("select count(*), avg((np = 8)::int) from it")[0]
    print(f"passes {npass}, all-8-prefillable share {prefillable_all:.4f}")
    print(q("""select count(*) filter (where tok > 0), avg(nr) filter (where tok > 0),
                      avg(mx * 8.0 / tok) filter (where tok > 0),
                      sum(dt) filter (where tok > 0) / sum(dt)
               from it""")[0], "<- pf iterations, mean ranks with pf tokens, busiest/mean, pf time share")

    print("\n== prefillable rank-passes with zero tokens, by why x zero_reason (count, share of all prefillable rank-passes, share of prefillable rank-time)")
    tot_n, tot_t = q("select count(*), sum(dt) from r where prefillable")[0]
    for row in q("""select why, zero_reason, count(*) n, sum(dt) t from r where prefillable
                    group by all order by n desc"""):
        why, zr, n, t = row
        print(f"  {why:11s} {zr or '(got tokens)':22s} {n:8d} {n/tot_n:7.3f} {t/tot_t:7.3f}")

    print("\n== in pf iterations: mean ranks per iteration by status (sums to 8)")
    for row in q("""select case when prefill_tokens > 0 then 'tokens>0'
                                when not prefillable then 'not_prefillable'
                                else zero_reason end s,
                           count(*) * 1.0 / (select count(*) from it where tok > 0) per_iter
                    from r join it using (pass) where it.tok > 0 group by all order by per_iter desc"""):
        print(f"  {row[0]:22s} {row[1]:.3f}")

    print("\n== zero-token prefillable rank-passes: why x fresh_stop / reads_started / passed_over (top)")
    for row in q("""select why, zero_reason, fresh_stop, (reads_started > 0) rs, (passed_over > 0) po,
                           (started > 0) st, count(*) n, avg(waiting) w, avg(reading) rd
                    from r where prefillable and prefill_tokens = 0
                    group by all order by n desc limit 14"""):
        print("  ", row)

    print("\n== prefill tokens per rank per pf iteration (ranks with tokens>0): quantiles, budget, requests")
    print(q("""select quantile_cont(prefill_tokens, [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]),
                      avg(prefill_tokens), avg(budget), avg(prefill_requests),
                      avg((prefill_tokens >= budget - 64)::int)
               from r where prefill_tokens > 0""")[0], "<- q, mean tokens, mean budget, mean requests, share >= budget-64")
    print(q("""select avg(budget), avg(running), avg(waiting), avg(reading), avg(token_usage)
               from r""")[0], "<- mean budget, live decodes, waiting, reads in flight, kv usage per rank-pass")

    print("\n== per-rank runs: gaps between prefill passes (consecutive zero-token passes on a rank)")
    con.execute("""
      create or replace temp table g as
        select partition_id, pass, prefill_tokens > 0 pf, dt, zero_reason, prefillable,
               sum((prefill_tokens > 0)::int) over (partition by partition_id order by pass) grp,
               sum((prefill_tokens = 0)::int) over (partition by partition_id order by pass) bgrp
        from r;
    """)
    print(q("""select count(*), quantile_cont(n, [0.5, 0.9]), quantile_cont(t, [0.5, 0.9]), avg(t)
               from (select partition_id, grp, count(*) n, sum(dt) t from g where not pf
                     group by all)""")[0], "<- gaps: count, passes p50/p90, ms p50/p90, mean ms")
    print(q("""select quantile_cont(n, [0.5, 0.9]), avg(n), quantile_cont(t, [0.5, 0.9])
               from (select partition_id, bgrp, count(*) n, sum(dt) t from g where pf group by all)""")[0],
          "<- busy streaks (consecutive pf passes): passes p50/p90, mean, ms p50/p90")
