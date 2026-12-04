"""11_delayer_diag: KV state of kv_fit-blocked vs prefilling ranks, and per-rank streak causes (window 60-210 min)."""
import sys, duckdb
run = sys.argv[1] if len(sys.argv) > 1 else "logs/20261127_11_delayer_diag/runs/c1024_mbt8192"
W0, W1 = 60 * 60e3, 210 * 60e3
con = duckdb.connect()
con.execute(f"""create temp table r as select * from read_parquet('{run}/raw/prefill_delayer_rank/*.parquet')
                where time_ms >= {W0} and time_ms < {W1}""")
q = lambda s: con.execute(s).fetchall()
print(run)
print("status: n, kv usage p10/p50/p90, live decodes, waiting, reads in flight")
for row in q("""select case when prefill_tokens > 0 then 'tokens>0' else coalesce(nullif(zero_reason,''),'not_pf') end s,
                       count(*), quantile_cont(token_usage,[0.1,0.5,0.9]), avg(running), avg(waiting), avg(reading)
                from r group by all order by 2 desc limit 6"""):
    print("  ", row)
print("tokens>0 rank-passes: started-chunk vs fresh-only; mean tokens, p50, share finishing (no started next)")
for row in q("""select started > 0 st, count(*), avg(prefill_tokens), quantile_cont(prefill_tokens, 0.5), avg(admitted)
                from r where prefill_tokens > 0 group by all"""):
    print("  ", row)
# What precedes a kv_fit run: the rank's previous pass state
print("kv_fit blocked streaks: count, passes p50/p90; what ends them (next status)")
con.execute("""create temp table s as select partition_id, pass,
   case when prefill_tokens > 0 then 'tokens' else coalesce(nullif(zero_reason,''),'not_pf') end st from r""")
con.execute("""create temp table s2 as select *, lag(st) over w prev, lead(st) over w nxt from s window w as (partition by partition_id order by pass)""")
print("  next status after a kv_fit pass:", q("select nxt, count(*) from s2 where st='kv_fit' group by all order by 2 desc limit 4"))
print("  status after a tokens pass:", q("select nxt, count(*) from s2 where st='tokens' group by all order by 2 desc limit 4"))
