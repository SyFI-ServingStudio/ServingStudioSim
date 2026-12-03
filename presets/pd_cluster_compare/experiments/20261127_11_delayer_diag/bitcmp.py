"""Compare two run dirs' deterministic outputs: request_slo/request_state parquet tables
(row-for-row), cost_log, prefill_delayer pass/request streams, and the summary line."""
import sys, glob, os
import pyarrow.parquet as pq

a, b = sys.argv[1], sys.argv[2]
ok = True
for rel in ["raw/request_slo.parquet", "raw/request_state.parquet"] + [
    os.path.relpath(p, a) for pat in ["raw/cost_log/*.parquet", "raw/prefill_delayer/*.parquet",
                                       "raw/prefill_delayer_request/*.parquet", "raw/kv_snapshot/*.parquet",
                                       "raw/prefix_cache_event/*.parquet"]
    for p in sorted(glob.glob(os.path.join(a, pat)))]:
    ta, tb = pq.read_table(os.path.join(a, rel)), pq.read_table(os.path.join(b, rel))
    same = ta.equals(tb)
    ok &= same
    print(f"{'SAME' if same else 'DIFF'} {rel} rows={ta.num_rows}/{tb.num_rows}")
def summ(d):
    return [l.split('INFO',1)[1].strip() for l in open(os.path.join(d, 'stdout.log'))
            if any(k in l for k in ('requests:', 'prefill:', 'decode:', 'total:', 'delayer reasons'))]
sa, sb = summ(a), summ(b)
print("summary SAME" if sa == sb else f"summary DIFF\n{sa}\n{sb}")
ok &= sa == sb
print("ALL SAME" if ok else "MISMATCH")
