"""Share of request activations that wait on a host-tier read (window 60-210 min), and read latency (ready_ms - time_ms)."""
import glob, sys, collections
import numpy as np, pyarrow.parquet as pq
for run in sys.argv[1:]:
    t = pq.read_table(glob.glob(f"{run}/raw/prefix_cache_event/*.parquet")[0],
                      columns=["time_ms", "operation", "reason", "tier", "ready_ms", "request_id", "requested_tokens", "hit_tokens"])
    tm = np.asarray(t.column("time_ms")); m = (tm >= 3.6e6) & (tm < 12.6e6)
    op = np.asarray(t.column("operation").to_pylist())[m]; rs = np.asarray(t.column("reason").to_pylist())[m]
    tier = np.asarray(t.column("tier").to_pylist())[m]
    rd = np.asarray(t.column("ready_ms").to_pylist(), dtype=object)[m]
    act = op == "activate"
    c = collections.Counter(zip(rs[act], tier[act]))
    n = act.sum()
    tr = act & (rs == "tier-read")
    lat = np.array([float(r) - float(x) for r, x in zip(rd[tr], tm[m][tr]) if r is not None])
    print(run, "activations", n, {f"{k[0]}/{k[1]}": round(v / n, 3) for k, v in c.most_common(6)},
          "tier-read latency ms p50/p90", np.round(np.percentile(lat, [50, 90]), 1) if len(lat) else None)
