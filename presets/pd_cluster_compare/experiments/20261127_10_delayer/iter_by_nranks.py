"""Mean iteration wall time (ms) and share by number of ranks with prefill tokens (window 60-210 min, sampled cost_log)."""
import glob, sys
import numpy as np, pyarrow.parquet as pq
for run in sys.argv[1:]:
    t = pq.read_table(glob.glob(f"{run}/raw/cost_log/*.parquet")[0], columns=["iter_id", "wall_start_ms", "total_time_ms", "groups"]).to_pylist()
    seen = {r["iter_id"]: r for r in t if 3.6e6 <= r["wall_start_ms"] < 12.6e6}
    n = np.array([sum(g["prefill_tokens"] > 0 for g in r["groups"]) for r in seen.values()])
    mx = np.array([max(g["prefill_tokens"] for g in r["groups"]) for r in seen.values()])
    tt = np.array([r["total_time_ms"] for r in seen.values()])
    print(run)
    print("  n_ranks_pf:", " ".join(f"{k}:{tt[n==k].mean():.0f}ms/{(n==k).mean():.2f}/maxpf{mx[n==k].mean():.0f}" for k in range(9) if (n == k).any()))
