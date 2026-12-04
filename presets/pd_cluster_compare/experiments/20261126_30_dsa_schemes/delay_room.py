# Room for delaying small prefills (colo DP8, window 1-3.5 h): per lockstep iteration, ranks with a small prefill
# (0 < prefill tokens <= 512) and whether some rank has a big one (> 512). Mean iteration time from consecutive
# wall_start_ms. Run from wt-pd-cluster: uv run --no-sync python logs/20261126_30_dsa_schemes/delay_room.py <run_dir>...
import sys, glob, numpy as np, pyarrow.parquet as pq
for R in sys.argv[1:]:
    ws, sm, big, smalone = [], 0, 0, 0
    for f in glob.glob(R + "/raw/cost_log/*.parquet"):
        t = pq.read_table(f, columns=["wall_start_ms", "groups"]); seen = set()
        for w, g in zip(t["wall_start_ms"].to_numpy(), t["groups"].to_pylist()):
            if not (3.6e6 <= w < 12.6e6) or w in seen: continue
            seen.add(w); ws.append(w)
            pf = [grp["prefill_tokens"] for grp in g]
            s = sum(1 for x in pf if 0 < x <= 512); b = any(x > 512 for x in pf)
            sm += s; big += b; smalone += s if not b else 0
    n = len(ws); dt = np.diff(np.sort(ws)).mean()
    print("==", R.split("runs/")[1], f"iterations {n}, mean iteration {dt:.1f} ms")
    print(f"  small-prefill rank events per iteration {sm/n:.3f}; {100*smalone/max(sm,1):.0f}% of them in iterations with no big prefill (these lengthen the iteration)")
    print(f"  iterations with a big (>512) prefill on some rank: {100*big/n:.1f}% -> mean wait to the next one ~{n/max(big,1):.1f} iterations (~{dt*n/max(big,1):.0f} ms)")
    print(f"  to put k small prefills in one iteration by pure batching: wait ~k/{sm/n:.2f} iterations, e.g. k=4: {4/(sm/n):.0f} it (~{4/(sm/n)*dt/1000:.1f} s), k=8: {8/(sm/n):.0f} it (~{8/(sm/n)*dt/1000:.1f} s)")
