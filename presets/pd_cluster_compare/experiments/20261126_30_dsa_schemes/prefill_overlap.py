# How many DP ranks prefill in the same (lockstep) iteration of a colo DP8 run (window 1-3.5 h): per iteration
# (cost_log row, deduped by wall_start_ms), groups = DP ranks; count ranks with prefill tokens. Also the share
# of iterations whose prefill is all small (every prefilling rank has <= 512 new tokens).
# Run from wt-pd-cluster: uv run --no-sync python logs/20261126_30_dsa_schemes/prefill_overlap.py <run_dir>...
import sys, glob, collections, pyarrow.parquet as pq
for R in sys.argv[1:]:
    cnt = collections.Counter(); small = collections.Counter(); ngroups = collections.Counter()
    for f in glob.glob(R + "/raw/cost_log/*.parquet"):
        t = pq.read_table(f, columns=["wall_start_ms", "groups"]); seen = set()
        for w, g in zip(t["wall_start_ms"].to_numpy(), t["groups"].to_pylist()):
            if not (3.6e6 <= w < 12.6e6) or w in seen: continue
            seen.add(w); ngroups[len(g)] += 1
            pf = [grp["prefill_tokens"] for grp in g if grp["prefill_tokens"] > 0]
            cnt[len(pf)] += 1
            if pf and max(pf) <= 512: small[len(pf)] += 1
    n = sum(cnt.values())
    print("==", R.split("runs/")[1], f"iterations {n}, groups/iter {dict(ngroups)}")
    print("  ranks prefilling per iteration: " + "  ".join(f"{k}:{100*v/n:.1f}%" for k, v in sorted(cnt.items())))
    m = sum(v for k, v in cnt.items() if k > 0)
    print(f"  mean ranks prefilling | iterations with prefill: {sum(k*v for k,v in cnt.items())/max(m,1):.2f}; all-small iterations {100*sum(small.values())/n:.1f}% (mean ranks {sum(k*v for k,v in small.items())/max(sum(small.values()),1):.2f})")
