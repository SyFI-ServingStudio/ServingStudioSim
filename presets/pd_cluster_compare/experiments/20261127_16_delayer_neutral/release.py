"""16_delayer_neutral: what the ranks that kept a denied pass mixed do on the pass that releases the wait.
For each maximal run of denied passes, take the non-prefillable non-neutral ranks of its last denied pass
and read their row on the next (allowed) pass: why, reads_started, fresh_stop, prefill_tokens (window 60-210).
Usage: uv run python logs/20261127_16_delayer_neutral/release.py <run_dir> ..."""
import sys, glob, collections
import numpy as np, pyarrow.parquet as pq
W0, W1 = 60 * 60e3, 210 * 60e3
for run in sys.argv[1:]:
    t = pq.read_table(glob.glob(f"{run}/raw/prefill_delayer_rank/*.parquet")[0],
                      columns=["pass", "time_ms", "partition_id", "allow", "prefillable", "why", "reads_started",
                               "fresh_stop", "prefill_tokens", "passed_over", "waiting"]).to_pydict()
    c = {k: np.asarray(v) for k, v in t.items()}
    passes = np.unique(c["pass"])
    nr = len(c["pass"]) // len(passes)
    assert nr * len(passes) == len(c["pass"])
    order = np.lexsort((c["partition_id"], c["pass"]))
    g = {k: v[order].reshape(len(passes), nr) for k, v in c.items()}
    allow = g["allow"][:, 0]
    tm = g["time_ms"][:, 0]
    cnt, n = collections.Counter(), 0
    for i in range(len(passes) - 1):
        if not allow[i] and allow[i + 1] and W0 <= tm[i] < W1:
            n += 1
            for r in range(nr):
                if not g["prefillable"][i, r] and g["why"][i, r] != "kv_blocked":
                    j = i + 1
                    tag = (f"why={g['why'][j, r] or '-'} reads_started={int(g['reads_started'][j, r] > 0)} "
                           f"tokens={int(g['prefill_tokens'][j, r] > 0)} stop={g['fresh_stop'][j, r] or '-'}")
                    cnt[tag] += 1
    print(f"== {run}: releases={n}; blocking ranks on the releasing pass (per release):")
    for k, v in cnt.most_common(8):
        print(f"  {v / n:.2f}  {k}")
