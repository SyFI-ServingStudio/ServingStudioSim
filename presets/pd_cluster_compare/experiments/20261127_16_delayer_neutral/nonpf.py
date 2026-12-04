"""16_delayer_neutral: why non-prefillable ranks are not prefillable (window 60-210 min), per rank-pass.
Classes for prefillable=False ranks: kv_blocked (neutral, logged), empty (waiting==0), started (a started
prompt with no chunk), reading (a tier read in flight after the fill), other; plus fresh_stop of the real fill.
Usage: uv run python logs/20261127_16_delayer_neutral/nonpf.py <run_dir> ..."""
import sys, glob, collections
import numpy as np, pyarrow.parquet as pq
W0, W1 = 60 * 60e3, 210 * 60e3
for run in sys.argv[1:]:
    t = pq.read_table(glob.glob(f"{run}/raw/prefill_delayer_rank/*.parquet")[0],
                      columns=["pass", "time_ms", "allow", "prefillable", "why", "waiting", "started",
                               "reading", "fresh_stop", "zero_reason", "prefill_tokens"]).to_pydict()
    c = {k: np.asarray(v) for k, v in t.items()}
    m = (c["time_ms"] >= W0) & (c["time_ms"] < W1)
    c = {k: v[m] for k, v in c.items()}
    npass = len(np.unique(c["pass"]))
    npf = ~c["prefillable"]
    cls = np.where(c["why"] == "kv_blocked", "kv_blocked",
          np.where(c["waiting"] == 0, "empty",
          np.where(c["started"] > 0, "started",
          np.where(c["reading"] > 0, "reading", "other"))))
    print(f"== {run}: passes={npass}, ranks/pass prefillable={(~npf).sum()/npass:.2f}")
    for allow in (True, False):
        sel = npf & (c["allow"] == allow)
        np_ = len(np.unique(c["pass"][c["allow"] == allow]))
        cnt = collections.Counter(cls[sel])
        print(f"  allow={allow} passes={np_}: non-prefillable ranks/pass by class " +
              " ".join(f"{k}={v/max(np_,1):.2f}" for k, v in sorted(cnt.items())))
        fs = collections.Counter(c["fresh_stop"][sel & (cls == "other")])
        print(f"    'other' fill fresh_stop: " + " ".join(f"{k or '-'}={v/max(np_,1):.2f}" for k, v in fs.most_common(6)))
        zr = collections.Counter(c["zero_reason"][sel])
        print(f"    zero_reason: " + " ".join(f"{k or '-'}={v/max(np_,1):.2f}" for k, v in zr.most_common(6)))
