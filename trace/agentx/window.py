"""AgentX measurement window of a Sim run: AIPerf's profiling phase, from the trace's .requests.csv sidecar.

    uv run python trace/agentx/window.py <run log_dir> <trace.csv> [--duration-s 900]

AIPerf profiles only after the warm-up phase has drained, for --benchmark-duration seconds. Here the window opens
when the last `phase == warmup` request of the trace completes and lasts --duration-s; a request counts when it
is a profiling request whose first token falls inside the window. Rows of `raw/request_slo.parquet` are matched to
trace rows by dense request id (= row order of the trace CSV, checked against the declared prefix and input).

Prints JSON: window bounds, requests counted, req/s, TTFT p50/p90/p99 (ms), and the prefix-cache hit share of the
counted prompts (hit / (declared prefix + fresh)), the closest analogue of AIPerf's cache_read / prompt.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log_dir", type=Path)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--duration-s", type=float, default=900.0)
    a = ap.parse_args()

    with open(a.trace, newline="") as f:
        rows = [(int(r["prefix_len"]), int(r["input_len"])) for r in csv.DictReader(f)]
    with open(a.trace.with_suffix(".requests.csv"), newline="") as f:
        phase = np.array([r["phase"] == "warmup" for r in csv.DictReader(f)])
    assert len(phase) == len(rows), "sidecar and trace disagree on row count"

    t = pq.read_table(a.log_dir / "raw" / "request_slo.parquet").to_pydict()
    rid = np.array(t["request_id"], dtype=np.int64)
    prompt = np.array([rows[i][0] + rows[i][1] for i in rid])
    seen = np.array(t["declared_prefix_tokens"], dtype=np.int64) + np.array(t["fresh_prompt_tokens"], dtype=np.int64)
    mismatch = int((seen != prompt).sum())
    done = np.array(t["completed"])
    arrival = np.array(t["arrival_time_ms"])
    ttft = np.array([np.nan if v is None else v for v in t["ttft_ms"]])
    finish = np.array([np.nan if v is None else v for v in t["finish_decode_time_ms"]])
    warm = phase[rid]

    if not (done[warm]).all() or warm.sum() != phase.sum():
        raise SystemExit("not every warm-up request completed; no profiling window")
    start = float(np.nanmax(finish[warm]))
    end = start + a.duration_s * 1000.0
    sim_ms = json.loads((a.log_dir / "summary.json").read_text())["sim_ms"]
    if sim_ms < end:
        raise SystemExit(f"the run ends at {sim_ms:.0f} ms, before the window closes at {end:.0f} ms; raise duration_ms")
    first = arrival + ttft
    sel = ~warm & done & (first >= start) & (first < end)
    hit = np.array([0 if v is None else v for v in t["prefix_cache_hit_tokens"]], dtype=np.int64)
    out = dict(
        window_ms=[start, end],
        counted=int(sel.sum()),
        req_per_s=float(sel.sum() / a.duration_s),
        ttft_ms={q: float(np.percentile(ttft[sel], int(q[1:]))) for q in ("p50", "p90", "p99")},
        cache_hit_share=float(hit[sel].sum() / prompt[sel].sum()),
        prompt_mismatch_rows=mismatch,
    )
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
