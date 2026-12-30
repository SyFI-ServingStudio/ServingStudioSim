"""MiniMax-M4 AgentX source trace: every root tree of the uncapped corpus from turn 0, recycled, raw waits.

    uv run python trace/m4/agentx_source/prepare.py <graph.json.gz> <traces.jsonl> <out.csv> [--copies 4]

<graph.json.gz> is stage 1 of the AgentX conversion (`trace/agentx/aiperf_graph.py`) on the uncapped corpus
`semianalysisai/cc-traces-weka-062126` (393 root traces, 98,827 requests; trace/pd_cluster/make_all.sh builds it as
`agentx_graph_062126_full.json.gz`); <traces.jsonl> is that corpus. Stage 2 is `trace/agentx/agentx_to_sessions.py`'s
converter with no snapshot lanes (`--concurrency 0`), `--copies` x 393 trees from turn 0 in sampler order, recorded
output lengths (`--mode full`), cross-stream prefix and prefix breaks on, and no wait cap: the simulator applies the
300 s tree idle cap at run time (`workload.tree_idle_cap_s`), so the file keeps every recorded tool wait.

Rows are the converter's in its own order; the columns are its session-execution-v2 columns plus `prefix_from` /
`prefix_from_len`, written as the M4 study wrote them (arrival 0, waits as Python floats, CRLF rows), so the output
hashes to the file the MiniMax-M4 report runs used. Writes <out.csv> and <out>.manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agentx"))
from agentx_to_sessions import Converter, Corpus, corpus_ref  # noqa: E402

COLUMNS = ["request_id", "session_id", "round_idx", "arrival_time_ms", "prefix_len", "input_len", "output_len",
           "tool_wait_after_ms", "spawned_by", "spawn_wait_ms", "depends_on", "prefix_from", "prefix_from_len"]


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("graph", type=Path)
    ap.add_argument("traces", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--copies", type=int, default=4, help="passes over the root trees (trees = copies x roots)")
    a = ap.parse_args()

    graph = json.load(gzip.open(a.graph))
    params = argparse.Namespace(concurrency=0, recycles=a.copies * len(graph["roots"]), mode="full",
                                warmup_per_lane=0, tree_idle_cap_s=math.inf, cross_stream_prefix=True,
                                cross_stream_breaks=True, seed=20260707, start_min=0.25, start_max=0.75)
    conv = Converter(Corpus(graph, a.traces), params)
    conv.run()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in conv.rows:
            w.writerow([r.rid, r.sid, r.k, 0, r.prefix, r.inp, r.out, r.wait, r.spawned_by,
                        "" if r.spawn_wait is None else r.spawn_wait, ";".join(r.depends_on), r.prefix_from,
                        r.prefix_from_len or ""])
    manifest = {
        "generator": "trace/m4/agentx_source/prepare.py",
        "graph": a.graph.name, "graph_sha256": sha(a.graph),
        "traces": corpus_ref(a.traces), "traces_sha256": graph["source_sha256"],
        "params": {"copies": a.copies, **{k: v for k, v in vars(params).items() if k != "tree_idle_cap_s"},
                   "tree_idle_cap_s": None},
        "roots": len(graph["roots"]),
        "rows": len(conv.rows), "sessions": len({r.sid for r in conv.rows}),
        "prompt_tokens": sum(r.prefix + r.inp for r in conv.rows),
        "prefix_tokens": sum(r.prefix for r in conv.rows),
        "output_tokens": sum(r.out for r in conv.rows),
        **conv.stats,
        "sha256": sha(a.out),
    }
    a.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
