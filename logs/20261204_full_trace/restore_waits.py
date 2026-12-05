"""Restore capped waits in the supplied turn-zero trace from the original generator."""
import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

root = Path.cwd()
source = root.parent / "wt-pd-cluster"
sys.path.insert(0, str(source / "trace/agentx"))
from agentx_to_sessions import Converter, Corpus

manifest = json.loads((source / "trace/pd_cluster/agentx_turn0_150k.manifest.json").read_text())
graph = json.load(gzip.open(root.parent / "wt-ergo-align/trace/agentx_ergo" / manifest["graph"]))
converter = Converter(Corpus(graph, Path(manifest["traces"])), SimpleNamespace(mode="full", tree_idle_cap_s=float("inf")))
roots = graph["roots"]
waits = {}
for i, conversation in enumerate(roots):
    converter.tree(i, -1, conversation, None)
    for row in converter.rows:
        if row.wait >= 300000 or (row.spawn_wait or 0) >= 300000:
            key = (i, row.sid.split("_", 1)[1].encode(), row.k)
            waits[key] = (row.wait, row.spawn_wait)
    converter.rows.clear()
    converter.meta.clear()
src = root.parent / "wt-m4-workload/trace/m4_workload/agentx_turn0_150k_m4al45.csv"
dst = root / "trace/m4_full_trace/agentx_uncapped_m4al45.csv"
dst.parent.mkdir(parents=True, exist_ok=True)
changes = count = 0
with src.open("rb") as f, dst.with_suffix(".tmp").open("wb") as out:
    out.write(next(f))
    for line in f:
        count += 1
        if b",300000.000000," in line:
            cols = line.split(b",")
            tree, stream = cols[1].split(b"_", 1)
            pair = waits[int(tree) % len(roots), stream, int(cols[2])]
            for idx, value in zip((7, 9), pair):
                if cols[idx] == b"300000.000000" and value > 300000:
                    changes += 1
                    cols[idx] = f"{value:.6f}".encode()
            line = b",".join(cols)
        out.write(line)
assert count == manifest["rows"] and changes == manifest["waits_capped"], (count, changes)
dst.with_suffix(".tmp").replace(dst)
print(f"{count} rounds, {changes} waits restored across {manifest['trees']} trees")
