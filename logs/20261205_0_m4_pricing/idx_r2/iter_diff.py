"""Per-slot diff over iterations whose batch (groups) is identical on both sides, aligned by iter_id
until the schedules diverge. usage: python iter_diff.py <run A> <run B>"""
import json, sys
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq

def load(run):
    raw = Path(run) / "raw"
    man = next((raw / "cost_manifest").glob("*.json"))
    secs = {s["section"]: [x["name"] for x in s["slots"]] for s in json.loads(man.read_text())["sections"]}
    rows = []
    for pf in sorted((raw / "cost_log").glob(f"{man.stem}*.parquet")):
        t = pq.read_table(pf, columns=["iter_id", "section", "layer", "groups", "slot_time_ms"]).to_pylist()
        rows += t
    return secs, rows

sa, ra = load(sys.argv[1]); sb, rb = load(sys.argv[2])
diff = defaultdict(lambda: [0.0, 0.0]); n = 0; slots_same = sa == sb
for x, y in zip(ra, rb):
    if (x["iter_id"], x["section"], x["layer"], json.dumps(x["groups"])) != (y["iter_id"], y["section"], y["layer"], json.dumps(y["groups"])):
        break
    n += 1
    na, nb = sa[x["section"]], sb[y["section"]]
    for k, v in zip(na, x["slot_time_ms"]): diff[k][0] += v
    for k, v in zip(nb, y["slot_time_ms"]): diff[k][1] += v
print(f"aligned rows with identical batches: {n}; manifests identical: {slots_same}")
if not slots_same:
    for s in sa: print(s, "only A:", sorted(set(sa[s]) - set(sb.get(s, []))), "only B:", sorted(set(sb.get(s, [])) - set(sa[s])))
for k, (a, b) in sorted(diff.items()):
    if abs(a - b) > 1e-6 * max(1, abs(a)): print(f"{k:70s} {a:12.3f} {b:12.3f} {b-a:+12.3f}")
