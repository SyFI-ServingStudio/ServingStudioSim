"""Per-slot GPU-time diff between two runs of the same preset (cost_log + cost_manifest).
usage: python leaf_diff.py <run A dir> <run B dir>   (dirs that contain raw/)
Prints, per slot name, summed slot_time_ms over all iterations on both sides, for slots that differ;
plus iteration counts and summary.json differences."""
import json, sys
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq


def load(run):
    raw = Path(run) / "raw"
    out = defaultdict(float)
    iters = 0
    for man in sorted((raw / "cost_manifest").glob("*.json")):
        secs = {s["section"]: [x["name"] for x in s["slots"]] for s in json.loads(man.read_text())["sections"]}
        for pf in sorted((raw / "cost_log").glob(f"{man.stem}*.parquet")):
            t = pq.read_table(pf, columns=["section", "slot_time_ms"]).to_pydict()
            for sec, times in zip(t["section"], t["slot_time_ms"]):
                names = secs[sec]
                if sec == "iter":
                    iters += 1
                for n, v in zip(names, times):
                    out[n] += v
    return out, iters


a, ia = load(sys.argv[1])
b, ib = load(sys.argv[2])
print(f"iter rows A={ia} B={ib}")
tot_a, tot_b = sum(a.values()), sum(b.values())
print(f"total slot ms A={tot_a:.1f} B={tot_b:.1f}")
for n in sorted(set(a) | set(b)):
    x, y = a.get(n, 0.0), b.get(n, 0.0)
    if abs(x - y) > 1e-6 * max(1.0, abs(x)):
        print(f"{n:70s} {x:14.3f} {y:14.3f} {y - x:+12.3f}")
sa = json.loads((Path(sys.argv[1]) / "summary.json").read_text())
sb = json.loads((Path(sys.argv[2]) / "summary.json").read_text())
print("summary diff:", {k: (sa.get(k), sb.get(k)) for k in set(sa) | set(sb) if sa.get(k) != sb.get(k)})
