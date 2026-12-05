"""Join raw BATCH/BYTES/FLOOR records by physical shape, without extrapolating misses.

Examples: python summarize_batched.py --out evidence/batched.csv tmp/decode/logs/268*.log
Inputs should be the original worker logs, not tmux wrappers with duplicate stdout.
"""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("logs", type=Path, nargs="+")
p.add_argument("--out", type=Path, required=True)
p.add_argument("--require-complete", action="store_true")
a = p.parse_args()
records = defaultdict(lambda: defaultdict(list))
floors = {}
pools = {}
jobs = defaultdict(set)
for path in a.logs:
    lines = path.read_text().splitlines()
    if not any(s.startswith("L2,") and int(s.split(",")[3]) >= 256 << 20 for s in lines):
        continue
    for line in lines:
        if line.startswith("BATCH,"):
            _, h, b, g, c, n, rep, pool, t = line.split(",")
            key = tuple(map(int, (h, b, g, c)))
            records[key][n].append(float(t))
            pools[key] = int(pool)
            jobs[key].add(path.stem)
        elif line.startswith("BYTES,"):
            _, sh, unique, r, w, f = line.split(",")
            nr, c, h, g = map(int, sh.split(":"))
            key = (h, nr // g, g, c)
            floors[key] = [int(unique), int(r), int(w), float(f), math.inf]
            jobs[key].add(path.stem)
        elif line.startswith("FLOOR,"):
            _, sh, stage, tma, t = line.split(",")
            nr, c, h, g = map(int, sh.split(":"))
            key = (h, nr // g, g, c)
            if key in floors:
                floors[key][4] = min(floors[key][4], float(t))
names = ["split", "cute", "gluon_paged_tcgen05", "flashmla_native"]
a.out.parent.mkdir(parents=True, exist_ok=True)
with a.out.open("w") as out:
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "H",
            "requests",
            "width",
            "context",
            "pool_GiB",
            "unique_selected_tokens",
            "read_bytes",
            "write_bytes",
            "flat_us",
            "page_us",
            "MMA_us_3.053PF",
            "exp_us_4.4T_nominal",
            *[n + "_us" for n in names],
            "fastest",
            "winner_us",
            "winner_pct_page",
            "jobs",
        ]
    )
    for key in sorted(records):
        d = records[key]
        h, b, g, c = key
        r = b * g
        f = floors.get(key, ["", "", "", float("nan"), float("nan")])
        mtoken = r * 2048 - b * g * (g - 1) // 2
        times = {n: statistics.median(v) for n, v in d.items()}
        best = min(times, key=times.get)
        if a.require_complete and (not all(n in times for n in names) or not math.isfinite(f[-1])):
            raise ValueError(f"incomplete row: {key}, {list(times)}")
        fmt = lambda v: round(v, 3) if math.isfinite(v) else ""
        w.writerow(
            [
                *key,
                pools[key] / (1 << 30),
                *f[:3],
                fmt(f[3]),
                fmt(f[4]),
                round(896 * mtoken * h / 3.053e9, 3),
                round(mtoken * h / 4.4e6, 3),
                *[fmt(times.get(n, math.nan)) for n in names],
                best,
                fmt(times[best]),
                fmt(100 * times[best] / f[4]),
                "|".join(sorted(jobs[key])),
            ]
        )
print(f"{len(records)} measured shapes -> {a.out}")
