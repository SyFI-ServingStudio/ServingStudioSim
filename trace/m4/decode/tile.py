"""Tile a decode trace: K copies, each shuffled with its own seed, ids and arrivals renumbered.

    uv run python trace/m4/decode/tile.py <name>.csv <K>   -> <name>_x<K>.csv (+ .manifest.json) beside it

An ideal device standing for 64 GPUs drains one copy of the AgentX fold (395,308 requests) in under an hour at
c >= 64, so a 3 h run needs several copies (x16 AgentX, x8 TraceLab v3.1). Copy c is the source shuffled with
random.Random(c). Rows keep their (prefix, output, accept) values; `id` and `arrival_time` become 0, 1, 2, ...
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("copies", type=int)
    a = ap.parse_args()
    with a.src.open() as f:
        r = csv.reader(f)
        head = next(r)
        rows = list(r)
    i_id, i_arr = head.index("id"), head.index("arrival_time")
    out = a.src.with_name(f"{a.src.stem}_x{a.copies}.csv")
    n = 0
    with out.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        for copy in range(a.copies):
            order = rows[:]
            random.Random(copy).shuffle(order)
            for row in order:
                row = row[:]
                row[i_id] = row[i_arr] = str(n)
                w.writerow(row)
                n += 1
    manifest = dict(generator="trace/m4/decode/tile.py", source=a.src.name, source_sha256=sha(a.src),
                    copies=a.copies, rows=n, sha256=sha(out))
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
