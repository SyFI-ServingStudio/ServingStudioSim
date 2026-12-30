"""TraceLab v3.1 preserving, as the MiniMax-M4 study read it: the float columns in Python's shortest form.

    uv run python trace/m4/v31_source.py <data/tracelab-v3.1-pd/v31pd_preserving.csv> <out.csv>

Only `arrival_time_ms` and `tool_wait_after_ms` change, and only in spelling (`566.000000` -> `566.0`, the form a
pandas round trip writes); every value, row and column is the source's. The study's derived traces copy these
fields verbatim, so their hashes depend on it. Writes <out.csv> and <out>.manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

FLOAT_COLUMNS = ("arrival_time_ms", "tool_wait_after_ms")


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    rows = 0
    with a.src.open(newline="") as f, a.out.open("w", newline="") as g:
        r = csv.reader(f)
        w = csv.writer(g, lineterminator="\n")
        header = next(r)
        w.writerow(header)
        floats = [header.index(c) for c in FLOAT_COLUMNS]
        for row in r:
            for i in floats:
                if row[i]:
                    row[i] = repr(float(row[i]))
            w.writerow(row)
            rows += 1
    manifest = dict(generator="trace/m4/v31_source.py", source=a.src.name, source_sha256=sha(a.src), rows=rows,
                    sha256=sha(a.out))
    a.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
