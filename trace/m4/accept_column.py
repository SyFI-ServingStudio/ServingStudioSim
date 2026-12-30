"""Add or drop the `accept_rate` column (the `speculative` tag) of a session trace.

    uv run python trace/m4/accept_column.py <src.csv> <out.csv> --add P      # colocated traces: P on every row
    uv run python trace/m4/accept_column.py <src.csv> <out.csv> --drop --crlf

--add P appends the column with the same per-position acceptance P on every row (the MiniMax-M4 colocated runs use
the decode traces' scalar 0.825871: (1 - p^8) / (1 - p) = 4.50 tokens per verify step at 7 drafts). P may also be a
chain "[p1, p2, ...]", one probability per draft position (the PD trace: decode/chain_fit.py's, at depth 7). --drop removes
it (the prefill traces: `trace/pd_cluster/v31_for_sim.py` always writes one). Every other field is the source's.
--crlf ends rows with CRLF, the csv module's default, as the study's v31w300r10.csv was written; without it rows end
with LF. Writes <out.csv> and <out>.manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

COLUMN = "accept_rate"


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    edit = ap.add_mutually_exclusive_group(required=True)
    edit.add_argument("--add", metavar="P", help="acceptance written on every row: a number, or a JSON list per position")
    edit.add_argument("--drop", action="store_true")
    ap.add_argument("--crlf", action="store_true", help="CRLF row ends (default LF)")
    a = ap.parse_args()
    if a.add is not None:
        json.loads(a.add)
    rows = 0
    with a.src.open(newline="") as f, a.out.open("w", newline="") as g:
        r = csv.reader(f)
        w = csv.writer(g, lineterminator="\r\n" if a.crlf else "\n")
        header = next(r)
        if a.drop:
            i = header.index(COLUMN)
            w.writerow(header[:i] + header[i + 1:])
            for row in r:
                w.writerow(row[:i] + row[i + 1:])
                rows += 1
        else:
            if COLUMN in header:
                raise SystemExit(f"{a.src} already has {COLUMN}")
            w.writerow(header + [COLUMN])
            for row in r:
                w.writerow(row + [a.add])
                rows += 1
    manifest = dict(generator="trace/m4/accept_column.py", source=a.src.name, source_sha256=sha(a.src),
                    edit="drop" if a.drop else "add", accept_rate=None if a.drop else a.add, crlf=a.crlf,
                    rows=rows, sha256=sha(a.out))
    a.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
