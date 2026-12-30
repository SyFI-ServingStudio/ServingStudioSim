"""Repeat every tree of an AgentX session trace with disjoint ids, for runs at high tree concurrency.

    uv run python trace/m4/agentx_source/extend.py <src.csv> <out.csv> [--copies 4]

Copy c (0-based) of tree t becomes tree c*T + t (T = the source's tree count): the `<tree>_` prefix of every
session id (the `session_id` column and every request id: `request_id`, `spawned_by`, `depends_on`, `prefix_from`)
is shifted, so no two copies share a session, a dependency or a prefix source. Copies follow one another in source order; every other byte of a row is
the source's. Writes <out.csv> and <out>.manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

TREE = re.compile(rb"(?:(?<=session_)|(?<=,))([0-9]+)_(?=[a-z])")


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--copies", type=int, default=4)
    a = ap.parse_args()

    with a.src.open("rb") as f:
        header = next(f)
        rows = f.readlines()
    trees = 1 + max(int(m[1]) for row in rows for m in TREE.finditer(row))
    with a.out.open("wb") as out:
        out.write(header)
        for copy in range(a.copies):
            shift = copy * trees
            for row in rows:
                out.write(TREE.sub(lambda m: str(int(m[1]) + shift).encode() + b"_", row) if shift else row)
    manifest = dict(generator="trace/m4/agentx_source/extend.py", source=a.src.name, source_sha256=sha(a.src),
                    copies=a.copies, source_trees=trees, rows=a.copies * len(rows), sha256=sha(a.out))
    a.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
