"""Fold retiring worktrees' working profile.db rows into the shared DB (ServingStudioSim/profiling/profile.db).

Insert-only: a row whose semantic key is new is added; a key already in the shared DB keeps the shared value
(conflicts are listed in the per-lane report, not applied). The shared DB is backed up first and replaced
atomically after each lane. Run from wt-pd-cluster with `uv run python`.

    uv run python logs/20261128_00_merge_test/fold_db.py OUTDIR LANE_DB...
"""
import json
import os
import shutil
import sqlite3
import sys
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from profiling.db import merge as m

SHARED = Path("/raid/kanzhu/ServingStudio/ServingStudioSim/profiling/profile.db")


def fold(lane_db: Path, outdir: Path) -> dict:
    tmp = SHARED.with_name(".profile.db.fold.tmp")
    tmp.unlink(missing_ok=True)
    with closing(m._connect_read_only(SHARED)) as left, closing(m._connect_read_only(lane_db)) as right:
        m._validate_database(left, SHARED)
        m._validate_database(right, lane_db)
        m._validate_compatible_metadata(m._read_metadata(left, SHARED), m._read_metadata(right, lane_db))
        with closing(sqlite3.connect(tmp)) as out:
            out.row_factory = sqlite3.Row
            left.backup(out)
            stats, conflicts = m._merge_tables(left, right, out)
            out.commit()
            m._validate_quick_check(out, tmp)
    inserted = sum(s.inserted_rows for s in stats)
    if inserted:
        os.replace(tmp, SHARED)
    else:
        tmp.unlink()
    rep = {
        "lane_db": str(lane_db),
        "inserted": inserted,
        "conflicts_kept_shared": len(conflicts),
        "tables": [asdict(s) for s in stats if s.inserted_rows or s.conflict_rows],
        "conflicts": [c.to_dict() if hasattr(c, "to_dict") else asdict(c) for c in conflicts][:200],
    }
    name = lane_db.parts[-3]
    (outdir / f"fold_{name}.json").write_text(json.dumps(rep, indent=1, default=str))
    return rep


def main() -> None:
    outdir = Path(sys.argv[1])
    outdir.mkdir(parents=True, exist_ok=True)
    backup = outdir / "shared_profile_before_fold.db"
    if not backup.exists():
        shutil.copy2(SHARED, backup)
    for p in sys.argv[2:]:
        r = fold(Path(p).resolve(), outdir)
        print(f"{p}: inserted {r['inserted']}, conflicts kept shared {r['conflicts_kept_shared']}", flush=True)


if __name__ == "__main__":
    main()
