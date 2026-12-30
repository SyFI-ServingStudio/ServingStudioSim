"""Back-fill the profiler commit of rows whose stamp does not name the code they ran.

A row measured from a tree without git metadata (a code tarball on a remote
node, an exported release directory) was stamped ``unknown``, and one measured
beside any uncommitted edit under ``profiling/`` was stamped ``<commit>-dirty``,
whether or not its own runner was edited. When the code it ran is known, a
back-fill table names it. Each table line selects
rows by ``(table, gpu_name, backend, old run_key)`` and a ``profiler_run_at``
window, and gives the commit to stamp (``-dirty`` when the tree carried edits
on top of it). The line's ``rows`` count must match the database exactly, so a
table written for one database cannot silently restamp another.

The run tuple keeps its CUDA, driver and backend versions; only the hash
changes. Because a row references its run by a content key, every selected row
moves to the key of the new tuple, and a run no row references any more is
dropped. Applying a table twice is a no-op: lines whose rows already carry the
new stamp are counted as done.

The table's ``evidence`` column records where each commit was read from;
``profiling/provenance_backfill/`` keeps the tables that were applied.

    uv run python -m profiling.db.restamp <table.csv> <profile_db dir>
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from profiling.db import layout
from profiling.db.storage import RUN_COLUMNS, RUN_TABLE, quote, run_key

UNKNOWN_HASH = "unknown"
DIRTY_SUFFIX = "-dirty"
FIELDS = (
    "table",
    "gpu_name",
    "backend",
    "old_run_key",
    "profiler_run_at_from",
    "profiler_run_at_to",
    "rows",
    "profiler_git_hash",
    "evidence",
)


@dataclass(frozen=True)
class Restamp:
    table: str
    gpu_name: str
    backend: str
    old_run_key: int
    run_at_from: int
    run_at_to: int
    rows: int
    profiler_git_hash: str


def _epoch(text: str) -> int:
    return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())


def read_table(path: Path | str) -> list[Restamp]:
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"{path}: columns must be {', '.join(FIELDS)}")
        lines = [
            Restamp(
                table=row["table"],
                gpu_name=row["gpu_name"],
                backend=row["backend"],
                old_run_key=int(row["old_run_key"]),
                run_at_from=_epoch(row["profiler_run_at_from"]),
                run_at_to=_epoch(row["profiler_run_at_to"]),
                rows=int(row["rows"]),
                profiler_git_hash=row["profiler_git_hash"],
            )
            for row in reader
        ]
    for line in lines:
        if not line.profiler_git_hash or line.profiler_git_hash == UNKNOWN_HASH:
            raise ValueError(f"{path}: {line} names no commit")
    return lines


@dataclass(frozen=True)
class RestampResult:
    restamped_rows: int
    already_done_rows: int
    skipped_lines: int  # the table is absent from this database


def apply(lines: list[Restamp], db_dir: Path | str) -> RestampResult:
    """Restamp ``lines`` in the per-kind profile DB directory ``db_dir``, in place."""
    root = layout.require_directory(db_dir)
    restamped = done = skipped = 0
    by_table: dict[str, list[Restamp]] = {}
    for line in lines:
        by_table.setdefault(line.table, []).append(line)
    for table, table_lines in sorted(by_table.items()):
        path = layout.kind_file(root, table)
        if not path.exists():
            skipped += len(table_lines)
            continue
        with closing(sqlite3.connect(path)) as conn, conn:
            touched: set[int] = set()
            for line in table_lines:
                n, already = _apply_line(conn, line)
                restamped += n
                done += already
                touched.add(line.old_run_key)
            for key in touched:
                if not _referenced(conn, key):
                    conn.execute(f"DELETE FROM {RUN_TABLE} WHERE run_key = ?", (key,))
    return RestampResult(restamped, done, skipped)


def _apply_line(conn: sqlite3.Connection, line: Restamp) -> tuple[int, int]:
    stored = conn.execute(
        f"SELECT {', '.join(RUN_COLUMNS)} FROM {RUN_TABLE} WHERE run_key = ?",
        (line.old_run_key,),
    ).fetchone()
    where = "gpu_name = ? AND backend = ? AND run_key = ? AND profiler_run_at BETWEEN ? AND ?"
    table = quote(line.table)
    if stored is not None:
        if stored[0] != UNKNOWN_HASH and not stored[0].endswith(DIRTY_SUFFIX):
            raise ValueError(f"run {line.old_run_key} is stamped {stored[0]!r}, a commit already")
        new_key = run_key(conn, (line.profiler_git_hash, *stored[1:]))
        args = (line.gpu_name, line.backend, line.old_run_key, line.run_at_from, line.run_at_to)
        found = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", args).fetchone()[0]
        if found == line.rows:
            conn.execute(f"UPDATE {table} SET run_key = ? WHERE {where}", (new_key, *args))
            return found, 0
        if found:
            raise ValueError(f"{line}: {found} rows match, the table says {line.rows}")
    # Nothing left under the old key: done earlier when the new stamp holds the rows.
    done = conn.execute(
        f"SELECT COUNT(*) FROM {table} t JOIN {RUN_TABLE} r ON r.run_key = t.run_key "
        "WHERE t.gpu_name = ? AND t.backend = ? AND t.profiler_run_at BETWEEN ? AND ? "
        "AND r.profiler_git_hash = ?",
        (line.gpu_name, line.backend, line.run_at_from, line.run_at_to, line.profiler_git_hash),
    ).fetchone()[0]
    if done < line.rows:
        raise ValueError(f"{line}: rows not found under the old or the new stamp")
    return 0, line.rows


def _referenced(conn: sqlite3.Connection, key: int) -> bool:
    tables = [
        str(name)
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        if not str(name).startswith(("_", "sqlite"))
    ]
    for name in tables:
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info({quote(name)})")}
        if (
            "run_key" in columns
            and conn.execute(
                f"SELECT 1 FROM {quote(name)} WHERE run_key = ? LIMIT 1", (key,)
            ).fetchone()
        ):
            return True
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("table", type=Path, help="Back-fill CSV.")
    parser.add_argument("db", type=Path, help="Per-kind profile DB directory, changed in place.")
    args = parser.parse_args(argv)
    result = apply(read_table(args.table), args.db)
    print(
        f"restamped {result.restamped_rows} rows; {result.already_done_rows} already stamped; "
        f"{result.skipped_lines} lines name tables absent from {args.db}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
