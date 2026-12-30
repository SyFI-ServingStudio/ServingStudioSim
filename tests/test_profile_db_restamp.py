from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from profiling.db import restamp
from profiling.db.storage import RUN_SCHEMA, kind_table_schema, run_key

REPO = Path(__file__).resolve().parents[1]
CSV_HEADER = ",".join(restamp.FIELDS)
UNKNOWN = ("unknown", "13.0", "580.196.07", None)
COMMIT = "4eba78331fbc37cee9d3701c341ed14b65fa5973"


def _make_db(root: Path, run_at: list[int], stamp: str = "unknown") -> int:
    """One `toy` kind table on B300 with a row per `run_at`, all stamped `stamp`."""
    root.mkdir()
    with closing(sqlite3.connect(root / "toy.db")) as conn, conn:
        conn.execute(RUN_SCHEMA)
        conn.execute(
            kind_table_schema("toy", ['"m" INTEGER NOT NULL'], ['"time_ms" REAL NOT NULL'])
        )
        key = run_key(conn, (stamp, *UNKNOWN[1:]))
        for i, at in enumerate(run_at):
            conn.execute(
                "INSERT INTO toy (gpu_name, backend, m, args_hash, run_key, profiler_run_at,"
                " time_ms) VALUES ('NVIDIA B300', 'b', ?, ?, ?, ?, 1.0)",
                (i, bytes([i]) * 8, key, at),
            )
    return key


def _csv(path: Path, old_key: int, lines: list[tuple[str, str, int, str]]) -> Path:
    body = [CSV_HEADER] + [
        f"toy,NVIDIA B300,b,{old_key},{lo},{hi},{n},{commit},test" for lo, hi, n, commit in lines
    ]
    path.write_text("\n".join(body) + "\n")
    return path


def _stamps(root: Path) -> list[tuple[int, str]]:
    with closing(sqlite3.connect(root / "toy.db")) as conn:
        return conn.execute(
            "SELECT t.m, r.profiler_git_hash FROM toy t"
            " JOIN _profile_run r USING (run_key) ORDER BY t.m"
        ).fetchall()


def test_window_selects_rows_and_old_run_is_dropped(tmp_path: Path) -> None:
    db = tmp_path / "db"
    old = _make_db(db, [1_700_000_000, 1_700_000_060, 1_700_000_600])
    table = _csv(
        tmp_path / "t.csv",
        old,
        [
            ("2023-11-14T22:13:20Z", "2023-11-14T22:14:20Z", 2, COMMIT),
            ("2023-11-14T22:23:20Z", "2023-11-14T22:23:20Z", 1, f"{COMMIT}-dirty"),
        ],
    )

    result = restamp.apply(restamp.read_table(table), db)

    assert result.restamped_rows == 3
    assert _stamps(db) == [(0, COMMIT), (1, COMMIT), (2, f"{COMMIT}-dirty")]
    with closing(sqlite3.connect(db / "toy.db")) as conn:
        kept = conn.execute("SELECT cuda_version, driver_version FROM _profile_run").fetchall()
        assert conn.execute(
            "SELECT COUNT(*) FROM _profile_run WHERE run_key = ?", (old,)
        ).fetchone() == (0,)
    assert set(kept) == {("13.0", "580.196.07")}


def test_second_application_is_a_no_op(tmp_path: Path) -> None:
    db = tmp_path / "db"
    old = _make_db(db, [1_700_000_000])
    table = restamp.read_table(
        _csv(tmp_path / "t.csv", old, [("2023-11-14T22:13:20Z", "2023-11-14T22:13:20Z", 1, COMMIT)])
    )
    restamp.apply(table, db)

    again = restamp.apply(table, db)

    assert (again.restamped_rows, again.already_done_rows) == (0, 1)
    assert _stamps(db) == [(0, COMMIT)]


def test_row_count_mismatch_refuses(tmp_path: Path) -> None:
    db = tmp_path / "db"
    old = _make_db(db, [1_700_000_000, 1_700_000_060])
    table = _csv(
        tmp_path / "t.csv", old, [("2023-11-14T22:13:20Z", "2023-11-14T22:14:20Z", 3, COMMIT)]
    )

    with pytest.raises(ValueError, match="rows"):
        restamp.apply(restamp.read_table(table), db)
    assert _stamps(db) == [(0, "unknown"), (1, "unknown")]


def test_a_dirty_stamp_is_replaced_and_a_commit_is_not(tmp_path: Path) -> None:
    line = ("2023-11-14T22:13:20Z", "2023-11-14T22:13:20Z", 1, COMMIT)
    dirty = tmp_path / "dirty"
    key = _make_db(dirty, [1_700_000_000], f"{COMMIT}-dirty")
    restamp.apply(restamp.read_table(_csv(tmp_path / "d.csv", key, [line])), dirty)
    assert _stamps(dirty) == [(0, COMMIT)]

    clean = tmp_path / "clean"
    key = _make_db(clean, [1_700_000_000], "a" * 40)
    with pytest.raises(ValueError, match="a commit already"):
        restamp.apply(restamp.read_table(_csv(tmp_path / "c.csv", key, [line])), clean)


def test_line_without_commit_is_rejected(tmp_path: Path) -> None:
    table = _csv(
        tmp_path / "t.csv", 1, [("2023-11-14T22:13:20Z", "2023-11-14T22:13:20Z", 1, "unknown")]
    )

    with pytest.raises(ValueError, match="names no commit"):
        restamp.read_table(table)


def test_tracked_minimax_m4_table_parses() -> None:
    lines = restamp.read_table(REPO / "profiling/provenance_backfill/minimax_m4_unknown_hashes.csv")

    assert sum(line.rows for line in lines) == 49_946
    assert all(line.run_at_from <= line.run_at_to for line in lines)
