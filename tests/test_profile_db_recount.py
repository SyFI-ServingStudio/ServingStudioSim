from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
import torch

from profiling.db import recount
from profiling.runners.attention.distinct_rows import distinct_block_tokens, distinct_rows

REPO = Path(__file__).resolve().parents[1]
KIND = "dsa_sparse_mla_prefill"


def test_distinct_rows_counts_a_shared_row_once() -> None:
    assert distinct_rows(torch, torch.tensor([[0, 3, -1], [3, 5, 0]])) == 3
    assert distinct_rows(torch, torch.tensor([[-1, -1]])) == 0
    assert distinct_rows(torch, torch.empty(0, 4, dtype=torch.int32)) == 0


def test_distinct_block_tokens_takes_the_longest_read_of_a_block() -> None:
    blocks = torch.tensor([[0, 2, -1], [2, 0, 1]])
    tokens = torch.tensor([[16, 4, 9], [7, 16, 16]])
    assert distinct_block_tokens(torch, blocks, tokens) == 16 + 7 + 16
    assert distinct_block_tokens(torch, torch.full((1, 2), -1), torch.ones(1, 2)) == 0


def _rows(db: Path) -> list[sqlite3.Row]:
    with closing(sqlite3.connect(db / f"{KIND}.db")) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(f"SELECT * FROM {KIND} ORDER BY id").fetchall()


def test_recount_rewrites_only_a_wrong_rate(tmp_path: Path) -> None:
    source = REPO / "profiling/profile_db" / f"{KIND}.db"
    with closing(sqlite3.connect(tmp_path / f"{KIND}.db")) as conn, conn:
        with closing(sqlite3.connect(source)) as stored:
            stored.backup(conn)
        conn.execute(
            f"DELETE FROM {KIND} WHERE id NOT IN"
            f" (SELECT id FROM {KIND} ORDER BY length(query_context_pairs), id LIMIT 4)"
        )
    recount.recount(tmp_path, [KIND], workers=1)
    right = _rows(tmp_path)
    with closing(sqlite3.connect(tmp_path / f"{KIND}.db")) as conn, conn:
        conn.execute(
            f"UPDATE {KIND} SET memory_bandwidth_gbps = 1.0 WHERE id = ?", (right[0]["id"],)
        )
    changed = recount.recount(tmp_path, [KIND], workers=1)
    assert sum(seen["changed"] for seen in changed.values()) == 1
    assert [tuple(row) for row in _rows(tmp_path)] == [tuple(row) for row in right]


def test_recount_refuses_a_kind_without_a_byte_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="MOVED_BYTES"):
        recount.recount(tmp_path, ["elementwise"], workers=1)
