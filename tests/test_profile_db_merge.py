"""Merging two profile DB directories (``profiling.db.layout``) kind file by kind file."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from launcher.__main__ import main as launcher_main
from profiling.db import layout, storage
from profiling.db.merge import merge_profile_databases
from profiling.db.migrate import migrate_connection


def _create_profile_db(
    root: Path,
    *,
    table_rows: dict[str, list[dict[str, object]]],
    schema_hash: str | None = None,
) -> None:
    """A profile DB directory with one kind file per ``table_rows`` entry."""
    root.mkdir(parents=True, exist_ok=True)
    for table_name, rows in table_rows.items():
        with closing(sqlite3.connect(layout.kind_file(root, table_name))) as conn, conn:
            migrate_connection(conn)
            conn.execute(storage.RUN_SCHEMA)
            if schema_hash is not None:
                conn.execute(
                    "UPDATE _db_metadata SET value = ? WHERE key = 'schema_hash'",
                    (schema_hash,),
                )
            conn.execute(
                storage.kind_table_schema(
                    table_name, ["m INTEGER NOT NULL"], ["time_ms REAL NOT NULL"]
                )
            )
            for row in rows:
                values = _profile_row(conn, **row)
                columns = ", ".join(values)
                placeholders = ", ".join("?" for _ in values)
                conn.execute(
                    f"INSERT INTO {table_name} ({columns}) VALUES ({placeholders})",
                    tuple(values.values()),
                )


def _profile_row(
    conn: sqlite3.Connection,
    *,
    m: int,
    time_ms: float,
    profiler_git_hash: str = "commit",
    backend: str = "torch",
    gpu_name: str = "NVIDIA B200",
    backend_version: str | None = "2.8.0",
    created_at: int = 1767225600,
) -> dict[str, object]:
    return {
        "gpu_name": gpu_name,
        "backend": backend,
        "m": m,
        "args_hash": storage.args_hash({"m": m}, {"m": "INTEGER"}),
        "run_key": storage.run_key(conn, (profiler_git_hash, "13.0", "580.65.06", backend_version)),
        "profiler_run_at": 1767225600,
        "verified": 1,
        "time_ms": time_ms,
        "created_at": created_at,
    }


def _rows(root: Path, table_name: str) -> list[sqlite3.Row]:
    with closing(sqlite3.connect(layout.kind_file(root, table_name))) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(
            f"{storage.logical_select(conn, table_name)} ORDER BY m, backend, gpu_name"
        ).fetchall()


def _sha256(root: Path) -> dict[str, str]:
    """Every file under the directory ``root`` by name, with its sha256."""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.iterdir())
    }


def test_launcher_merge_db_preserves_one_sided_rows_and_tables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    output = tmp_path / "merged"
    _create_profile_db(
        left,
        table_rows={"single_gemm": [{"m": 1, "time_ms": 1.0, "profiler_git_hash": "left-commit"}]},
    )
    _create_profile_db(
        right,
        table_rows={
            "single_gemm": [{"m": 2, "time_ms": 2.0, "profiler_git_hash": "right-commit"}],
            "branch_only_kernel": [{"m": 3, "time_ms": 3.0, "profiler_git_hash": "right-commit"}],
        },
    )
    input_hashes = (_sha256(left), _sha256(right))

    exit_code = launcher_main(
        [
            "kernel-profile",
            "merge-db",
            str(left),
            str(right),
            "--output",
            str(output),
            "--json",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["summary"] == {
        "conflict_rows": 0,
        "duplicate_rows": 0,
        "inserted_rows": 2,
        "left_rows": 1,
        "replaced_rows": 0,
        "right_rows": 2,
        "table_count": 2,
    }
    assert [(row["m"], row["profiler_git_hash"]) for row in _rows(output, "single_gemm")] == [
        (1, "left-commit"),
        (2, "right-commit"),
    ]
    assert _rows(output, "branch_only_kernel")[0]["profiler_git_hash"] == "right-commit"
    assert (_sha256(left), _sha256(right)) == input_hashes
    assert Path(f"{output}.merge-report.json").is_file()


def test_merge_db_deduplicates_identical_semantic_rows(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    output = tmp_path / "merged"
    shared = {"m": 1, "time_ms": 1.0, "profiler_git_hash": "same-commit"}
    _create_profile_db(left, table_rows={"single_gemm": [shared]})
    _create_profile_db(
        right,
        table_rows={"single_gemm": [{**shared, "created_at": 1769990400}]},
    )

    report = merge_profile_databases(left, right, output)

    assert report.published is True
    assert len(_rows(output, "single_gemm")) == 1
    assert report.tables[0].duplicate_rows == 1
    assert report.tables[0].conflict_rows == 0


def test_merge_db_reports_conflict_and_does_not_publish(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    output = tmp_path / "merged"
    _create_profile_db(
        left,
        table_rows={"single_gemm": [{"m": 1, "time_ms": 1.0, "profiler_git_hash": "left-commit"}]},
    )
    _create_profile_db(
        right,
        table_rows={"single_gemm": [{"m": 1, "time_ms": 1.5, "profiler_git_hash": "right-commit"}]},
    )

    report = merge_profile_databases(left, right, output)

    assert report.published is False
    assert not output.exists()
    assert len(report.conflicts) == 1
    conflict = report.conflicts[0]
    assert (conflict.key["gpu_name"], conflict.key["backend"]) == ("NVIDIA B200", "torch")
    assert conflict.left["m"] == conflict.right["m"] == 1
    assert conflict.differing_columns == ("run_key", "time_ms")
    assert conflict.left["time_ms"] == 1.0
    assert conflict.right["time_ms"] == 1.5
    report_payload = json.loads(Path(f"{output}.merge-report.json").read_text())
    assert report_payload["output"]["published"] is False
    assert report_payload["conflicts"][0]["left"]["profiler_git_hash"] == "left-commit"
    assert report_payload["conflicts"][0]["right"]["profiler_git_hash"] == "right-commit"


def test_merge_db_rejects_schema_metadata_mismatch(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    output = tmp_path / "merged"
    _create_profile_db(left, table_rows={"single_gemm": []})
    _create_profile_db(right, table_rows={"single_gemm": []}, schema_hash="incompatible-schema")

    with pytest.raises(ValueError, match="right profile DB schema metadata is incompatible"):
        merge_profile_databases(left, right, output)

    assert not output.exists()


def test_merge_db_does_not_overwrite_existing_output(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    output = tmp_path / "merged"
    _create_profile_db(left, table_rows={"single_gemm": []})
    _create_profile_db(right, table_rows={"single_gemm": []})
    output.write_bytes(b"keep this output")

    with pytest.raises(FileExistsError, match="output already exists"):
        merge_profile_databases(left, right, output)

    assert output.read_bytes() == b"keep this output"


# ── --replace: one backend measured again ────────────────────────────────────

H200 = "NVIDIA H200"


def _replace(tmp_path: Path, right_rows: list[dict[str, object]], *options: str) -> int:
    """Merge ``right_rows`` over a fixed left DB with ``--replace single_gemm/torch``."""
    _create_profile_db(
        tmp_path / "left",
        table_rows={
            "single_gemm": [
                {"m": 1, "time_ms": 1.0},
                {"m": 2, "time_ms": 2.0},
                {"m": 1, "time_ms": 7.0, "gpu_name": H200},
                {"m": 1, "time_ms": 9.0, "backend": "other"},
            ]
        },
    )
    _create_profile_db(tmp_path / "right", table_rows={"single_gemm": right_rows})
    return launcher_main(
        [
            "kernel-profile",
            "merge-db",
            str(tmp_path / "left"),
            str(tmp_path / "right"),
            "--output",
            str(tmp_path / "merged"),
            "--replace",
            "single_gemm/torch",
            *options,
        ]
    )


def _report(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "merged.merge-report.json").read_text())


def _new(m: int, version: str | None = "2.9.0", **row: object) -> dict[str, object]:
    return {"m": m, "time_ms": m / 2, "backend_version": version, **row}


def test_replace_takes_the_whole_group_and_nothing_else(tmp_path: Path) -> None:
    # The autotune anchor a runner appends is no second version.
    rows = [_new(1), _new(2, "2.9.0; anchor=B32 configs=1:ab"), _new(3)]
    assert _replace(tmp_path, rows) == 0

    kept = [
        (row["gpu_name"], row["backend"], row["m"], row["time_ms"])
        for row in _rows(tmp_path / "merged", "single_gemm")
    ]
    assert kept == [
        ("NVIDIA B200", "other", 1, 9.0),
        ("NVIDIA B200", "torch", 1, 0.5),
        (H200, "torch", 1, 7.0),
        ("NVIDIA B200", "torch", 2, 1.0),
        ("NVIDIA B200", "torch", 3, 1.5),
    ]
    report = _report(tmp_path)
    [table] = report["tables"]
    assert (table["left_rows"], table["replaced_rows"], table["inserted_rows"]) == (4, 2, 3)
    [group] = report["replacements"]
    assert (group["gpu_name"], group["refused"]) == ("NVIDIA B200", False)
    assert report["mixed_versions"] == []


def test_replace_refuses_a_group_that_lacks_a_spec_until_it_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _replace(tmp_path, [_new(1)]) == 1
    assert not (tmp_path / "merged").exists()
    [group] = _report(tmp_path)["replacements"]
    missing = {
        "kind": "single_gemm",
        "backend": "torch",
        "gpu_name": "NVIDIA B200",
        "args": {"m": 2},
    }
    assert group["missing_specs"] == [missing]
    assert json.dumps(missing, sort_keys=True) in capsys.readouterr().out

    named = tmp_path / "drop.json"
    named.write_text(json.dumps(group["missing_specs"]))
    report = merge_profile_databases(
        tmp_path / "left",
        tmp_path / "right",
        tmp_path / "merged",
        replace_groups=[("single_gemm", "torch")],
        drop_specs=json.loads(named.read_text()),
    )
    assert report.published
    assert report.replacements[0].dropped_specs == (missing,)
    assert [row["m"] for row in _rows(tmp_path / "merged", "single_gemm")] == [1, 1, 1]


def test_replace_rejects_a_dropped_spec_the_new_rows_have(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = {"kind": "single_gemm", "backend": "torch", "gpu_name": "NVIDIA B200", "args": {"m": 1}}
    named = tmp_path / "drop.json"
    named.write_text(json.dumps([spec]))
    assert _replace(tmp_path, [_new(1), _new(2)], "--drop-specs", str(named)) != 0
    assert "not missing from a replaced group" in capsys.readouterr().err
    assert not (tmp_path / "merged").exists()


@pytest.mark.parametrize("other", ["2.10.0", None])
def test_replace_refuses_new_rows_of_more_than_one_version(
    tmp_path: Path, other: str | None
) -> None:
    assert _replace(tmp_path, [_new(1), _new(2, other)]) == 1
    assert not (tmp_path / "merged").exists()
    [group] = _report(tmp_path)["replacements"]
    assert {stamp["backend_version"] for stamp in group["right_versions"]} == {"2.9.0", other}


def test_replace_rejects_a_backend_the_right_input_does_not_have(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _replace(tmp_path, [_new(1, backend="other")]) != 0
    assert "no single_gemm/torch rows" in capsys.readouterr().err


def test_the_report_lists_groups_of_more_than_one_version(tmp_path: Path) -> None:
    left, right = tmp_path / "left", tmp_path / "right"
    old = {"m": 1, "time_ms": 1.0}
    mixed = [{**old, "backend": "mixed"}, _new(2, backend="mixed")]
    _create_profile_db(left, table_rows={"single_gemm": [old, *mixed]})
    _create_profile_db(right, table_rows={"single_gemm": [_new(3)]})

    report = merge_profile_databases(left, right, tmp_path / "merged")

    groups = {group.backend: group for group in report.mixed_versions}
    assert {name: group.mixed_by_merge for name, group in groups.items()} == {
        "mixed": False,
        "torch": True,
    }
    assert {(stamp.backend_version, stamp.rows) for stamp in groups["torch"].versions} == {
        ("2.8.0", 1),
        ("2.9.0", 1),
    }
