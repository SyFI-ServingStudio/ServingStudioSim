"""Semantic merge support for L1 profile databases.

Profile databases are generated caches, but their measured rows and provenance
must survive branch integration.  This module merges rows by each table's
declared semantic unique key instead of resolving the SQLite file as a binary
git conflict.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from profiling.db import layout
from profiling.db.migrate import RETIRED_TABLES, SCHEMA_HASH, SCHEMA_VERSION
from profiling.db.peak import refuse_new_rows_over_peak
from profiling.db.split import split_profile_db
from profiling.db.storage import LOOKUP_KEYS, NON_ARG_COLUMNS, RUN_COLUMNS, RUN_TABLE

_METADATA_TABLE = "_db_metadata"
_IGNORED_EQUALITY_COLUMNS = frozenset({"created_at"})


@dataclass(frozen=True)
class TableMergeStats:
    table: str
    left_rows: int
    right_rows: int
    inserted_rows: int
    duplicate_rows: int
    conflict_rows: int
    # Left rows a replaced group gave up; its right rows count as inserted.
    replaced_rows: int = 0


@dataclass(frozen=True)
class VersionStamp:
    """What a group's rows were measured with: the runner's version and CUDA's.

    A row that records no version has ``backend_version`` None, a stamp of its own.
    """

    backend_version: str | None
    cuda_version: str | None
    rows: int


@dataclass(frozen=True)
class GroupReplacement:
    """One (kind, backend, GPU) group ``replace`` takes whole from the right input."""

    kind: str
    backend: str
    gpu_name: str
    left_rows: int
    right_rows: int
    right_versions: tuple[VersionStamp, ...]
    # Specs only the left group has, as `{kind, backend, gpu_name, args}`.
    missing_specs: tuple[dict[str, Any], ...]
    dropped_specs: tuple[dict[str, Any], ...]

    @property
    def refused(self) -> bool:
        return bool(self.missing_specs) or len(self.right_versions) != 1


@dataclass(frozen=True)
class MixedGroup:
    """A (kind, backend, GPU) group of the merged rows with more than one version."""

    kind: str
    backend: str
    gpu_name: str
    versions: tuple[VersionStamp, ...]
    # The merge added a version to the group: the left input had fewer.
    mixed_by_merge: bool


@dataclass(frozen=True)
class MergeConflict:
    table: str
    key: dict[str, Any]
    differing_columns: tuple[str, ...]
    left: dict[str, Any]
    right: dict[str, Any]


@dataclass(frozen=True)
class ProfileDbMergeReport:
    left: dict[str, Any]
    right: dict[str, Any]
    output: dict[str, Any]
    tables: tuple[TableMergeStats, ...]
    conflicts: tuple[MergeConflict, ...]
    replacements: tuple[GroupReplacement, ...]
    mixed_versions: tuple[MixedGroup, ...]
    # 2: inputs and output are per-kind directories (`files`: kind -> sha256).
    # 3: `replacements`, `mixed_versions` and `replaced_rows`.
    report_schema_version: int = 3

    @property
    def published(self) -> bool:
        return bool(self.output["published"])

    def to_dict(self) -> dict[str, Any]:
        table_rows = [asdict(table) for table in self.tables]
        conflict_rows = [asdict(conflict) for conflict in self.conflicts]
        return {
            "report_schema_version": self.report_schema_version,
            "left": self.left,
            "right": self.right,
            "output": self.output,
            "summary": {
                "table_count": len(table_rows),
                "left_rows": sum(table["left_rows"] for table in table_rows),
                "right_rows": sum(table["right_rows"] for table in table_rows),
                "inserted_rows": sum(table["inserted_rows"] for table in table_rows),
                "duplicate_rows": sum(table["duplicate_rows"] for table in table_rows),
                "conflict_rows": len(conflict_rows),
                "replaced_rows": sum(table["replaced_rows"] for table in table_rows),
            },
            "tables": table_rows,
            "conflicts": conflict_rows,
            "replacements": [
                {**asdict(group), "refused": group.refused} for group in self.replacements
            ],
            "mixed_versions": [asdict(group) for group in self.mixed_versions],
        }


@dataclass(frozen=True)
class _TableContract:
    name: str
    columns: tuple[str, ...]
    primary_key: tuple[str, ...]
    semantic_key: tuple[str, ...]
    column_schema: tuple[tuple[Any, ...], ...]

    @property
    def insert_columns(self) -> tuple[str, ...]:
        return tuple(column for column in self.columns if column not in self.primary_key)

    @property
    def equality_columns(self) -> tuple[str, ...]:
        return tuple(
            column for column in self.insert_columns if column not in _IGNORED_EQUALITY_COLUMNS
        )


def merge_profile_databases(
    left_path: Path | str,
    right_path: Path | str,
    output_path: Path | str,
    *,
    report_path: Path | str | None = None,
    replace_groups: Sequence[tuple[str, str]] = (),
    drop_specs: Sequence[Mapping[str, Any]] = (),
) -> ProfileDbMergeReport:
    """Merge two profile DB directories into a new one without modifying either input.

    Each kind file is merged on its own (``_merge_files``); a kind only one side
    has is copied. Either input may also be a legacy single-file DB
    (``profiling.db.layout``), which is split into a scratch directory first.
    The output directory is published atomically only when database schemas
    agree and no semantic key maps to differing measurement or provenance data.
    Conflicts are returned and written to the report sidecar for explicit
    resolution.

    ``replace_groups`` names ``(kind, backend)`` pairs measured again: on each GPU
    the right input has rows of the pair for, its rows take the place of all of
    the left's. Such a group is refused, and nothing is published, when its
    right rows carry more than one version or lack a spec the left has. A spec
    to give up is named in ``drop_specs``, as the report's ``missing_specs``
    writes it.

    A right row the left lacks is refused when its rate is past what the GPU can
    reach (``profiling.db.peak``).
    """

    left_input = _existing_db(left_path, "left input")
    right_input = _existing_db(right_path, "right input")
    output = Path(output_path).expanduser().resolve()
    report = (
        Path(report_path).expanduser().resolve()
        if report_path is not None
        else output.with_name(f"{output.name}.merge-report.json")
    )
    _validate_distinct_paths(left_input, right_input, output, report)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f".{output.name}.merge-", dir=output.parent))
    try:
        left = _as_directory(left_input, scratch / "left")
        right = _as_directory(right_input, scratch / "right")
        staging = scratch / "output"
        staging.mkdir()
        left_files = {layout.kind_of(path): path for path in layout.kind_files(left)}
        right_files = {layout.kind_of(path): path for path in layout.kind_files(right)}

        replacements = _plan_replacements(left_files, right_files, replace_groups, drop_specs)
        replaced = {(group.kind, group.backend, group.gpu_name) for group in replacements}

        table_stats: list[TableMergeStats] = []
        conflicts: list[MergeConflict] = []
        for kind in sorted(left_files.keys() | right_files.keys()):
            target = layout.kind_file(staging, kind)
            left_file = left_files.get(kind)
            right_file = right_files.get(kind)
            if left_file is not None and right_file is not None:
                stats, kind_conflicts = _merge_files(
                    left_file,
                    right_file,
                    target,
                    [(backend, gpu) for name, backend, gpu in replaced if name == kind],
                )
                table_stats.extend(stat for stat in stats if stat.table == kind)
                conflicts.extend(kind_conflicts)
                continue
            only = left_file if left_file is not None else right_file
            assert only is not None
            rows = _validated_row_count(only, kind)
            if right_file is not None and rows:
                with closing(_connect_read_only(right_file)) as conn:
                    refuse_new_rows_over_peak(None, conn, kind)
            shutil.copy2(only, target)
            table_stats.append(
                TableMergeStats(
                    table=kind,
                    left_rows=rows if left_file is not None else 0,
                    right_rows=rows if right_file is not None else 0,
                    inserted_rows=rows if right_file is not None else 0,
                    duplicate_rows=0,
                    conflict_rows=0,
                )
            )

        mixed = _mixed_groups(left_files, staging)
        published = not conflicts and not any(group.refused for group in replacements)
        if published:
            staging.rename(output)

        merge_report = ProfileDbMergeReport(
            left=_input_description(left_input, left),
            right=_input_description(right_input, right),
            output={
                "path": str(output),
                "published": published,
                "files": _file_hashes(output) if published else None,
            },
            tables=tuple(table_stats),
            conflicts=tuple(conflicts),
            replacements=replacements,
            mixed_versions=mixed,
        )
        _write_json_atomically(report, merge_report.to_dict())
        return merge_report
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def parse_replace_group(text: str) -> tuple[str, str]:
    """``KIND/BACKEND`` as a ``replace_groups`` entry."""
    kind, slash, backend = text.partition("/")
    if not (kind and slash and backend):
        raise ValueError(f"expected KIND/BACKEND, got {text!r}")
    return kind, backend


def _plan_replacements(
    left_files: Mapping[str, Path],
    right_files: Mapping[str, Path],
    replace_groups: Sequence[tuple[str, str]],
    drop_specs: Sequence[Mapping[str, Any]],
) -> tuple[GroupReplacement, ...]:
    """The groups ``replace_groups`` names, compared between the two inputs."""
    unused = [dict(spec) for spec in drop_specs]
    plan: list[GroupReplacement] = []
    for kind, backend in sorted(set(replace_groups)):
        right = _group_specs(right_files.get(kind), kind, backend)
        if not right:
            raise ValueError(f"the right input has no {kind}/{backend} rows to replace with")
        left = _group_specs(left_files.get(kind), kind, backend)
        versions = _group_versions(right_files[kind])
        for gpu_name, right_specs in sorted(right.items()):
            left_specs = left.get(gpu_name, {})
            missing: list[dict[str, Any]] = []
            dropped: list[dict[str, Any]] = []
            for key, spec in left_specs.items():
                if key in right_specs:
                    continue
                if spec in unused:
                    unused.remove(spec)
                    dropped.append(spec)
                else:
                    missing.append(spec)
            plan.append(
                GroupReplacement(
                    kind=kind,
                    backend=backend,
                    gpu_name=gpu_name,
                    left_rows=len(left_specs),
                    right_rows=len(right_specs),
                    right_versions=versions[backend, gpu_name],
                    missing_specs=tuple(missing),
                    dropped_specs=tuple(dropped),
                )
            )
    if unused:
        raise ValueError(
            "these specs to drop are not missing from a replaced group: "
            + json.dumps(unused, sort_keys=True)
        )
    return tuple(plan)


def _group_specs(
    path: Path | None, kind: str, backend: str
) -> dict[str, dict[bytes, dict[str, Any]]]:
    """``backend``'s specs in the kind file ``path``: GPU -> args hash -> spec."""
    groups: dict[str, dict[bytes, dict[str, Any]]] = {}
    if path is None:
        return groups
    with closing(_connect_read_only(path)) as conn:
        _validate_database(conn, path)
        _validate_schema_metadata(str(path), _read_metadata(conn, path))
        if kind not in _profile_tables(conn):
            return groups
        for row in conn.execute(
            f"SELECT * FROM {_quote_identifier(kind)} WHERE backend = ? ORDER BY id", (backend,)
        ):
            groups.setdefault(row["gpu_name"], {})[row["args_hash"]] = {
                "kind": kind,
                "backend": backend,
                "gpu_name": row["gpu_name"],
                # An unset optional arg is stored as NULL.
                "args": {
                    column: row[column]
                    for column in row.keys()
                    if column not in NON_ARG_COLUMNS and row[column] is not None
                },
            }
    return groups


def _group_versions(path: Path) -> dict[tuple[str, str], tuple[VersionStamp, ...]]:
    """The versions in the kind file ``path``: (backend, GPU) -> its stamps."""
    kind = layout.kind_of(path)
    counts: dict[tuple[str, str], dict[tuple[str | None, str | None], int]] = {}
    with closing(_connect_read_only(path)) as conn:
        if kind not in _profile_tables(conn):
            return {}
        for row in conn.execute(
            f"""
            SELECT t.backend, t.gpu_name, r.backend_version, r.cuda_version, COUNT(*) AS rows
            FROM {_quote_identifier(kind)} t LEFT JOIN {RUN_TABLE} r ON r.run_key = t.run_key
            GROUP BY t.backend, t.gpu_name, r.backend_version, r.cuda_version
            """
        ):
            stamps = counts.setdefault((row["backend"], row["gpu_name"]), {})
            stamp = (_software_version(row["backend_version"]), row["cuda_version"])
            stamps[stamp] = stamps.get(stamp, 0) + row["rows"]
    return {
        group: tuple(
            VersionStamp(version, cuda, rows)
            for (version, cuda), rows in sorted(stamps.items(), key=lambda item: -item[1])
        )
        for group, stamps in counts.items()
    }


def _software_version(backend_version: str | None) -> str | None:
    """``backend_version`` without the autotune anchor a runner appends, which
    names a row's tuning shape and differs within one run."""
    if backend_version is None:
        return None
    parts = backend_version.split("; ")
    return "; ".join(part for part in parts if not part.startswith("anchor=")) or None


def _mixed_groups(left_files: Mapping[str, Path], merged: Path) -> tuple[MixedGroup, ...]:
    """The groups of the merged directory whose rows carry more than one version."""
    mixed: list[MixedGroup] = []
    for path in layout.kind_files(merged):
        kind = layout.kind_of(path)
        groups = {
            group: versions
            for group, versions in _group_versions(path).items()
            if len(versions) > 1
        }
        if not groups:
            continue
        before = _group_versions(left_files[kind]) if kind in left_files else {}
        mixed.extend(
            MixedGroup(
                kind=kind,
                backend=backend,
                gpu_name=gpu_name,
                versions=versions,
                mixed_by_merge=len(versions) > len(before.get((backend, gpu_name), ())),
            )
            for (backend, gpu_name), versions in sorted(groups.items())
        )
    return tuple(mixed)


def _merge_files(
    left: Path, right: Path, output: Path, replaced: Iterable[tuple[str, str]]
) -> tuple[list[TableMergeStats], list[MergeConflict]]:
    """Merge two SQLite profile files into the new file ``output``.

    Every table of either side is merged by its semantic key, after the left
    rows of the ``replaced`` (backend, GPU) groups are taken out; the caller
    publishes ``output`` only when no conflict is returned.
    """
    kind = layout.kind_of(output)
    with (
        closing(_connect_read_only(left)) as left_conn,
        closing(_connect_read_only(right)) as right_conn,
    ):
        _validate_database(left_conn, left)
        _validate_database(right_conn, right)
        _validate_compatible_metadata(
            _read_metadata(left_conn, left), _read_metadata(right_conn, right)
        )
        if kind in _profile_tables(right_conn):
            has_left = kind in _profile_tables(left_conn)
            refuse_new_rows_over_peak(left_conn if has_left else None, right_conn, kind)

        with closing(sqlite3.connect(output)) as output_conn:
            output_conn.row_factory = sqlite3.Row
            left_conn.backup(output_conn)
            removed = 0
            if kind in _profile_tables(output_conn):
                for group in replaced:
                    removed += output_conn.execute(
                        f"DELETE FROM {_quote_identifier(kind)} WHERE backend = ? AND gpu_name = ?",
                        group,
                    ).rowcount
            table_stats, conflicts = _merge_tables(left_conn, right_conn, output_conn)
            table_stats = [
                replace(stat, left_rows=stat.left_rows + removed, replaced_rows=removed)
                if stat.table == kind and removed
                else stat
                for stat in table_stats
            ]
            output_conn.commit()
            _validate_quick_check(output_conn, output)
    return table_stats, conflicts


def _validated_row_count(path: Path, kind: str) -> int:
    """The row count of the kind file ``path`` only one side has, after the
    checks a merged file gets."""
    with closing(_connect_read_only(path)) as conn:
        _validate_database(conn, path)
        _validate_schema_metadata(str(path), _read_metadata(conn, path))
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (kind,)
        ).fetchone()
        if exists is None:
            return 0
        return int(conn.execute(f"SELECT COUNT(*) FROM {_quote_identifier(kind)}").fetchone()[0])


def _merge_tables(
    left_conn: sqlite3.Connection,
    right_conn: sqlite3.Connection,
    output_conn: sqlite3.Connection,
) -> tuple[list[TableMergeStats], list[MergeConflict]]:
    left_tables = _profile_tables(left_conn)
    right_tables = _profile_tables(right_conn)
    stats: list[TableMergeStats] = []
    conflicts: list[MergeConflict] = []

    for table_name in sorted(left_tables | right_tables):
        if table_name not in left_tables:
            stats.append(_copy_right_only_table(right_conn, output_conn, table_name))
            continue
        if table_name not in right_tables:
            contract = _table_contract(left_conn, table_name)
            stats.append(
                TableMergeStats(
                    table=table_name,
                    left_rows=_row_count(left_conn, contract),
                    right_rows=0,
                    inserted_rows=0,
                    duplicate_rows=0,
                    conflict_rows=0,
                )
            )
            continue

        left_contract = _table_contract(left_conn, table_name)
        right_contract = _table_contract(right_conn, table_name)
        contract = _widened_contract(left_contract, right_contract, output_conn)
        table_stats, table_conflicts = _merge_common_table(right_conn, output_conn, contract)
        stats.append(table_stats)
        conflicts.extend(table_conflicts)

    return stats, conflicts


def _merge_common_table(
    right_conn: sqlite3.Connection,
    output_conn: sqlite3.Connection,
    contract: _TableContract,
) -> tuple[TableMergeStats, list[MergeConflict]]:
    table = _quote_identifier(contract.name)
    order_by = ", ".join(_quote_identifier(column) for column in contract.semantic_key)
    right_count = _row_count(right_conn, contract)
    left_count = _row_count(output_conn, contract)
    inserted = 0
    duplicates = 0
    conflicts: list[MergeConflict] = []

    for right_row in right_conn.execute(f"SELECT * FROM {table} ORDER BY {order_by}"):
        existing = _find_by_key(output_conn, contract, right_row)
        if existing is None:
            _insert_row(output_conn, contract, right_row)
            inserted += 1
            continue

        differing = tuple(
            column
            for column in contract.equality_columns
            if _value(existing, column) != _value(right_row, column)
        )
        if not differing:
            duplicates += 1
            continue
        conflicts.append(
            MergeConflict(
                table=contract.name,
                key={column: _json_value(right_row[column]) for column in contract.semantic_key},
                differing_columns=differing,
                left=_report_row(output_conn, existing, contract),
                right=_report_row(right_conn, right_row, contract),
            )
        )

    return (
        TableMergeStats(
            table=contract.name,
            left_rows=left_count,
            right_rows=right_count,
            inserted_rows=inserted,
            duplicate_rows=duplicates,
            conflict_rows=len(conflicts),
        ),
        conflicts,
    )


def _copy_right_only_table(
    right_conn: sqlite3.Connection,
    output_conn: sqlite3.Connection,
    table_name: str,
) -> TableMergeStats:
    contract = _table_contract(right_conn, table_name)
    schema_row = right_conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table_name,)
    ).fetchone()
    if schema_row is None or schema_row["sql"] is None:
        raise ValueError(f"cannot copy table {table_name!r}: CREATE TABLE SQL is unavailable")
    output_conn.execute(schema_row["sql"])

    table = _quote_identifier(table_name)
    order_by = ", ".join(_quote_identifier(column) for column in contract.semantic_key)
    right_count = _row_count(right_conn, contract)
    for row in right_conn.execute(f"SELECT * FROM {table} ORDER BY {order_by}"):
        _insert_row(output_conn, contract, row)

    index_rows = right_conn.execute(
        """
        SELECT name, sql
        FROM sqlite_master
        WHERE type = 'index' AND tbl_name = ? AND sql IS NOT NULL
        ORDER BY name
        """,
        (table_name,),
    ).fetchall()
    for index_row in index_rows:
        output_conn.execute(index_row["sql"])

    return TableMergeStats(
        table=table_name,
        left_rows=0,
        right_rows=right_count,
        inserted_rows=right_count,
        duplicate_rows=0,
        conflict_rows=0,
    )


def _table_contract(conn: sqlite3.Connection, table_name: str) -> _TableContract:
    table = _quote_identifier(table_name)
    rows = conn.execute(f"PRAGMA table_xinfo({table})").fetchall()
    if not rows:
        raise ValueError(f"profile table {table_name!r} has no columns")

    columns = tuple(str(row["name"]) for row in rows)
    primary_key = tuple(
        str(row["name"])
        for row in sorted(rows, key=lambda row: int(row["pk"]))
        if int(row["pk"]) > 0
    )
    if primary_key != ("id",):
        raise ValueError(
            f"profile table {table_name!r} must have the standard surrogate primary key 'id'"
        )

    semantic_key = _semantic_key(conn, table_name)
    column_by_name = {str(row["name"]): row for row in rows}
    nullable_key_columns = [
        column for column in semantic_key if not int(column_by_name[column]["notnull"])
    ]
    if nullable_key_columns:
        raise ValueError(
            f"profile table {table_name!r} has nullable semantic key columns: "
            f"{', '.join(nullable_key_columns)}"
        )

    column_schema = tuple(
        (
            str(row["name"]),
            str(row["type"]),
            int(row["notnull"]),
            row["dflt_value"],
            int(row["pk"]),
            int(row["hidden"]),
        )
        for row in rows
    )
    return _TableContract(
        name=table_name,
        columns=columns,
        primary_key=primary_key,
        semantic_key=semantic_key,
        column_schema=column_schema,
    )


def _semantic_key(conn: sqlite3.Connection, table_name: str) -> tuple[str, ...]:
    table = _quote_identifier(table_name)
    # A lookup table keys its rows by content, not by (gpu_name, backend); it
    # declares exactly that key.
    lookup_key = LOOKUP_KEYS.get(table_name)
    candidates: list[tuple[str, ...]] = []
    for index_row in conn.execute(f"PRAGMA index_list({table})").fetchall():
        if not int(index_row["unique"]) or int(index_row["partial"]):
            continue
        index = _quote_identifier(str(index_row["name"]))
        columns = tuple(
            str(row["name"])
            for row in conn.execute(f"PRAGMA index_info({index})").fetchall()
            if row["name"] is not None
        )
        if lookup_key is not None:
            if columns == lookup_key:
                candidates.append(columns)
        elif columns[:2] == ("gpu_name", "backend"):
            candidates.append(columns)
    if lookup_key is not None and len(candidates) != 1:
        raise ValueError(f"lookup table {table_name!r} must declare the unique key {lookup_key!r}")
    if len(candidates) != 1:
        raise ValueError(
            f"profile table {table_name!r} must declare exactly one unique semantic key "
            "beginning with (gpu_name, backend)"
        )
    return candidates[0]


def _widened_contract(
    left: _TableContract, right: _TableContract, output_conn: sqlite3.Connection
) -> _TableContract:
    """The contract both sides merge under.

    Equal schemas merge as they are. A side may also hold extra trailing
    nullable columns without a default: optional args columns
    (``profiling.db.doc.optional_arg``), which a table gains only once a row
    sets one. The output gains them too, and the other side's rows read NULL
    there, which is what their unset arg is stored as.
    """
    if left.column_schema == right.column_schema:
        _validate_matching_contracts(left, right)
        return left
    narrow, wide = sorted((left, right), key=lambda contract: len(contract.column_schema))
    extra = wide.column_schema[len(narrow.column_schema) :]
    if wide.column_schema[: len(narrow.column_schema)] != narrow.column_schema or any(
        notnull or default is not None or pk for _, _, notnull, default, pk, _ in extra
    ):
        raise ValueError(f"profile table {left.name!r} has incompatible column schemas")
    _validate_matching_contracts(left, replace(right, column_schema=left.column_schema))
    if wide is right:
        for name, declared, *_ in extra:
            output_conn.execute(
                f"ALTER TABLE {_quote_identifier(left.name)} "
                f"ADD COLUMN {_quote_identifier(name)} {declared}"
            )
    return wide


def _value(row: sqlite3.Row, column: str) -> Any:
    """``row[column]``, or NULL when ``row``'s table lacks the optional column."""
    return row[column] if column in row.keys() else None


def _validate_matching_contracts(left: _TableContract, right: _TableContract) -> None:
    if left.column_schema != right.column_schema:
        raise ValueError(f"profile table {left.name!r} has incompatible column schemas")
    if left.semantic_key != right.semantic_key:
        raise ValueError(
            f"profile table {left.name!r} has incompatible semantic keys: "
            f"{left.semantic_key!r} != {right.semantic_key!r}"
        )


def _find_by_key(
    conn: sqlite3.Connection, contract: _TableContract, row: sqlite3.Row
) -> sqlite3.Row | None:
    predicates = " AND ".join(
        f"{_quote_identifier(column)} = ?" for column in contract.semantic_key
    )
    values = tuple(row[column] for column in contract.semantic_key)
    return conn.execute(
        f"SELECT * FROM {_quote_identifier(contract.name)} WHERE {predicates}", values
    ).fetchone()


def _insert_row(conn: sqlite3.Connection, contract: _TableContract, row: sqlite3.Row) -> None:
    columns = tuple(column for column in contract.insert_columns if column in row.keys())
    column_sql = ", ".join(_quote_identifier(column) for column in columns)
    placeholders = ", ".join("?" for _ in columns)
    conn.execute(
        f"INSERT INTO {_quote_identifier(contract.name)} ({column_sql}) VALUES ({placeholders})",
        tuple(row[column] for column in columns),
    )


def _report_row(
    conn: sqlite3.Connection, row: sqlite3.Row, contract: _TableContract
) -> dict[str, Any]:
    out = {column: _json_value(_value(row, column)) for column in contract.insert_columns}
    if "run_key" in out:
        # A run key means nothing to whoever resolves the conflict.
        run = conn.execute(
            f"SELECT {', '.join(RUN_COLUMNS)} FROM {RUN_TABLE} WHERE run_key = ?",
            (row["run_key"],),
        ).fetchone()
        if run is not None:
            out.update(zip(RUN_COLUMNS, tuple(run), strict=True))
    return out


def _json_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    return value


def _profile_tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND name != ?
        """,
        (_METADATA_TABLE,),
    ).fetchall()
    return {str(row["name"]) for row in rows}


def _row_count(conn: sqlite3.Connection, contract: _TableContract) -> int:
    row = conn.execute(
        f"SELECT COUNT(*) AS row_count FROM {_quote_identifier(contract.name)}"
    ).fetchone()
    return int(row["row_count"])


def _read_metadata(conn: sqlite3.Connection, path: Path) -> dict[str, str]:
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (_METADATA_TABLE,),
    ).fetchone()
    if exists is None:
        raise ValueError(f"profile DB has no {_METADATA_TABLE} table: {path}")
    return {
        str(row["key"]): str(row["value"])
        for row in conn.execute(f"SELECT key, value FROM {_METADATA_TABLE}").fetchall()
    }


def _validate_compatible_metadata(
    left_metadata: dict[str, str], right_metadata: dict[str, str]
) -> None:
    for side, metadata in (("left", left_metadata), ("right", right_metadata)):
        _validate_schema_metadata(side, metadata)


def _validate_schema_metadata(side: str, metadata: dict[str, str]) -> None:
    expected = {
        "schema_version": str(SCHEMA_VERSION),
        "schema_hash": SCHEMA_HASH,
    }
    actual = {key: metadata.get(key) for key in expected}
    if actual != expected:
        raise ValueError(
            f"{side} profile DB schema metadata is incompatible: "
            f"expected {expected!r}, got {actual!r}"
        )


def _validate_database(conn: sqlite3.Connection, path: Path) -> None:
    retired = sorted(_profile_tables(conn) & set(RETIRED_TABLES))
    if retired:
        raise ValueError(
            f"{path} holds tables this checkout retired ({', '.join(retired)}); "
            f"run `uv run python -m launcher kernel-profile migrate-db {path}` first"
        )
    conn.execute("PRAGMA query_only = ON")
    _validate_quick_check(conn, path)


def _validate_quick_check(conn: sqlite3.Connection, path: Path) -> None:
    rows = conn.execute("PRAGMA quick_check").fetchall()
    results = [str(row[0]) for row in rows]
    if results != ["ok"]:
        raise ValueError(f"SQLite quick_check failed for {path}: {results!r}")


def _connect_read_only(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _existing_db(path: Path | str, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{label} does not exist: {resolved}")
    return resolved


def _as_directory(path: Path, scratch: Path) -> Path:
    """``path`` as a profile DB directory: a legacy single file is split into ``scratch``."""
    if layout.is_legacy_file(path):
        split_profile_db(path, scratch)
        return scratch
    return path


def _validate_distinct_paths(left: Path, right: Path, output: Path, report: Path) -> None:
    paths = {left, right, output, report}
    if len(paths) != 4:
        raise ValueError("left input, right input, output, and report paths must be distinct")


def _input_description(path: Path, directory: Path) -> dict[str, Any]:
    """An input as the report records it: its path, whether it was a legacy
    single file (then also its sha256), and each kind file's sha256."""
    description: dict[str, Any] = {"path": str(path), "legacy_file": path.is_file()}
    if path.is_file():
        description["sha256"] = _sha256(path)
    description["files"] = _file_hashes(directory)
    return description


def _file_hashes(directory: Path) -> dict[str, str]:
    return {layout.kind_of(path): _sha256(path) for path in layout.kind_files(directory)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomically(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'
