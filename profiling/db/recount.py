"""Recount the bytes of stored rows after a kernel kind's byte count changed.

A row stores its bytes as a rate, ``memory_bandwidth_gbps = bytes / time``. The
bytes follow from the row's arguments alone, so a corrected count needs no new
measurement: this rebuilds it and rewrites that one column. The time and every
other column stay as they are, and a row whose rate is already right is left
alone, so the command can be run again after a merge or a new measurement. A
row whose arguments today's runners refuse is also left alone, and reported.

A kind takes part when its module defines ``MOVED_BYTES``, a
:class:`~profiling.db.registry.RunnerRef` to ``moved_bytes(backend, **args) ->
float``: the count its runners use, on operands rebuilt without a GPU. It is
called for every stored backend, a retired one included.

    uv run python -m profiling.db.recount <profile_db dir> [kind ...]
"""

from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any, get_origin

from profiling.db import layout, storage
from profiling.db.args import KernelArgs, field_types
from profiling.db.batch import args_to_spec, coerce_args
from profiling.db.registry import iter_kernel_profiler_specs
from profiling.runners.exceptions import ProfilerNotImplemented

MovedBytes = Callable[..., float]


def moved_bytes_fn(kind: str) -> MovedBytes | None:
    """The byte count of ``kind``, or None when its module declares none."""
    ref = getattr(importlib.import_module(f"profiling.kernels.{kind}"), "MOVED_BYTES", None)
    return None if ref is None else ref.load()


def gbps(moved: float, time_ms: float) -> float:
    """The rate a runner stores for ``moved`` bytes in ``time_ms``."""
    return float(moved / (time_ms / 1000.0) / 1e9)


def _count(task: tuple[str, str, dict[str, Any]]) -> float | None:
    """The row's bytes, or None when today's runners refuse its arguments."""
    kind, backend, spec = task
    count = moved_bytes_fn(kind)
    assert count is not None
    try:
        return count(backend=backend, **spec)
    except (ProfilerNotImplemented, ValueError):
        return None


def _start_worker() -> None:
    import torch

    torch.set_num_threads(1)


def _spec(schema: type[KernelArgs], row: sqlite3.Row) -> dict[str, Any]:
    """The runner arguments of a stored row; SQLite holds a list as JSON and a bool as 0/1."""
    values = {}
    for name, annotation in field_types(schema).items():
        value = row[name] if name in row.keys() else None  # an optional arg no row has set
        if value is not None and get_origin(annotation) in (tuple, list):
            value = json.loads(value)
        elif value is not None and annotation is bool:
            value = bool(int(value))
        values[name] = value
    return args_to_spec(coerce_args(schema, values))


def recount(
    db_dir: Path | str, kinds: Iterable[str] = (), workers: int = 16
) -> dict[tuple[str, str, str], Counter[str]]:
    """Rewrite the changed rates in ``db_dir``; the rows seen and changed by
    ``(kind, gpu_name, backend)``."""
    root = layout.require_directory(db_dir)
    schemas = {spec.kernel_kind: spec.args_schema for spec in iter_kernel_profiler_specs()}
    chosen = list(kinds) or sorted(kind for kind in schemas if moved_bytes_fn(kind))
    result: dict[tuple[str, str, str], Counter[str]] = {}
    # Spawned: a fork would copy the locks of a caller that has used torch.
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=spawn, initializer=_start_worker) as pool:
        for kind in chosen:
            if moved_bytes_fn(kind) is None:
                raise ValueError(f"{kind} declares no MOVED_BYTES")
            path = layout.kind_file(root, kind)
            if not path.exists():
                continue
            with closing(sqlite3.connect(path)) as conn, conn:
                conn.row_factory = sqlite3.Row
                table = storage.quote(kind)
                # Rows of one shape together: a count shares its operands between them.
                rows = conn.execute(f"SELECT * FROM {table}").fetchall()
                tasks = [(kind, row["backend"], _spec(schemas[kind], row)) for row in rows]
                order = sorted(range(len(rows)), key=lambda i: repr(tasks[i][2]))
                counts = pool.map(_count, [tasks[i] for i in order], chunksize=8)
                for i, moved in zip(order, counts, strict=True):
                    row = rows[i]
                    seen = result.setdefault((kind, row["gpu_name"], row["backend"]), Counter())
                    seen["rows"] += 1
                    if moved is None:
                        seen["refused"] += 1
                        continue
                    rate = gbps(moved, row["time_ms"])
                    if rate != row["memory_bandwidth_gbps"]:
                        seen["changed"] += 1
                        conn.execute(
                            f"UPDATE {table} SET memory_bandwidth_gbps = ? WHERE id = ?",
                            (rate, row["id"]),
                        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("db", type=Path, help="Per-kind profile DB directory, changed in place.")
    parser.add_argument("kinds", nargs="*", help="Default: every kind that declares MOVED_BYTES.")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    for (kind, gpu, backend), seen in recount(args.db, args.kinds, args.workers).items():
        print(
            f"{kind} {gpu} {backend}: {seen['changed']} of {seen['rows']} rows changed,"
            f" {seen['refused']} refused"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
