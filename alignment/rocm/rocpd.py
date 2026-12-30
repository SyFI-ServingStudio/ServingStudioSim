"""Read one rank's rocprofv3 `rocpd` SQLite database.

Tables and columns are those of the rocprofiler-sdk schema, version 3
(`source/share/rocprofiler-sdk-rocpd` in ROCm/rocm-systems). The per-capture
tables carry a GUID suffix; the reader goes through the views without it. Every
view exists in every database, so an empty one does not say whether the activity
was absent or not traced.

A dispatch and the host call that launched it are two `rocpd_event` rows with
the same `stack_id`. The host call is there only if the API was traced
(`--hip-runtime-trace` or `--hsa-trace`).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .capture import Capture, Dispatch, HostCall, Marker

MAGIC = b"SQLite format 3\x00"


def read_rocpd(path: Path) -> Capture:
    connection = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        return _read(connection, str(path))
    finally:
        connection.close()


def _read(connection: sqlite3.Connection, path: str) -> Capture:
    views = {
        name
        for (name,) in connection.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('view', 'table')"
        )
    }
    needed = {
        "rocpd_metadata",
        "rocpd_info_node",
        "rocpd_info_process",
        "rocpd_info_agent",
        "rocpd_info_kernel_symbol",
        "rocpd_string",
        "rocpd_event",
        "rocpd_region",
        "rocpd_memory_copy",
        "rocpd_kernel_dispatch",
    }
    if missing := sorted(needed - views):
        raise ValueError(f"{path}: not a rocpd database; it lacks {missing}")

    metadata = connection.execute("SELECT tag, value FROM rocpd_metadata").fetchall()
    versions = {value for tag, value in metadata if tag == "schema_version"}
    if len(versions) != 1 or str(next(iter(versions))).split(".")[0] != "3":
        raise ValueError(
            f"{path}: rocpd schema_version is {sorted(map(str, versions))}, expected 3"
        )
    processes = connection.execute("SELECT pid FROM rocpd_info_process").fetchall()
    if len(processes) != 1:
        raise ValueError(
            f"{path}: the database holds {len(processes)} processes; give one database per rank"
        )
    _require(processes, ("pid",), "process", path)
    guids = tuple(sorted(value for tag, value in metadata if tag == "guid" and value))
    nodes = connection.execute("SELECT machine_id FROM rocpd_info_node").fetchall()
    if not guids or len(nodes) != 1:
        raise ValueError(f"{path}: the database does not state its GUID and its one node")

    return Capture(
        path=path,
        kind="rocpd",
        pid=int(processes[0][0]),
        gpu=_gpu(connection, path),
        clock=(nodes[0][0] or "").strip() or None,
        identity=guids,
        rank=None,
        dispatches=_dispatches(connection, path, _launch_calls(connection, path)),
        markers=_markers(connection, path),
        memory_operations=_copies(connection),
    )


def _require(rows: list[tuple], columns: tuple[str | None, ...], what: str, path: str) -> None:
    """Refuse rows with a NULL in a named column; `None` stands for an optional one."""
    for index, column in enumerate(columns):
        absent = sum(row[index] is None for row in rows) if column else 0
        if absent:
            raise ValueError(f"{path}: {absent} {what} rows have no {column}")


def _gpu(connection: sqlite3.Connection, path: str) -> str:
    rows = connection.execute(
        """
        SELECT DISTINCT d.agent_id, a.type, a.product_name, a.type_index
        FROM rocpd_kernel_dispatch d LEFT JOIN rocpd_info_agent a ON a.id = d.agent_id
        """
    ).fetchall()
    if not rows:
        raise ValueError(f"{path}: the capture has no kernel dispatch")
    if len(rows) != 1:
        raise ValueError(
            f"{path}: kernels ran on agents {sorted(str(row[0]) for row in rows)}; "
            "a rank's capture has exactly one GPU"
        )
    agent_id, agent_type, product, type_index = rows[0]
    if agent_type != "GPU":
        raise ValueError(f"{path}: agent {agent_id} is not described as a GPU")
    return f"{product or 'unnamed GPU'} (GPU {type_index} of its process)"


def _launch_calls(connection: sqlite3.Connection, path: str) -> dict[int, HostCall]:
    rows = connection.execute(
        """
        SELECT e.stack_id, r.tid, r.start
        FROM rocpd_region r JOIN rocpd_event e ON e.id = r.event_id
        WHERE e.stack_id != 0 AND e.stack_id IN (
            SELECT launch.stack_id
            FROM rocpd_kernel_dispatch d JOIN rocpd_event launch ON launch.id = d.event_id
        )
        """
    ).fetchall()
    _require(rows, ("stack_id", "tid", "start"), "host call", path)
    calls: dict[int, HostCall] = {}
    for stack_id, tid, start in rows:
        if stack_id in calls:
            raise ValueError(f"{path}: more than one host call has stack_id {stack_id}")
        calls[stack_id] = HostCall(tid=int(tid), start_ns=int(start))
    return calls


def _dispatches(
    connection: sqlite3.Connection, path: str, calls: dict[int, HostCall]
) -> list[Dispatch]:
    rows = connection.execute(
        """
        SELECT d.dispatch_id, COALESCE(k.display_name, k.kernel_name), d.start, d.end,
               d.stream_id, d.queue_id, d.grid_size_y, d.workgroup_size_y, e.stack_id
        FROM rocpd_kernel_dispatch d
        LEFT JOIN rocpd_info_kernel_symbol k ON k.id = d.kernel_id
        LEFT JOIN rocpd_event e ON e.id = d.event_id
        ORDER BY d.dispatch_id
        """
    ).fetchall()
    required = ("dispatch_id", None, "start", "end", "stream_id", "queue_id")
    _require(rows, required, "dispatch", path)
    # Without stream tracing every dispatch is on "Default Stream" 0, whatever
    # queue it ran on, and concurrent queues would read as one ordered track.
    if {row[4] for row in rows} == {0} and len({row[5] for row in rows}) > 1:
        raise ValueError(
            f"{path}: kernels ran on several queues but every one is on the default stream; "
            "the capture did not record HIP streams"
        )
    return [
        Dispatch(
            launch_id=int(dispatch_id),
            name=name or "",
            start_ns=int(start),
            end_ns=int(end),
            stream_id=int(stream_id),
            launched_by=calls.get(stack_id),
            # rocpd counts the grid in work-items, as HSA does.
            groups_y=grid_y // workgroup_y if grid_y is not None and workgroup_y else None,
        )
        for (
            dispatch_id,
            name,
            start,
            end,
            stream_id,
            _queue_id,
            grid_y,
            workgroup_y,
            stack_id,
        ) in rows
    ]


def _markers(connection: sqlite3.Connection, path: str) -> list[Marker]:
    """Host ranges whose label could be an iteration marker.

    The label is the event's `extdata.message`. The region's own name is the API
    name (`roctxThreadRangeA`), or the label itself in newer rocprofiler-sdk.
    """
    rows = connection.execute(
        """
        SELECT r.tid, r.start, r.end, s.string, e.extdata
        FROM rocpd_region r
        LEFT JOIN rocpd_string s ON s.id = r.name_id
        LEFT JOIN rocpd_event e ON e.id = r.event_id
        WHERE instr(s.string, '_iteration(') OR instr(e.extdata, '_iteration(')
        """
    ).fetchall()
    _require(rows, ("tid", "start", "end"), "marker", path)
    markers = []
    for tid, start, end, name, extdata in rows:
        message = (json.loads(extdata) or {}).get("message") if extdata else None
        markers.append(
            Marker(tid=int(tid), start_ns=int(start), end_ns=int(end), label=message or name or "")
        )
    return markers


def _copies(connection: sqlite3.Connection) -> tuple[int, int] | None:
    count, total = connection.execute(
        'SELECT COUNT(*), COALESCE(SUM("end" - start), 0) FROM rocpd_memory_copy'
    ).fetchone()
    return (int(count), int(total)) if count else None
