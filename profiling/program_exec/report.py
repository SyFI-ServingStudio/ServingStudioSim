"""Compare the IR's predictions with one run's measurements. Reads profile_db, never writes it."""

from __future__ import annotations

import json
import sqlite3
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from profiling.program_exec.adapters import find_adapter
from profiling.program_exec.ir import Call, Program, Slot


def profile_row_ms(database_dir: Path, gpu_name: str, slot: Slot) -> float | None:
    """The profile_db row of a substituted kernel with these args, or None. Kernels already in the
    IR use the simulator's prediction instead."""
    path = database_dir / f"{slot.kind}.db"
    if not path.exists():
        return None
    (args,) = slot.launches
    keys = {"gpu_name": gpu_name, "backend": slot.backend, **args}
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as database:
        columns = {row[1] for row in database.execute(f'pragma table_info("{slot.kind}")')}
        if not set(keys) <= columns:
            return None
        where = " and ".join(f'"{name}" = ?' for name in keys)
        rows = database.execute(
            f'select time_ms from "{slot.kind}" where {where}', list(keys.values())
        ).fetchall()
    return float(rows[0][0]) if len(rows) == 1 else None


def compare(program: Program, measured: Mapping[str, Any], database_dir: Path) -> dict[str, Any]:
    """One row per slot and per launch that the IR lacks: predicted, isolated in the same image,
    serial, and serial with L2 cleared before each segment. In ms.

    A call whose placeholder was replaced keeps the placeholder prediction the simulator used
    (``sim_ms``); the real kernel's profile_db row is in ``db_ms``.
    """
    by_index = {entry["index"]: entry for entry in measured["calls"]}
    rows = []
    for call in program.calls:
        entry = by_index[call.index]
        segments = entry["segments"]
        expected = [""] if len(call.slots) == 1 else [slot.kind for slot in call.slots]
        for name in dict.fromkeys([*segments, *expected]):
            segment = segments.get(name, {"kernels": []})
            slot = call.slot_of(name)
            isolated = entry.get("isolated", {}).get(name)
            sim_ms = db_ms = slot and slot.prediction["time_ms"]
            if slot and call.substitution:
                db_ms = profile_row_ms(database_dir, program.gpu_name, slot)
            rows.append(
                {
                    "call": call.label + (f" + {name}" if name else ""),
                    "layer": call.layer,
                    "kernel": f"{slot.kind}/{slot.backend}" if slot else "launch not in the IR",
                    "status": _status(call) if slot else "extra",
                    "collective": find_adapter(call.key).collective,
                    "launches": len(segment["kernels"]),
                    "kernels": segment["kernels"],
                    "sim_ms": sim_ms,
                    "sim_exact_row": slot and slot.prediction["exact_row"],
                    "db_ms": db_ms,
                    "isolated_ms": statistics.median(isolated) if isolated else None,
                    "isolated_all_ms": isolated,
                    **{
                        f"{column}_ms": (segment.get(column) or {}).get("mean_ms")
                        for column in ("serial", "serial_synced", "serial_clear_l2")
                    },
                }
            )
    columns = (
        "sim_ms",
        "db_ms",
        "isolated_ms",
        "serial_ms",
        "serial_synced_ms",
        "serial_clear_l2_ms",
    )
    totals = {column: sum(row[column] or 0.0 for row in rows) for column in columns}
    missing = {
        column: [row["call"] for row in rows if row[column] is None and row["launches"]]
        for column in columns
    }
    # Sum the rows that have all of these columns, so that the totals are comparable.
    common = [
        row
        for row in rows
        if all(row[c] is not None for c in ("db_ms", "isolated_ms", "serial_ms"))
    ]
    return {
        "rows": rows,
        "totals": totals,
        "missing": missing,
        "comparable": {
            column: sum(row[column] for row in common) for column in columns if column != "sim_ms"
        },
        "comparable_calls": [row["call"] for row in common],
        "layer": measured.get("layer"),
        "supplied": {
            " + ".join(f"{kind}/{backend}" for kind, backend in key): {
                "supplies": find_adapter(key).supplies,
                "notes": find_adapter(key).notes,
            }
            for key in dict.fromkeys(call.key for call in program.calls)
        },
        "layout_differences": measured.get("layout_differences"),
        "isolated_errors": measured.get("isolated_errors"),
        "memory_gib": measured.get("memory_gib"),
        "environment": measured["environment"],
        "check": {"first": measured.get("check_first"), "last": measured.get("check_last")},
    }


def _status(call: Call) -> str:
    if call.is_placeholder:
        return "placeholder"
    return "substituted" if call.substitution else "real"


def _us(value: float | None) -> str:
    return "—" if value is None else f"{value * 1000:.1f}"


def _change(value: float | None, base: float | None) -> str:
    return "—" if not value or not base else f"{(value / base - 1) * 100:+.0f}%"


_TIME_COLUMNS = ("db_ms", "isolated_ms", "serial_ms", "serial_clear_l2_ms")


def _times(sim: str, row: Mapping[str, Any]) -> list[str]:
    return [
        sim,
        *(_us(row[column]) for column in _TIME_COLUMNS),
        _change(row["isolated_ms"], row["db_ms"]),
        _change(row["serial_ms"], row["isolated_ms"]),
    ]


def render(comparison: Mapping[str, Any]) -> str:
    """Markdown table, in µs."""
    header = ("call", "kernel", "status", "launches", "predicted", "DB row", "isolated", "serial")
    header += ("serial, L2 cleared", "isolated/DB", "serial/isolated")
    table = [list(header), ["---"] * 3 + ["---:"] * 8]
    for row in comparison["rows"]:
        interpolated = row["sim_ms"] is not None and not row["sim_exact_row"]
        sim = _us(row["sim_ms"]) + ("*" if interpolated else "")
        table.append(
            [row["call"], row["kernel"], row["status"], str(row["launches"]), *_times(sim, row)]
        )
    totals = comparison["totals"]
    table.append(["**total**", "", "", "", _us(totals["sim_ms"])])
    table[-1] += [_us(totals[column]) for column in _TIME_COLUMNS] + ["", ""]
    count = len(comparison["comparable_calls"])
    label = f"**total (the {count} rows with DB, isolated and serial)**"
    table.append([label, "", "", "", *_times("—", comparison["comparable"])])
    lines = ["| " + " | ".join(cells) + " |" for cells in table]
    lines.append("\n`*`: Input off the grid; the prediction is interpolated or extrapolated.")
    if layer := comparison["layer"]:
        total, active, span = (
            _us(layer[name]["mean_ms"]) for name in ("kernel_sum", "gpu_active", "span")
        )
        lines.append(
            f"Back-to-back execution: kernel time sum {total} µs, GPU busy {active} µs, "
            f"with the gaps between kernels {span} µs ({layer['kernels_per_run']} kernels)."
        )
    return "\n".join(lines)


def compare_group(comparisons: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """TP group: predicted and serial ms per step and rank, summed by layer and collective."""
    rows = []
    for ranks in zip(*(comparison["rows"] for comparison in comparisons), strict=True):
        rows.append(
            {
                "call": ranks[0]["call"],
                "layer": ranks[0]["layer"],
                "kernel": ranks[0]["kernel"],
                "collective": ranks[0]["collective"],
                "status": ranks[0]["status"],
                "db_ms": ranks[0]["db_ms"],
                "isolated_ms": [row["isolated_ms"] for row in ranks],
                "sim_ms": [row["sim_ms"] for row in ranks],
                "serial_ms": [row["serial_ms"] for row in ranks],
                "serial_clear_l2_ms": [row["serial_clear_l2_ms"] for row in ranks],
            }
        )

    def total(layer: int | None, collective: bool) -> dict[str, Any]:
        chosen = [
            row for row in rows if row["collective"] == collective and layer in (None, row["layer"])
        ]
        columns = ("sim_ms", "serial_ms", "serial_clear_l2_ms")
        return {
            column: [sum(row[column][rank] or 0.0 for row in chosen) for rank in range(len(ranks))]
            for column in columns
        } | {
            "without_prediction": sorted(
                {
                    row["call"]
                    for row in chosen
                    if row["status"] != "extra" and None in row["sim_ms"]
                }
            )
        }

    layers = sorted({row["layer"] for row in rows if row["layer"] is not None})
    return {
        "rows": rows,
        "totals": [
            {"layer": layer, "collective": collective, **total(layer, collective)}
            for layer in (*layers, None)
            for collective in (False, True)
        ],
        "spans_ms": [comparison["layer"]["span"]["mean_ms"] for comparison in comparisons],
        "environment": comparisons[0]["environment"],
        "memory_gib": [comparison["memory_gib"] for comparison in comparisons],
        "isolated_errors": [comparison["isolated_errors"] for comparison in comparisons],
        "check": [comparison["check"] for comparison in comparisons],
    }


def _ranks_us(values: Sequence[float | None]) -> str:
    return " / ".join(_us(value) for value in values)


def render_group(comparison: Mapping[str, Any]) -> str:
    """Markdown, in µs; "a / b / …" are ranks 0, 1, …"""
    lines = [
        "| layer | part | predicted (per rank) | serial (per rank) |",
        "| --- | --- | ---: | ---: |",
    ]
    for total in comparison["totals"]:
        layer = "all" if total["layer"] is None else f"L{total['layer']}"
        part = "all-reduce" if total["collective"] else "other kernels"
        missing = " (some calls have no prediction)" if total["without_prediction"] else ""
        lines.append(
            f"| {layer} | {part} | {_ranks_us(total['sim_ms'])}{missing} | "
            f"{_ranks_us(total['serial_ms'])} |"
        )
    lines += [
        "",
        "The whole segment, from the first kernel to the next run's first: "
        f"{_ranks_us(comparison['spans_ms'])} µs.",
        "",
        "| call | kernel | predicted | isolated | serial | serial, L2 cleared |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in comparison["rows"]:
        columns = ("sim_ms", "isolated_ms", "serial_ms", "serial_clear_l2_ms")
        cells = [row["call"], row["kernel"], *(_ranks_us(row[column]) for column in columns)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write(name: str, comparison: Mapping[str, Any], text: str, directory: Path) -> None:
    (directory / f"{name}.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (directory / f"{name}.md").write_text(text + "\n", encoding="utf-8")


def write(comparisons: Sequence[Mapping[str, Any]], directory: Path) -> str:
    """Write the comparison and return the text of ``comparison.md``.

    With several ranks, each also gets ``comparison.rank<r>.*`` and ``comparison.*`` is the group's.
    """
    if len(comparisons) == 1:
        text = render(comparisons[0])
        _write("comparison", comparisons[0], text, directory)
        return text
    for rank, comparison in enumerate(comparisons):
        _write(f"comparison.rank{rank}", comparison, render(comparison), directory)
    group = compare_group(comparisons)
    text = render_group(group)
    _write("comparison", group, text, directory)
    return text
