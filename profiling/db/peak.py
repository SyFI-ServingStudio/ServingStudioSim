"""Rates no GPU can reach: a stored row past them has wrong bytes, flops or time.

A row's bytes are what the call must move, so its rate stays under the GPU's
catalog bandwidth (``gpu/spec.json``) except for what the call finds in L2 again;
one full L2 is allowed for that, none on a GPU whose L2 the catalog lacks. Its flops
stay under the highest dense peak of the catalog, whatever the dtype.
"""

from __future__ import annotations

import sqlite3

from profiling.db.storage import NON_ARG_COLUMNS, quote
from profiling.gpu_catalog import GpuSpecResolution, resolve_gpu_spec

_RATES = {"time_ms", "tflops", "memory_bandwidth_gbps"}
# How many rows a refusal names; it counts them all.
_NAMED_ROWS = 10


def over_peak(spec: GpuSpecResolution, time_ms: float, tflops: float, gbps: float) -> str | None:
    """The rate of a row past its GPU's peak beside that peak, or None."""
    peaks = (spec.fp4_tflops, spec.fp8_tflops, spec.bf16_tflops, spec.fp16_tflops)
    most_flops = max((peak for peak in peaks if peak is not None), default=None)
    if most_flops is not None and tflops > most_flops:
        return f"{tflops:.0f} TFLOPS, peak {most_flops:.0f}"
    if spec.mem_bandwidth_gbps is None:
        return None
    from_l2 = (spec.l2_cache_mib or 0.0) * 2**20
    most_gbps = spec.mem_bandwidth_gbps + from_l2 / (time_ms * 1e6)
    if gbps > most_gbps:
        return (
            f"{gbps:.0f} GB/s, peak {spec.mem_bandwidth_gbps:.0f}"
            f" and {most_gbps:.0f} with one L2 of {from_l2 / 2**20:.1f} MiB"
        )
    return None


def refuse_new_rows_over_peak(
    left: sqlite3.Connection | None, right: sqlite3.Connection, kind: str
) -> None:
    """Raise, naming the rows, when ``right`` brings ``kind`` rows past their GPU's peak
    that ``left`` has not."""
    names = {row[1] for row in right.execute(f"PRAGMA table_info({quote(kind)})")}
    if not _RATES <= names:
        return
    stored = "gpu_name, backend, args_hash, time_ms, tflops, memory_bandwidth_gbps"
    query = f"SELECT {stored} FROM {quote(kind)}"
    known = {tuple(row) for row in left.execute(query)} if left is not None else set()
    args = sorted(names - NON_ARG_COLUMNS - _RATES)
    specs: dict[str, GpuSpecResolution | None] = {}
    found: list[str] = []
    for row in right.execute(query).fetchall():
        gpu_name, backend, args_hash, time_ms, tflops, gbps = row
        if gpu_name not in specs:
            specs[gpu_name] = resolve_gpu_spec(gpu_name)
        spec = specs[gpu_name]
        why = spec and over_peak(spec, time_ms, tflops or 0.0, gbps or 0.0)
        if not why or tuple(row) in known:
            continue
        if len(found) < _NAMED_ROWS:
            values = right.execute(
                f"SELECT {', '.join(map(quote, args))} FROM {quote(kind)} "
                "WHERE gpu_name = ? AND backend = ? AND args_hash = ?",
                (gpu_name, backend, args_hash),
            ).fetchone()
            shape = ", ".join(f"{name}={value}" for name, value in zip(args, values, strict=True))
            found.append(f"{backend} on {gpu_name} ({shape}): {time_ms * 1e3:.2f} us, {why}")
        else:
            found.append("")
    if found:
        more = f"\n  and {len(found) - _NAMED_ROWS} more" if len(found) > _NAMED_ROWS else ""
        raise ValueError(
            f"{kind} has {len(found)} new rows past the GPU's peak rate:\n  "
            + "\n  ".join(found[:_NAMED_ROWS])
            + more
        )
