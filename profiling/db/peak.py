"""Rates no GPU can reach: a stored row past them has wrong bytes, flops or time.

A row's bytes are what the call must move, so its rate stays under the GPU's
catalog bandwidth (``gpu/spec.json``) except for what the call finds in L2 again;
one full L2 is allowed for that, none on a GPU whose L2 the catalog lacks. Its flops
stay under the highest dense peak of the catalog, whatever the dtype.
"""

from __future__ import annotations

import sqlite3
from collections import Counter

from profiling.db.storage import quote
from profiling.gpu_catalog import GpuSpecResolution, resolve_gpu_spec

_RATES = {"time_ms", "tflops", "memory_bandwidth_gbps"}


def over_peak(spec: GpuSpecResolution, time_ms: float, tflops: float, gbps: float) -> bool:
    peaks = (spec.fp4_tflops, spec.fp8_tflops, spec.bf16_tflops, spec.fp16_tflops)
    most_flops = max((peak for peak in peaks if peak is not None), default=None)
    if most_flops is not None and tflops > most_flops:
        return True
    if spec.mem_bandwidth_gbps is None:
        return False
    from_l2 = (spec.l2_cache_mib or 0.0) * 2**20
    return gbps * 1e6 * time_ms - from_l2 > spec.mem_bandwidth_gbps * 1e6 * time_ms


def refuse_new_rows_over_peak(
    left: sqlite3.Connection | None, right: sqlite3.Connection, kind: str
) -> None:
    """Raise when ``right`` brings a ``kind`` row past its GPU's peak that ``left`` has not."""
    names = {row[1] for row in right.execute(f"PRAGMA table_info({quote(kind)})")}
    if not _RATES <= names:
        return
    query = (
        "SELECT gpu_name, backend, args_hash, time_ms, tflops, memory_bandwidth_gbps "
        f"FROM {quote(kind)}"
    )
    known = {tuple(row) for row in left.execute(query)} if left is not None else set()
    specs: dict[str, GpuSpecResolution | None] = {}
    found: Counter[tuple[str, str]] = Counter()
    for gpu_name, backend, args_hash, time_ms, tflops, gbps in right.execute(query):
        if gpu_name not in specs:
            specs[gpu_name] = resolve_gpu_spec(gpu_name)
        spec = specs[gpu_name]
        if spec is None or not over_peak(spec, time_ms, tflops or 0.0, gbps or 0.0):
            continue
        if (gpu_name, backend, args_hash, time_ms, tflops, gbps) not in known:
            found[backend, gpu_name] += 1
    if found:
        groups = ", ".join(f"{b} on {g}: {n}" for (b, g), n in sorted(found.items()))
        raise ValueError(f"{kind} has new rows past the GPU's peak rate ({groups})")
