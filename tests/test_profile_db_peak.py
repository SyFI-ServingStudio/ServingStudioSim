from __future__ import annotations

import sqlite3

import pytest

from profiling.db.peak import over_peak, refuse_new_rows_over_peak
from profiling.gpu_catalog import resolve_gpu_spec


def _gbps(moved_bytes: float, time_ms: float) -> float:
    return moved_bytes / time_ms / 1e6


def test_one_l2_of_bytes_may_come_on_top_of_the_memory_bandwidth() -> None:
    b200 = resolve_gpu_spec("NVIDIA B200")
    assert b200 is not None and b200.l2_cache_mib is not None
    most = 8000e6 * 0.1 + b200.l2_cache_mib * 2**20
    assert not over_peak(b200, 0.1, 0.0, _gbps(most * 0.999, 0.1))
    assert over_peak(b200, 0.1, 0.0, _gbps(most * 1.001, 0.1))


def test_flops_past_the_highest_dense_peak_are_refused() -> None:
    b200 = resolve_gpu_spec("NVIDIA B200")
    assert b200 is not None
    assert not over_peak(b200, 1.0, 9000.0, 0.0)
    assert over_peak(b200, 1.0, 9001.0, 0.0)


def _toy(gbps: float) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE toy (gpu_name, backend, m, args_hash, time_ms, tflops, memory_bandwidth_gbps)"
    )
    conn.execute("INSERT INTO toy VALUES ('NVIDIA B200', 'b', 7, x'01', 1.0, 0.0, ?)", (gbps,))
    return conn


def test_only_a_row_the_left_input_lacks_is_refused() -> None:
    refuse_new_rows_over_peak(None, _toy(7000.0), "toy")
    refuse_new_rows_over_peak(_toy(9000.0), _toy(9000.0), "toy")
    with pytest.raises(
        ValueError, match=r"b on NVIDIA B200 \(m=7\): 1000\.00 us, 9000 GB/s, peak 8000 "
    ):
        refuse_new_rows_over_peak(_toy(7000.0), _toy(9000.0), "toy")
    with pytest.raises(ValueError, match="past the GPU's peak"):
        refuse_new_rows_over_peak(None, _toy(9000.0), "toy")
