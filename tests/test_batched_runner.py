"""Unit tests for the list-runner contract adapter + worker payload round-trip.

Pure CPU (no GPU, no subprocess): exercises ``batched`` — the single-spec → list
adapter every compute runner is wrapped in — and the
``RunnerResult -> worker payload -> ChunkResult`` round-trip the collapsed worker
loop depends on. The runner contract is ``run(list[dict]) -> list[RunnerResult]``,
1:1 and in order; these lock that in.
"""

from __future__ import annotations

import sys
import types

from profiling.exec.local_worker import _to_payload
from profiling.exec.payload import chunk_result_from_payload
from profiling.runners.batched import batched
from profiling.runners.metrics import ComputeMetrics, RunnerResult, note_doubt


def _compute(value: int) -> ComputeMetrics:
    return ComputeMetrics(time_ms=float(value), tflops=1.0, memory_bandwidth_gbps=2.0)


def test_batched_preserves_order_and_count():
    calls: list[dict] = []

    def single_fn(**kwargs) -> ComputeMetrics:
        calls.append(kwargs)
        return _compute(kwargs["value"])

    results = batched(single_fn)([{"value": 1}, {"value": 2}, {"value": 3}])

    assert len(results) == 3
    assert [r.metrics.time_ms for r in results] == [1.0, 2.0, 3.0]
    assert all(r.error is None for r in results)
    # Coerced kwargs are forwarded verbatim, in order (the worker already coerced).
    assert calls == [{"value": 1}, {"value": 2}, {"value": 3}]


def test_batched_captures_per_item_error_without_aborting():
    def single_fn(**kwargs) -> ComputeMetrics:
        if kwargs["value"] == 2:
            raise RuntimeError("boom")
        return _compute(kwargs["value"])

    results = batched(single_fn)([{"value": 1}, {"value": 2}, {"value": 3}])

    assert len(results) == 3
    # One bad shape is captured as an error; its neighbours still succeed, in order.
    assert results[0].metrics is not None and results[0].error is None
    assert results[1].metrics is None and results[1].error == "boom"
    assert results[2].metrics is not None and results[2].error is None


def test_batched_empty_list_returns_empty():
    assert batched(lambda **_: _compute(0))([]) == []


def test_to_payload_success_round_trips_through_chunk_result():
    metrics = _compute(5)
    payload = _to_payload(
        RunnerResult(metrics=metrics),
        gpu_name="NVIDIA H100",
        runtime_versions={"cuda_version": "13.0", "backend_version": "0.23.0"},
    )

    assert payload == {
        "ok": True,
        "metrics": {
            "kind": "compute",
            "time_ms": 5.0,
            "tflops": 1.0,
            "memory_bandwidth_gbps": 2.0,
            "energy_j": 0.0,
        },
        "gpu_name": "NVIDIA H100",
        "cuda_version": "13.0",
        "backend_version": "0.23.0",
    }
    chunk = chunk_result_from_payload(payload)
    assert chunk.metrics == metrics
    # The worker's reported name is physical-GPU provenance, not the DB cache key.
    assert chunk.observed_gpu_name == "NVIDIA H100"
    assert chunk.cuda_version == "13.0"
    assert chunk.backend_version == "0.23.0"
    assert chunk.error is None


def test_to_payload_error_round_trips_through_chunk_result():
    payload = _to_payload(RunnerResult(error="kernel failed"), gpu_name="NVIDIA H100")
    assert payload == {"ok": False, "error": "kernel failed"}

    chunk = chunk_result_from_payload(payload)
    assert chunk.metrics is None
    assert chunk.error == "kernel failed"


def test_every_spec_starts_with_an_empty_allocator(monkeypatch):
    seen = []
    cuda = types.SimpleNamespace(
        is_available=lambda: True, empty_cache=lambda: seen.append("empty")
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))

    def single_fn(value):
        seen.append(value)
        return _compute(value)

    batched(single_fn)([{"value": 1}, {"value": 2}])
    assert seen == ["empty", 1, "empty", 2]


def test_a_doubt_stays_with_the_spec_whose_timer_noted_it():
    def single_fn(value):
        if value != 2:
            note_doubt(f"starved {value}", retries=2)
        if value == 1:
            raise RuntimeError("failed after its timer")
        return _compute(value)

    failed, clean, doubted = batched(single_fn)([{"value": 1}, {"value": 2}, {"value": 3}])
    assert failed.error and failed.doubt is None
    assert (clean.doubt, clean.retries) == (None, 0)
    assert (doubted.doubt, doubted.retries) == ("starved 3", 2)
