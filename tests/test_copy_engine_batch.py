"""Unit tests for the ``copy_engine_batch`` L1 kernel kind (no GPU, no DB)."""

from __future__ import annotations

from dataclasses import fields

from profiling.kernels.copy_engine_batch import KIND, ROUTES, CopyEngineBatchArgs, gpu_count
from profiling.runners.comm import copy_engine_batch as runner


def test_args_match_the_rust_enumerate_fields():
    # Rust `CopyEngineBatchSpec::enumerate` emits route, num_pieces, piece_bytes
    # (plus backend); a renamed or reordered field keys rows Rust never reads.
    assert KIND == "copy_engine_batch"
    assert [f.name for f in fields(CopyEngineBatchArgs)] == ["route", "num_pieces", "piece_bytes"]


def test_peer_routes_reserve_two_gpus():
    # A peer copy run on one reserved GPU would fail (or copy within one GPU).
    assert gpu_count({"route": "peer_pull"}) == 2
    assert gpu_count({"route": "peer_push"}) == 2
    assert gpu_count({"route": "h2d"}) == 1
    assert gpu_count({"route": "d2h"}) == 1


def test_runner_and_registry_agree_on_routes():
    assert tuple(runner.ROUTES) == ROUTES


def test_bad_specs_fail_per_spec_without_touching_cuda():
    out = runner.profile_copy_engine_batch(
        [
            {"route": "d2d_same", "num_pieces": 4, "piece_bytes": 4096},
            {"route": "h2d", "num_pieces": 0, "piece_bytes": 4096},
        ]
    )
    assert [r.metrics for r in out] == [None, None]
    assert "unknown route" in out[0].error
    assert ">= 1" in out[1].error


def test_pool_holds_twice_the_batch_in_page_slots():
    # Pieces scatter over twice their slots; a 1-byte piece still takes a page.
    assert runner._pool_bytes({"num_pieces": 3, "piece_bytes": 1}) == 2 * 3 * 4096
    assert runner._pool_bytes({"num_pieces": 2, "piece_bytes": 4097}) == 2 * 2 * 8192
