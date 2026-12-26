"""CPU checks for the CUDA-graph replay helper shared by the comm runners."""

from __future__ import annotations

import inspect

import pytest

from profiling.runners.comm import _graph


def test_capture_length_is_bounded_and_shrinks_with_the_transfer():
    sizes = [1, 1 << 20, 1 << 26, 1 << 30, 1 << 33, 1 << 36]
    counts = [_graph.iters_per_graph(size) for size in sizes]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] == _graph._MAX_ITERS_PER_GRAPH
    assert counts[-1] == _graph._MIN_ITERS_PER_GRAPH
    # Once the byte budget binds, each capture replays about the same traffic.
    for size in (1 << 28, 1 << 30):
        assert _graph.iters_per_graph(size) * size == pytest.approx(
            _graph._GRAPH_BYTE_BUDGET, rel=0.15
        )


def test_capture_length_depends_only_on_the_spec_bytes():
    """Ranks that capture different counts deadlock, so the count must be a pure
    function of the per-call bytes every rank derives from the same spec."""
    assert list(inspect.signature(_graph.iters_per_graph).parameters) == ["bytes_per_call"]
    body = inspect.getsource(_graph.iters_per_graph)
    for rank_local in ("rank", "elapsed", "Event", "all_reduce"):
        assert rank_local not in body


def test_the_mnnvl_runner_times_with_the_shared_helper():
    from profiling.runners.comm import moe_ep_mnnvl_lamport

    assert moe_ep_mnnvl_lamport._graph_time_ms is _graph.graph_time_ms
