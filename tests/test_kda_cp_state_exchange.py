"""CPU tests for the ``kda_cp_state_exchange`` scan schedule, composition and spec checks."""

from __future__ import annotations

import pytest
import torch

from profiling.db.args import DType
from profiling.kernels.kda_cp_state_exchange import busiest_rank_bytes, spec_error, tree_distances
from profiling.runners.comm.kda_cp_state_exchange import emulate_tree


def _spec(**overrides):
    spec = {"num_gpus": 8, "num_heads": 64, "head_dim": 128, "dtype": "fp32"}
    spec.update(overrides)
    return spec


def test_spec_error_rejects_shapes_the_scan_cannot_run():
    # A one-rank group has nothing to exchange and a bf16 map is not the measured
    # contract; both must fail before the rank group spawns.
    assert spec_error(_spec()) is None
    assert spec_error(_spec(num_gpus=1)) is not None
    assert spec_error(_spec(num_heads=0)) is not None
    assert spec_error(_spec(dtype="bf16")) is not None


@pytest.mark.parametrize("world", [2, 3, 4, 5, 8])
def test_tree_rounds_give_each_rank_the_state_its_segment_starts_from(world):
    # A wrong composition order (Q_p @ Q vs Q @ Q_p), a missing round, or a
    # round that composes the already-updated pair would hand a rank the wrong
    # S_in; compare against the sequential scan S_in(r) = m_{r-1}(...m_0(0)).
    generator = torch.Generator().manual_seed(7)
    qs = [torch.randn(2, 4, 4, generator=generator, dtype=torch.float64) for _ in range(world)]
    bs = [torch.randn(2, 4, 4, generator=generator, dtype=torch.float64) for _ in range(world)]
    received = emulate_tree(torch, qs, bs)
    state = torch.zeros(2, 4, 4, dtype=torch.float64)
    for rank in range(1, world):
        state = state @ qs[rank - 1] + bs[rank - 1]
        torch.testing.assert_close(received[rank - 1], state)


def test_rank0_bytes_count_one_pair_per_round_and_the_final_state():
    # The algbw/busbw columns divide these bytes by the time; 8 ranks run 3 rounds.
    assert tree_distances(8) == [1, 2, 4]
    assert tree_distances(2) == [1]
    state = 64 * 128 * 128 * 4
    assert busiest_rank_bytes(8, 64, 128, DType.FP32) == 7 * state
    assert busiest_rank_bytes(2, 64, 128, DType.FP32) == 3 * state
