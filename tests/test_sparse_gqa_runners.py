"""CPU checks of what the sparse GQA runners feed and check their kernels with."""

from __future__ import annotations

import pytest
import torch

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.attention.block_sparse_gqa_prefill_flashinfer import (
    recorded_block_selection,
    request_rows,
)
from profiling.runners.attention.sparse_selection import (
    packed_token_ids,
    random_group_selection,
    selected_tokens,
)
from profiling.runners.exceptions import ProfilerNotImplemented


@pytest.mark.parametrize("position", [0, 2, 3, 8, 30])
def test_packed_ids_are_the_selected_groups_then_the_open_tail(position) -> None:
    blocks = torch.tensor([[1, 0, -1]], dtype=torch.int32) if position >= 7 else None
    if blocks is None:
        blocks = torch.tensor([[0 if position >= 3 else -1, -1, -1]], dtype=torch.int32)
    ids = packed_token_ids(torch, blocks, torch.tensor([position]), 4)[0]
    count = int(ids[-1])
    groups = [4 * block + i for block in blocks[0].tolist() if block >= 0 for i in range(4)]
    tail = list(range((position + 1) // 4 * 4, position + 1))
    assert ids[:count].tolist() == groups + tail
    assert (ids[count:-1] == -1).all()


@pytest.mark.parametrize("context_len", [1, 5, 64, 4099])
def test_a_random_selection_attends_what_the_metrics_count(context_len) -> None:
    blocks, positions, _ = random_group_selection(
        torch, num_rows=3, context_len=context_len, token_topk=2048, compress_ratio=4, device="cpu"
    )
    counts = packed_token_ids(torch, blocks, positions, 4)[:, -1]
    assert counts.tolist() == [selected_tokens(context_len, 2048, 4)] * 3


def test_prefill_rows_are_one_prompts_last_or_whole_prompts() -> None:
    assert request_rows(2048, 131072) == [(129024, 2048)]
    assert request_rows(64, 64) == [(0, 64)]
    assert request_rows(150, 64) == [(0, 64), (0, 64), (0, 22)]


@pytest.mark.parametrize("context_len", [1, 64, 2048, 4096, 8192, 32768, 131072])
def test_a_selection_is_recorded_for_every_row_the_grid_measures(context_len) -> None:
    for num_rows in (1, 2048, 8192):
        first, rows = request_rows(num_rows, context_len)[0]
        positions = torch.arange(first, first + rows)
        blocks = recorded_block_selection(torch, positions, 512, 4)
        complete = (positions + 1) // 4
        assert torch.equal((blocks >= 0).sum(1), complete.clamp(max=512))
        assert bool((blocks.max(1).values < complete.clamp(min=1)).all())
        held = blocks[:, 1:] >= 0
        assert bool((blocks[:, 1:] > blocks[:, :-1])[held].all())


def test_an_unrecorded_selection_is_not_measured() -> None:
    with pytest.raises(ProfilerNotImplemented, match="position 60000"):
        recorded_block_selection(torch, torch.tensor([60000]), 512, 4)
    with pytest.raises(ProfilerNotImplemented, match="recorded for"):
        recorded_block_selection(torch, torch.tensor([8000]), 256, 4)


def test_flashinfer_backends_are_sm10x_only() -> None:
    prefill = find_kernel_profiler_spec("block_sparse_gqa_prefill", "flashinfer_prims_ts")
    decode_topk = find_kernel_profiler_spec("dsa_persistent_topk_decode", "flashinfer_gvr2")
    for spec, dtype in ((prefill, DType.FP8_E4M3), (decode_topk, DType.FP32)):
        assert spec.supports.allows(dtype, gpu="NVIDIA B200")
        assert not spec.supports.allows(dtype, gpu="NVIDIA H200")
        assert spec.subprocess_env == "vllm_env"
