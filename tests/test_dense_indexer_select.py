"""Shape rules and the torch reference of the dense-matrix indexer runners.

The timed calls need a GPU; what decides whether a row is right does not.
"""

import pytest
import torch

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.attention import dense_indexer_select_reference as reference
from profiling.runners.attention.dense_indexer_select_sglang import (
    IndexShape,
    profile_dense_indexer_select_prefill_sglang_torch_topk,
    validate,
)
from profiling.runners.exceptions import KernelLaunchFailed

SHAPE = dict(
    requests=2,
    rows_per_request=7,
    context_len=1000,
    context_capacity=8461,
    num_heads=32,
    compress_ratio=2,
    top_k=512,
    candidate_blocks=2048,
    block_size=8,
    selection="all_keys",
)


@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_both_phases_run_in_the_sglang_image(phase):
    spec = find_kernel_profiler_spec(f"dense_indexer_select_{phase}", "sglang_torch_topk")
    assert spec.subprocess_env == "sglang_env"
    assert spec.supports.compute == frozenset({DType.MXFP4_E2M1})


def test_rows_of_a_request_are_its_last_tokens():
    shape = IndexShape(**SHAPE)
    # Positions 993..999 of each request; a pair of tokens is one key.
    assert [shape.visible_keys(row) for row in range(7)] == [497, 497, 498, 498, 499, 499, 500]
    assert shape.visible_keys(7) == 497
    assert shape.num_keys == 500


@pytest.mark.parametrize(
    ("changed", "head_dim", "dtype", "message"),
    [
        ({}, 128, "fp8_e4m3", "mxfp4_e2m1"),
        ({}, 64, "mxfp4_e2m1", "128 elements"),
        ({"selection": "best"}, 128, "mxfp4_e2m1", "selection"),
        ({"top_k": 0}, 128, "mxfp4_e2m1", "positive"),
        ({"compress_ratio": 4}, 128, "mxfp4_e2m1", "1 or 2"),
        ({"context_len": 6}, 128, "mxfp4_e2m1", "do not fit"),
        ({"context_len": 9000}, 128, "mxfp4_e2m1", "exceeds the capacity"),
    ],
)
def test_validate_rejects_what_the_engine_cannot_run(changed, head_dim, dtype, message):
    with pytest.raises(ValueError, match=message):
        validate(IndexShape(**{**SHAPE, **changed}), head_dim, dtype)


def test_index_keys_decodes_the_packed_page():
    page_size = 4
    pages = torch.zeros(2, page_size * 68, dtype=torch.uint8)
    # Slot 6 = page 1, offset 2. Codes 1..7 are 0.5, 1, 1.5, 2, 3, 4, 6; bit 3 is the sign.
    pages[1, 2 * 64] = 0x1 | (0xF << 4)
    pages[1, 2 * 64 + 16] = 0x6
    pages[1, page_size * 64 + 2 * 4 : page_size * 64 + 3 * 4] = torch.tensor([127, 129, 0, 0])
    keys = reference.index_keys(torch, pages, torch.tensor([6, 0]), page_size)
    assert keys.shape == (2, 128)
    assert keys[0, :2].tolist() == [0.5, -6.0]
    assert keys[0, 32].item() == 4.0 * 4
    assert keys[0].count_nonzero() == 3 and keys[1].count_nonzero() == 0


def test_row_scores_sum_the_positive_heads():
    query = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    keys = torch.tensor([[2.0, -1.0], [1.0, 3.0]])
    scores = reference.row_scores(torch, query, torch.tensor([1.0, 0.5]), keys)
    assert scores.tolist() == [2.0, 2.5]


def test_check_selection():
    scores = torch.tensor([5.0, 1.0, 4.0, 3.0, 2.0])
    reference.check_selection(torch, scores, torch.tensor([2, 0, -1]), 2, 2, None)
    # Fewer visible keys than top_k: all of them.
    reference.check_selection(torch, scores, torch.arange(5), 8, 2, None)
    # Inside blocks 1 and 2 the best two are keys 2 and 3.
    reference.check_selection(torch, scores, torch.tensor([3, 2]), 2, 2, torch.tensor([1, 2, -1]))
    for chosen, blocks in (
        ([0, 3], None),  # not the best
        ([0, 0], None),  # repeated
        ([0], None),  # too few
        ([0, 2], [1, 2]),  # outside the blocks
    ):
        blocks = None if blocks is None else torch.tensor(blocks)
        with pytest.raises(KernelLaunchFailed):
            reference.check_selection(torch, scores, torch.tensor(chosen), 2, 2, blocks)


def test_check_selection_allows_the_engine_s_rounding_only():
    chosen = torch.tensor([0])
    reference.check_selection(torch, torch.tensor([1.0, 1.01]), chosen, 1, 8, None)
    with pytest.raises(KernelLaunchFailed):
        reference.check_selection(torch, torch.tensor([1.0, 1.03]), chosen, 1, 8, None)


def test_check_blocks_wants_the_best_and_the_newest():
    scores = torch.tensor([9.0, 0.0, 1.0, 2.0, 5.0, 5.0, 0.5])
    reference.check_blocks(torch, scores, torch.tensor([3, 0]), kept=2, block_size=2)
    for blocks in ([0, 2], [3, 1], [3, 3], [3]):
        with pytest.raises(KernelLaunchFailed):
            reference.check_blocks(torch, scores, torch.tensor(blocks), kept=2, block_size=2)


def test_prefill_has_no_row_for_a_request_the_engine_skips():
    spec = {k: SHAPE[k] for k in ("num_heads", "compress_ratio", "top_k", "candidate_blocks")}
    with pytest.raises(ValueError, match="no compressed key"):
        profile_dense_indexer_select_prefill_sglang_torch_topk(
            num_queries=1,
            context_len=1,
            head_dim=128,
            block_size=8,
            selection="all_keys",
            dtype="mxfp4_e2m1",
            **spec,
        )
