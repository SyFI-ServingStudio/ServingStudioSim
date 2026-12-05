"""CPU semantic checks for the block-selected, value-suffix MQA profiler."""

import hashlib
from pathlib import Path

import pytest
import torch

from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference


@pytest.mark.parametrize("ordered_dot", [False, True])
def test_reference_maps_logical_pages_and_drops_rotary_values(ordered_dot):
    # Page 0 -> physical 1, page 1 -> physical 0. Uniform logits (zero q)
    # should average the *three* visible tokens, ignoring the future token in
    # the partial final page and a -1 slot in the middle of the selection.
    q = torch.zeros(1, 2, 4).to(torch.float8_e4m3fn)
    kv = torch.tensor([[7, 7, 3, 2], [7, 7, 64, 64], [7, 7, 1, 4], [7, 7, 2, 6]]).to(
        torch.float8_e4m3fn
    )
    blocks = torch.tensor([[1, -1, 0]], dtype=torch.int32)
    table = torch.tensor([[1, 0]], dtype=torch.int32)
    out = torch.empty(1, 2, 2, dtype=torch.bfloat16)
    args = (q, kv, blocks, table, torch.tensor([0]), torch.tensor([2]), out)
    torch.testing.assert_close(
        reference(args, 2, 0, ordered_dot=ordered_dot), torch.tensor([[2, 4], [2, 4]]).bfloat16()
    )
    blocks.fill_(-1)
    assert reference(args, 2, 0, ordered_dot=ordered_dot).count_nonzero() == 0


@pytest.mark.parametrize("group", [0, 1, 9])
def test_fixture_has_unique_selected_blocks_and_no_future_physical_pages(group):
    q, kv, blocks, table, request, pos, _ = make_inputs(13, 85, 4, 16, 8, 4, 6, group, device="cpu")
    assert q.dtype == kv.dtype == torch.float8_e4m3fn
    for i, row in enumerate(blocks):
        valid = row[row >= 0]
        assert valid.unique().numel() == valid.numel()
        assert valid.min() == 0 and valid.max() == pos[i] // 4
        assert (table[request[i], valid.long()] < kv.shape[0] // 4).all()


def test_fp8_correctness_guard_checks_each_head_not_only_global_error():
    ref = torch.ones(3, 16, 192, dtype=torch.bfloat16)
    actual = ref.clone()
    actual[0, 3].zero_()
    with pytest.raises(AssertionError):
        check_output(actual, ref)


def test_frozen_fa4_source_hashes():
    root = Path(__file__).resolve().parents[1]
    manifest = root / "tools/msa2-attn/fa4_files.sha256"
    for line in manifest.read_text().splitlines():
        digest, relative = line.split("  ")
        assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == digest, relative


def test_centered_fp32_oracle_cancels_a_common_rotary_offset():
    # Both tokens have the same large rotary projection. Their relative
    # attention weight depends only on the difference between the suffixes.
    args = make_inputs(1, 2, 1, 256, 192, 16, 1, 0, device="cpu")
    q, cache, *_ = args
    q.zero_()
    cache.zero_()
    q[:, :, :64].fill_(448)
    cache[:, :64].fill_(448)
    q[0, 0, 64] = 1
    cache[1, 64] = 0.5
    expected = torch.zeros(1, 192, dtype=torch.bfloat16)
    expected[0, 0] = 0.5 * torch.sigmoid(torch.tensor(0.5 / 16))
    assert torch.equal(reference(args, 16, 0, center_keys=True), expected)
