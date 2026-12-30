"""CPU semantic checks for the block-selected, value-suffix MQA profiler."""

import pytest
import torch

from profiling.db.args import DType
from profiling.db.registry import iter_kernel_profiler_specs
from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference
from profiling.runners.attention.sparse_shared_kv_mqa_attention import profile_msa2_official_q8kv8
from profiling.runners.attention.sparse_shared_kv_msa2 import official_inputs
from profiling.runners.exceptions import ProfilerNotImplemented

BLOCK = 16


def test_registered_backends_and_their_images():
    # The best deployments' decode and prefill candidates; trtllm_selected_pages
    # (comparison only, wrong on repeated partial tail pages) is not registered.
    specs = {s.backend: s for s in iter_kernel_profiler_specs("sparse_shared_kv_mqa_attention")}
    assert set(specs) == {
        "cute_paged_decode",
        "fa4_paged_prefill",
        "gluon_paged_tcgen05",
        "msa2_official_q8kv8",
        "sm100_paged_umma",
        "split_decode",
        "tilelang",
        "triton",
    }
    for backend, spec in specs.items():
        assert spec.supports.compute == spec.supports.kv == frozenset({DType.FP8_E4M3})
        assert spec.subprocess_env == (
            "msa2_env" if backend == "msa2_official_q8kv8" else "vllm_env"
        )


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


@pytest.mark.parametrize(
    ("rows", "context", "group", "cu", "lens"),
    [
        (27, 700, 9, [0, 9, 18, 27], [700, 700, 700]),
        # A prefill chunk longer than its context: one full request, then a partial one.
        (40, 30, 0, [0, 30, 40], [30, 10]),
    ],
)
def test_official_regrouped_pages_and_topk_keep_every_selected_token(
    rows, context, group, cu, lens
):
    # Catches a wrong 16->128 page regrouping, request split or local-block move:
    # the official wrapper would then read other bytes than the oracle checks.
    args = make_inputs(rows, context, 2, 8, 4, BLOCK, 12, group, device="cpu")
    q, cache, blocks, table, req, pos, _ = args
    cu_q, seq_lens, page_table, kv, topk, length, max_kv_len = official_inputs(args, BLOCK)
    assert cu_q.tolist() == cu and seq_lens.tolist() == lens and max_kv_len == max(lens)
    assert page_table.shape[1] * 128 >= max_kv_len
    request = torch.repeat_interleave(torch.arange(len(lens)), torch.diff(cu_q).long())
    source = cache.view(torch.uint8)
    target = kv.view(torch.uint8)
    for i in range(rows):
        n = int(length[0, i])
        live = topk[0, i, :n]
        assert (topk[0, i, n:] == -1).all()
        assert live[-1] == pos[i] // BLOCK
        assert sorted(live.tolist()) == sorted(blocks[i][blocks[i] >= 0].tolist())
        tokens = (live[:, None].long() * BLOCK + torch.arange(BLOCK)).flatten()
        tokens = tokens[tokens <= pos[i]]
        want = source[table[req[i]].long()[tokens // BLOCK] * BLOCK + tokens % BLOCK]
        got = target[page_table[request[i]].long()[tokens // 128], tokens % 128]
        assert torch.equal(got, want)


@pytest.mark.parametrize("override", [{"num_q_heads": 16}, {"top_k_blocks": 256}])
def test_official_attention_rejects_what_its_wrapper_cannot_run(override):
    spec = dict(
        num_rows=9,
        context_len=4096,
        num_q_heads=128,
        qk_dim=256,
        rope_dim=64,
        v_dim=192,
        block_size=16,
        top_k_blocks=128,
        rows_per_request=9,
        q_dtype="fp8_e4m3",
        kv_dtype="fp8_e4m3",
    )
    with pytest.raises(ProfilerNotImplemented):
        profile_msa2_official_q8kv8(**{**spec, **override})
