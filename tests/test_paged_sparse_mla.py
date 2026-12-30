"""Index layout and the torch reference of the paged sparse MLA runner.

The timed call needs compute capability 12.0. Which keys a row reads, and what the kernel
rounds, can be checked without it.
"""

import pytest
import torch

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.attention import paged_sparse_mla_reference as reference
from profiling.runners.attention.paged_sparse_mla_sglang_sm120 import (
    REL_FROBENIUS_TOL,
    CallShape,
    compressed_indices,
    window_indices,
)

SHAPE = dict(
    num_requests=2,
    rows_per_request=7,
    context_before=1000,
    num_heads=16,
    query_heads=16,
    swa_window=128,
    swa_index_capacity=128,
    swa_visibility="causal",
    swa_pool_tokens=49664,
    compress_ratio=2,
    extra_index_capacity=512,
    page_size=256,
)
WINDOW_ONLY = {"compress_ratio": 0, "extra_index_capacity": 0}
BLOCK = {"swa_visibility": "block", "swa_index_capacity": 192, **WINDOW_ONLY}


def test_the_row_runs_on_sm120_in_the_sglang_image():
    spec = find_kernel_profiler_spec("paged_sparse_mla", "sglang_flashinfer_sm120")
    assert spec.subprocess_env == "sglang_env"
    assert spec.supports.sm_targets == frozenset({"sm_120f"})
    assert spec.supports.kv == frozenset({DType.FP8_E4M3})


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"num_requests": 0}, "positive"),
        ({"context_before": -1}, "context_before"),
        ({"swa_visibility": "all"}, "swa_visibility"),
        ({"query_heads": 32}, "64-head pad"),
        ({"num_heads": 128, "query_heads": 64}, "64-head pad"),
        ({"swa_index_capacity": 100}, "multiple of 64"),
        ({"swa_index_capacity": 64}, "cover the 128"),
        ({**BLOCK, "swa_index_capacity": 128}, "cover the 135"),
        ({"page_size": 64}, "256-token pages"),
        ({"compress_ratio": 3}, "compress_ratio 3"),
        ({"compress_ratio": 0}, "zero together"),
        ({"extra_index_capacity": 0}, "zero together"),
        ({"swa_pool_tokens": 256}, "do not fit"),
    ],
)
def test_shapes_the_engine_cannot_run_raise(changed, message):
    with pytest.raises(ValueError, match=message):
        CallShape(**{**SHAPE, **changed})


def test_a_causal_row_reads_the_window_that_ends_at_itself():
    shape = CallShape(**SHAPE)
    slots, counts = window_indices(torch, shape, "cpu")
    assert counts.tolist() == [128] * 14
    # Positions 873..1006 lie in the pages 768..1023, so one page per request.
    assert shape.window_pages == 1
    assert slots[0].tolist() == [1000 - 768 - k for k in range(128)]
    assert slots[13].tolist() == [256 + 1006 - 768 - k for k in range(128)]


def test_a_short_context_leaves_window_slots_empty():
    slots, counts = window_indices(torch, CallShape(**{**SHAPE, "context_before": 3}), "cpu")
    assert counts.tolist() == [4, 5, 6, 7, 8, 9, 10] * 2
    assert slots[0].tolist() == [3, 2, 1, 0] + [-1] * 124


def test_a_window_across_a_page_boundary_touches_two_pages():
    shape = CallShape(**{**SHAPE, "context_before": 1024})
    assert shape.window_pages == 2
    slots, _ = window_indices(torch, shape, "cpu")
    assert slots.unique().numel() == 2 * (127 + 7)
    assert slots.max() < 2 * 2 * 256


def test_every_row_of_a_block_reads_the_same_keys():
    shape = CallShape(**{**SHAPE, **BLOCK})
    slots, counts = window_indices(torch, shape, "cpu")
    assert counts.tolist() == [135] * 14
    assert (slots[:7] == slots[0]).all()
    assert slots[0, :135].tolist() == [872 - 768 + k for k in range(135)]
    assert (slots[0, 135:] == -1).all()


def test_compressed_keys_are_distinct_visible_and_per_request():
    slots, counts, pages = compressed_indices(torch, CallShape(**SHAPE), "cpu")
    # Position 1000 is the 1001st token: 500 keys of two tokens. Position 1006 sees 503.
    assert counts.tolist() == [500, 501, 501, 502, 502, 503, 503] * 2
    assert pages == 2 * 4 + 1  # 503 keys on 128-key pages
    for row in (0, 6, 7, 13):
        valid = slots[row][slots[row] >= 0]
        assert valid.unique().numel() == counts[row]
        assert (valid // (4 * 128) == row // 7).all()


def test_compressed_keys_stop_at_the_capacity():
    slots, counts, _ = compressed_indices(
        torch, CallShape(**{**SHAPE, "context_before": 100_000}), "cpu"
    )
    assert set(counts.tolist()) == {512}
    assert slots[0].max() > 49_000  # spread over the whole context


def _fake_rows(rows, keys):
    exponents = torch.randint(-9, -5, (rows, keys, 7)).float()
    codes = reference.round_fp8(torch, torch.randn(rows, keys, 448) * 100)
    rope = torch.randn(rows, keys, 64).to(torch.bfloat16).float()
    return codes, torch.exp2(exponents), rope


def test_reference_without_fp8_steps_is_plain_attention_with_a_sink():
    torch.manual_seed(0)
    codes, scales, rope = _fake_rows(3, 128)
    q, sink = torch.randn(3, 4, 512), torch.randn(4)
    valid = torch.rand(3, 128) < 0.8
    got = reference.attention(
        torch, q, codes, scales, rope, valid, sink, 0.05, fp8_query=False, fp8_weights=False
    )
    keys = torch.cat([codes * scales.repeat_interleave(64, dim=-1), rope], dim=-1)
    want = torch.zeros(3, 4, 512)
    for r in range(3):
        for h in range(4):
            seen = keys[r][valid[r]]
            weight = torch.exp(0.05 * seen @ q[r, h])
            want[r, h] = weight @ seen / (weight.sum() + torch.exp(sink[h]))
    assert torch.allclose(got.float(), want, rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("keys", [128, 640])
def test_the_fp8_steps_explain_a_three_percent_gap(keys):
    """Without them the decode kernel reads 3.05-3.07% off; each step alone is above the
    runner's tolerance, so a wrong step cannot pass the check."""

    torch.manual_seed(0)
    values = torch.randn(8, keys, 448)
    groups = values.unflatten(-1, (7, 64))
    scales = torch.exp2(torch.ceil(torch.log2(groups.abs().amax(-1) / 448)))
    codes = reference.round_fp8(torch, groups / scales.unsqueeze(-1)).flatten(-2)
    rope = torch.randn(8, keys, 64).to(torch.bfloat16).float()
    q, sink = torch.randn(8, 16, 512).to(torch.bfloat16), torch.randn(16)
    valid = torch.ones(8, keys, dtype=torch.bool)

    def run(fp8_query, fp8_weights):
        return reference.attention(
            torch,
            q,
            codes,
            scales,
            rope,
            valid,
            sink,
            512**-0.5,
            fp8_query=fp8_query,
            fp8_weights=fp8_weights,
        ).float()

    plain, kernel = run(False, False), run(True, True)

    def gap(a, b):
        return ((a - b).norm() / b.norm()).item()

    assert 0.027 < gap(kernel, plain) < 0.033
    assert gap(run(False, True), kernel) > 1.5 * REL_FROBENIUS_TOL
    assert gap(run(True, False), kernel) > 1.5 * REL_FROBENIUS_TOL


def test_cache_rows_are_read_from_their_page():
    page_size, pages = 128, 3
    cache = torch.randint(0, 100, (pages, page_size * 584 + 64), dtype=torch.uint8)
    codes, scales, rope = reference.read_cache_rows(
        torch, cache, torch.tensor([[2 * page_size + 5]]), page_size
    )
    page = cache[2]
    row = page[5 * 576 : 6 * 576]
    assert torch.equal(codes[0, 0], row[:448].view(torch.float8_e4m3fn).float())
    assert torch.equal(rope[0, 0], row[448:].contiguous().view(torch.bfloat16).float())
    exponents = page[page_size * 576 + 5 * 8 :][:7].contiguous()
    assert torch.equal(scales[0, 0], exponents.view(torch.float8_e8m0fnu).float())
