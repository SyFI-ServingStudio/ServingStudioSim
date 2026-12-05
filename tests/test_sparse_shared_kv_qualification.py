"""Numerical contract for paged MSA2 attention and native GPU regressions."""

import pytest
import torch

from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_oracle import (
    ATOL,
    HEAD_RTOL,
    RTOL,
    Reference,
    check_output,
    evaluate,
    reference_rows,
)


def test_cancellation_and_conditioned_head():
    a = make_inputs(2, 32, 16, 256, 192, 16, 2, 2, device="cpu")
    q, kv, ids, _, _, pos, _ = a
    q.zero_()
    q[:, :, 0].fill_(0.5)
    kv.zero_()
    kv[::2, 0].fill_(2**-9)
    kv[::2, 64:].fill_(1)
    kv[1::2, 64:].fill_(-1)
    ids[:] = torch.tensor([0, 1])
    pos[:] = torch.tensor([31, 0])
    r = reference_rows(a, 16)
    assert torch.allclose(r.exact[0], torch.full_like(r.exact[0], 2**-15), rtol=0.002)
    assert torch.equal(r.magnitude, torch.ones_like(r.magnitude))
    assert torch.equal(r.fp8[0], torch.zeros_like(r.fp8[0]))
    stats = check_output(r.fp8, r)
    assert stats["eligible"] == 16
    assert stats["max_abs_s"] == pytest.approx(2**-15, rel=0.002)
    with pytest.raises(AssertionError):
        check_output(torch.zeros_like(r.exact), r)


@pytest.mark.parametrize("fault", ["drop-page", "physical-page", "request", "padding", "causal"])
def test_corrupted_attention_call_fails(fault):
    a = make_inputs(2, 48, 16, 256, 192, 16, 3, 1, device="cpu")
    q, kv, ids, tables, req, pos, out = a
    q.zero_()
    for page, values in enumerate([1, 7, -4, 96, -10, 32]):
        kv[16 * page : 16 * (page + 1)].fill_(values)
    tables[:] = torch.tensor([[2, 1, 0], [4, 5, 3]])
    ids[:] = torch.tensor([[0, 1, -1], [1, -1, 0]])
    pos[:] = torch.tensor([16, 47])
    ref = reference_rows(a, 16)
    # Deliberately broken attention call. Apply the fault only to the tested
    # path and compute its output independently of the saved good selection.
    if fault == "drop-page":
        ids[0, 0] = -1
    elif fault == "physical-page":
        tables[0, 0] = 3
    elif fault == "request":
        req[0] = 1
    elif fault == "padding":
        ids[1, 1] = 2
    else:
        pos[0] = 31
    out.copy_(reference_rows(a, 16).exact)
    assert evaluate(out, ref)["primary_fail"] > 0
    with pytest.raises(AssertionError, match="primary_fail"):
        check_output(out, ref)


def test_distinct_gates_and_zero_scale():
    s = torch.ones((1, 2, 2))
    r = Reference(s, s, s)
    delta = (HEAD_RTOL + RTOL) / 2
    with pytest.raises(AssertionError, match="'primary_fail': 0, 'secondary_fail': 2"):
        check_output(s * (1 + delta), r)
    r = Reference(s * 0, s * 0, s * 0)
    for invalid in (torch.nan, torch.inf, 1e-38):
        with pytest.raises(AssertionError):
            check_output(torch.full_like(s, invalid), r)


def test_zeroed_random_head_below_secondary_cutoff():
    s = torch.ones((1, 2, 8))
    expected = s * 0.025
    ref = Reference(expected, s, expected)
    with pytest.raises(AssertionError, match="'zeroed_heads': 2"):
        check_output(torch.zeros_like(s), ref, require_signal=True)


def test_absolute_allowance_for_subnormal_weights():
    magnitude = torch.full((1, 1, 8), 0.001)
    zero = torch.zeros_like(magnitude)
    ref = Reference(zero, magnitude, zero)
    check_output(torch.full_like(zero, ATOL / 2), ref)
    with pytest.raises(AssertionError, match="'primary_fail': 8"):
        check_output(torch.full_like(zero, 2 * ATOL), ref)


@pytest.mark.gpu
def test_native_kernel_dropping_a_selected_page_fails():
    from profiling.runners.attention.sparse_shared_kv_triton import make_launch

    a = make_inputs(1, 2048, 16, 256, 192, 16, 128, 1)
    q, kv, blocks, table, _, pos, out = a
    q.zero_()
    kv.fill_(1)
    table[0, :2] = torch.tensor([0, 1], device=q.device)
    kv[16:32].fill_(7)
    blocks.fill_(-1)
    blocks[0, :2] = torch.tensor([0, 1], device=q.device)
    pos.fill_(31)
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        expected = reference_rows(a, 16)
    finally:
        torch.set_float32_matmul_precision(precision)
    launch = make_launch(a, 16)
    launch()
    check_output(out, expected)

    # Reproduce a kernel that consumes one fewer selected page than requested.
    # The saved contract still selects both pages with equal probability.
    blocks[0, 1] = -1
    launch()
    assert torch.equal(out, torch.ones_like(out))
    assert evaluate(out, expected)["primary_fail"] == 16 * 192
    with pytest.raises(AssertionError):
        check_output(out, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("split_tail", [False, True])
def test_persistent_output_bank_reuse(split_tail):
    from profiling.runners.attention.sparse_shared_kv_cute_decode import make_launch

    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("The persistent TMEM kernel requires SM100-class hardware")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows = 4 * sms + (3 if split_tail else sms // 2)
    q, kv, blocks, table, req, pos, _ = make_inputs(rows, 257, 128, 256, 192, 16, 9, 9)
    guarded = torch.full((rows + 2, 128, 192), -17, dtype=torch.bfloat16, device=q.device)
    out = guarded[1:-1]
    args = q, kv, blocks, table, req, pos, out
    launch = make_launch(args, 16)
    launch()
    with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
        launch()

    # Neighbouring CTAs finish different row counts. On each replay rotate
    # the empty rows across CTA waves and change every physical translation.
    for offset in (0, 1, 3):
        blocks.fill_(0)
        blocks[offset::5] = -1
        table.copy_(table.roll(1, dims=1))
        out.fill_(float("nan"))
        graph.replay()
        check_output(out, reference_rows(args, 16))
        assert (guarded[0] == -17).all() and (guarded[-1] == -17).all()
