"""CPU tests for the FlashInfer QSA prefill runner's output guard."""

from __future__ import annotations

import pytest
import torch

from profiling.runners.attention.sparse_gqa_paged_attention_flashinfer_ts import (
    _check_output,
)

_ROWS = [0, 4, 8]


def _case(scale: float = 1.0):
    expected = torch.randn(3, 4, 16, generator=torch.Generator().manual_seed(0)) * scale
    out = torch.randn(9, 4, 16, generator=torch.Generator().manual_seed(1))
    out[_ROWS] = expected.bfloat16().float()
    return out.bfloat16(), expected.bfloat16()


@pytest.mark.parametrize("is_fp8", [True, False])
def test_accepts_matching_output(is_fp8):
    out, expected = _case()
    _check_output(torch, out, expected, _ROWS, is_fp8)


@pytest.mark.parametrize("is_fp8", [True, False])
def test_rejects_all_zero_output_even_when_reference_is_tiny(is_fp8):
    # max|expected| is far below atol, so assert_close alone would pass a no-op.
    out, expected = _case(scale=1e-3)
    out.zero_()
    with pytest.raises(AssertionError, match="all zero"):
        _check_output(torch, out, expected, _ROWS, is_fp8)


def test_rejects_one_dead_route_among_live_rows():
    out, expected = _case()
    out[0:8] = 0
    with pytest.raises(AssertionError, match="all zero"):
        _check_output(torch, out, expected, _ROWS, True)


def test_relative_bound_catches_small_reference_error():
    out, expected = _case(scale=1e-3)
    out[_ROWS] = (expected * 1.2).bfloat16()  # 20% off, inside atol
    with pytest.raises(AssertionError, match="relative error"):
        _check_output(torch, out, expected, _ROWS, True)


def test_rejects_zero_reference():
    out, expected = _case()
    with pytest.raises(AssertionError, match="reference"):
        _check_output(torch, out, torch.zeros_like(expected), _ROWS, True)
