"""Profile the fused hyper-connection projections of vLLM v0.36.0 on SM100.

``GatedResidual`` (``models/qwen4_exp/nvidia/hyperconnection.py``) runs each of its
two projections as one launch, and picks between a CuTe-DSL kernel for few rows and
a tcgen05 C++ op by the row count. The runner calls the same public functions with
the same rule: ``SM100_DOWN_MIN_M`` for the down projection, 32 rows for the up
projection. Inputs are seeded bf16 tensors in the production layout, and each call
is checked against ``hc_reference`` before timing.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.mhc import hc_reference as ref
from profiling.runners.mhc.hc_vllm_triton import _BF16, _TOL, _measure, _validate

# The merged down projection's weight is padded to a multiple of this many rows.
_WEIGHT_ROWS_ALIGN = 16
# ``GatedResidual._up_gate_mix`` on SM100: the most rows of the CuTe kernel.
_UP_CUTE_MAX_ROWS = 32


def _check(backend: str, hidden_dtype: DType | str, low_rank: int, **dims: int) -> None:
    _validate(backend, hidden_dtype, low_rank=low_rank, **dims)
    if dims["hc_mult"] != 4:
        raise ProfilerNotImplemented(f"{backend} supports four residual streams")


def _require(supported: bool, backend: str) -> None:
    if not supported:
        raise ProfilerNotImplemented(f"{backend} has no SM100 kernel for this shape")


def profile_hc_down_silu_vllm_auto(
    num_tokens: int, hidden_size: int, hc_mult: int, low_rank: int, hidden_dtype: DType | str
) -> ComputeMetrics:
    """``GatedResidual._down_and_inject`` of a module that has a sublayer after it."""
    backend = "hc_down_silu:vllm_auto"
    _check(
        backend,
        hidden_dtype,
        low_rank,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
    )
    width, columns = hc_mult * hidden_size, low_rank + hc_mult

    def build(torch: Any, hc_ops: Any, randn: Callable[..., Any]) -> Callable[[], Any]:
        from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import hc_down_silu

        rows = -(-columns // _WEIGHT_ROWS_ALIGN) * _WEIGHT_ROWS_ALIGN
        x, weight = randn(num_tokens, width), randn(rows, width, scale=0.01)
        weight[columns:] = 0
        _require(hc_ops.hc_down_silu_sm100_supported(weight, low_rank, hc_mult), backend)

        def launch() -> Any:
            if num_tokens >= hc_ops.SM100_DOWN_MIN_M[hidden_size, low_rank]:
                return hc_ops.hc_down_silu_sm100(x, weight)
            return hc_down_silu(x, weight, low_rank, hc_mult)

        expected = ref.hc_down_silu_reference(torch, x, weight, low_rank, hc_mult)
        for actual_part, expected_part in zip(launch(), expected, strict=True):
            torch.testing.assert_close(actual_part, expected_part, **_TOL)
        return launch

    return _measure(backend, build, _BF16 * ((width + columns) * num_tokens + columns * width))


def profile_hc_up_gate_mix_vllm_auto(
    num_tokens: int, hidden_size: int, hc_mult: int, low_rank: int, hidden_dtype: DType | str
) -> ComputeMetrics:
    """``GatedResidual._up_gate_mix``."""
    backend = "hc_up_gate_mix:vllm_auto"
    _check(
        backend,
        hidden_dtype,
        low_rank,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
    )
    width = hc_mult * hidden_size

    def build(torch: Any, hc_ops: Any, randn: Callable[..., Any]) -> Callable[[], Any]:
        from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import (
            hc_up_gate_mix_small_m,
        )

        low, x = randn(num_tokens, low_rank), randn(num_tokens, width)
        weight = randn(width, low_rank, scale=0.05)
        _require(hc_ops.hc_up_gate_mix_tcgen05_supported(weight, hc_mult), backend)
        few_rows = num_tokens <= _UP_CUTE_MAX_ROWS
        kernel = hc_up_gate_mix_small_m if few_rows else hc_ops.hc_up_gate_mix_tcgen05
        torch.testing.assert_close(
            kernel(low, x, weight),
            ref.hc_up_gate_mix_reference(torch, low, x, weight, hc_mult),
            **_TOL,
        )
        return lambda: kernel(low, x, weight)

    logical = (low_rank + width + hidden_size) * num_tokens + low_rank * width
    return _measure(backend, build, _BF16 * logical)


__all__ = ["profile_hc_down_silu_vllm_auto", "profile_hc_up_gate_mix_vllm_auto"]
