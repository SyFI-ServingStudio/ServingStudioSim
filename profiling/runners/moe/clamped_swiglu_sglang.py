"""SGLang's clamped SwiGLU (``clamped_swiglu``, backend ``sglang_jit``).

``silu_and_mul_clamp(gate_up, out, limit)`` (``kernels/ops/activation/silu_and_mul_clamp.py``),
the activation of an unfused MLP with a SwiGLU limit in ``srt/models/deepseek_v2.py``.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.moe.clamped_swiglu_reference import CLAMP_LIMIT, clamped_swiglu_reference
from profiling.runners.sglang_call import expect_close, generator, positive_ints, profile_call

_BACKEND = "clamped_swiglu:sglang_jit"


def profile_clamped_swiglu_sglang_jit(
    num_rows: int, hidden_dim: int, dtype: DType | str
) -> ComputeMetrics:
    positive_ints(_BACKEND, num_rows=num_rows, hidden_dim=hidden_dim)
    if DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{_BACKEND} takes bf16 rows, not {dtype}")

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp

        # Three standard deviations of 5 reach past the limit.
        rows = torch.randn(num_rows, 2 * hidden_dim, device="cuda", generator=generator(torch))
        rows = (rows * 5).bfloat16()
        out = torch.empty(num_rows, hidden_dim, dtype=rows.dtype, device="cuda")

        def call() -> None:
            silu_and_mul_clamp(rows, out, CLAMP_LIMIT)

        call()
        expect_close(_BACKEND, "the product", out, clamped_swiglu_reference(torch, rows))
        return call, 6 * num_rows * hidden_dim

    return profile_call(_BACKEND, prepare)


__all__ = ["profile_clamped_swiglu_sglang_jit"]
