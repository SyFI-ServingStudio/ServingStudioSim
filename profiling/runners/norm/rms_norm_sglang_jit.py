"""SGLang's own RMSNorm, compiled for its row width (``rms_norm``, backend ``sglang_jit``).

``sglang.kernels.ops.layernorm.norm.rmsnorm``: what ``RMSNorm.forward_cuda``
(``srt/layers/layernorm.py``) calls on SM10x without a residual. It switches between two
compiled schedules by row count.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import (
    expect_close,
    generator,
    positive_ints,
    profile_call,
    rms_normalize,
)

_BACKEND = "rms_norm:sglang_jit"
_EPS = 1e-6


def profile_rms_norm_sglang_jit(m: int, hidden: int, dtype: DType | str) -> ComputeMetrics:
    positive_ints(_BACKEND, m=m, hidden=hidden)
    if DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{_BACKEND} normalizes bf16 rows, not {dtype}")

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.layernorm.norm import rmsnorm

        g = generator(torch)
        rows = torch.randn(m, hidden, device="cuda", generator=g).bfloat16()
        weight = (torch.rand(hidden, device="cuda", generator=g) + 0.5).bfloat16()
        out = torch.empty_like(rows)

        def call() -> None:
            rmsnorm(rows, weight, out, _EPS)

        call()
        sample = torch.linspace(0, m - 1, min(m, 4096), device="cuda").long()
        want = rms_normalize(torch, rows[sample], weight, _EPS)
        expect_close(_BACKEND, "the output", out[sample], want)
        return call, 2 * (2 * m * hidden + hidden)

    return profile_call(_BACKEND, prepare)


__all__ = ["profile_rms_norm_sglang_jit"]
