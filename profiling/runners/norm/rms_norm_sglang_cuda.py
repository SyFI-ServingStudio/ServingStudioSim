"""SGLang's prebuilt RMSNorm (``rms_norm``, backend ``sglang_cuda``).

``sgl_kernel.rmsnorm``, FlashInfer's kernel built into SGLang's library: what ``RMSNorm.forward``
(``srt/layers/layernorm.py``) calls without a residual, except on SM10x, where it compiles its own.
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

_BACKEND = "rms_norm:sglang_cuda"
_EPS = 1e-6


def profile_rms_norm_sglang_cuda(m: int, hidden: int, dtype: DType | str) -> ComputeMetrics:
    positive_ints(_BACKEND, m=m, hidden=hidden)
    if DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{_BACKEND} normalizes bf16 rows, not {dtype}")

    def prepare(torch: Any) -> tuple[Any, float]:
        from sgl_kernel import rmsnorm

        g = generator(torch)
        rows = torch.randn(m, hidden, device="cuda", generator=g).bfloat16()
        weight = (torch.rand(hidden, device="cuda", generator=g) + 0.5).bfloat16()

        def call() -> Any:
            return rmsnorm(rows, weight, _EPS)

        # Rows from the first to the last: a 32-bit element index goes wrong in the late ones.
        sample = torch.linspace(0, m - 1, min(m, 4096), device="cuda").long()
        want = rms_normalize(torch, rows[sample], weight, _EPS)
        expect_close(_BACKEND, "the output", call()[sample], want)
        return call, 2 * (2 * m * hidden + hidden)

    return profile_call(_BACKEND, prepare)


__all__ = ["profile_rms_norm_sglang_cuda"]
