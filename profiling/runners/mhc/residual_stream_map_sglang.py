"""One row to every residual stream, and the mean back (``residual_stream_map``).

- ``sglang_triton``: ``hc_broadcast`` and ``mhc_stream_mean`` (``kernels/ops/layernorm/mhc.py``).
- ``torch_sglang``: ``x.unsqueeze(1).repeat(1, n, 1)``, how ``srt/models/deepseek_v4_dspark.py``
  (``_expand_hc``) opens the streams of a draft model.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import (
    expect_close,
    expect_equal,
    generator,
    positive_ints,
    profile_call,
)

OPERATIONS = ("broadcast", "mean")


def _validate(
    backend: str, num_tokens: int, operation: str, hidden_size: int, num_streams: int, dtype: Any
) -> None:
    positive_ints(backend, num_tokens=num_tokens, hidden_size=hidden_size, num_streams=num_streams)
    if operation not in OPERATIONS:
        raise ValueError(f"{backend}: operation must be one of {OPERATIONS}, got {operation!r}")
    if DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{backend} maps bf16 rows, not {dtype}")


def profile_residual_stream_map_sglang_triton(
    num_tokens: int, operation: str, hidden_size: int, num_streams: int, dtype: DType | str
) -> ComputeMetrics:
    backend = "residual_stream_map:sglang_triton"
    _validate(backend, num_tokens, operation, hidden_size, num_streams, dtype)
    if operation == "mean" and (num_streams != 4 or hidden_size % 1024):
        # mhc_stream_mean hands every other shape to torch.mean.
        raise ProfilerNotImplemented(
            f"{backend}: the mean is a kernel for 4 streams of whole 1,024s"
        )

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.layernorm.mhc import hc_broadcast, mhc_stream_mean

        g = generator(torch)
        if operation == "broadcast":
            x = torch.randn(num_tokens, hidden_size, device="cuda", generator=g).bfloat16()

            def call() -> Any:
                return hc_broadcast(x, num_streams)

            expect_equal(backend, "the streams", call(), x.unsqueeze(1).expand(-1, num_streams, -1))
        else:
            x = torch.randn(
                num_tokens, num_streams, hidden_size, device="cuda", generator=g
            ).bfloat16()
            out = torch.empty(num_tokens, hidden_size, dtype=x.dtype, device="cuda")

            def call() -> Any:
                return mhc_stream_mean(x, out=out)

            expect_close(backend, "the mean", call(), x.float().mean(1))
        return call, 2 * num_tokens * (num_streams + 1) * hidden_size

    return profile_call(backend, prepare)


def profile_residual_stream_map_torch(
    num_tokens: int, operation: str, hidden_size: int, num_streams: int, dtype: DType | str
) -> ComputeMetrics:
    backend = "residual_stream_map:torch_sglang"
    _validate(backend, num_tokens, operation, hidden_size, num_streams, dtype)
    if operation != "broadcast":
        raise ProfilerNotImplemented(f"{backend}: SGLang takes no stream mean in eager torch")

    def prepare(torch: Any) -> tuple[Any, float]:
        x = torch.randn(
            num_tokens, hidden_size, device="cuda", generator=generator(torch)
        ).bfloat16()

        def call() -> Any:
            return x.unsqueeze(1).repeat(1, num_streams, 1)

        expect_equal(backend, "the streams", call(), x.unsqueeze(1).expand(-1, num_streams, -1))
        return call, 2 * num_tokens * (num_streams + 1) * hidden_size

    return profile_call(backend, prepare)


__all__ = ["profile_residual_stream_map_sglang_triton", "profile_residual_stream_map_torch"]
