"""Logits on their way to a greedy token (``biased_token_select``).

- ``sglang_triton``: the launches of ``MarkovSampleStep.triton``
  (``kernels/ops/speculative/dspark/markov_sample.py``). A rank adds the step's bias to its
  vocabulary shard and stores it (``_launch_partial(..., select=False)``); after the all-gather
  it stores the full width and picks each block's largest entry (``_launch_partial``), then the
  largest of the blocks (``_markov_sample_finish_kernel``). A row is one side of the gather:
  ``returns_argmax`` false is the launch before it, true the two after it.
- ``sglang_cast``: ``cast_to_float32_logits`` (``kernels/ops/activation/softcap.py``), the plain
  FP32 copy that ``srt/layers/logits_processor.py`` makes of the logits it keeps.

The engine passes ``has_sampled_rows=None`` when it keeps the step's logits, so the kernel has
the sampling branch and every row skips it at temperature 0.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import expect_equal, generator, positive_ints, profile_call


def _validate(
    backend: str,
    num_rows: int,
    width: int,
    has_bias: bool,
    returns_argmax: bool,
    dtypes: tuple[Any, Any],
) -> tuple[DType, DType]:
    positive_ints(backend, num_rows=num_rows, width=width)
    if type(has_bias) is not bool or type(returns_argmax) is not bool:
        raise ValueError(f"{backend}: has_bias and returns_argmax must be bools")
    source, stored = (DType.from_value(dtype) for dtype in dtypes)
    if stored is not DType.FP32 or source not in (DType.BF16, DType.FP32):
        raise ProfilerNotImplemented(f"{backend} stores fp32 from bf16 or fp32, not {dtypes}")
    return source, stored


def _logits(torch: Any, num_rows: int, width: int, dtype: DType) -> tuple[Any, Any]:
    """Random logits, and the one column of each row that is the largest."""
    g = generator(torch)
    logits = torch.randn(num_rows, width, device="cuda", generator=g).to(dtype.torch())
    best = torch.randint(width, (num_rows,), device="cuda", generator=g)
    logits[torch.arange(num_rows, device="cuda"), best] = 100.0
    return logits, best


def profile_biased_token_select_sglang_triton(
    num_rows: int,
    width: int,
    has_bias: bool,
    returns_argmax: bool,
    input_dtype: DType | str,
    store_dtype: DType | str,
) -> ComputeMetrics:
    backend = "biased_token_select:sglang_triton"
    dtypes = _validate(
        backend, num_rows, width, has_bias, returns_argmax, (input_dtype, store_dtype)
    )

    def prepare(torch: Any) -> tuple[Any, float]:
        import triton
        from sglang.kernels.ops.speculative.dspark.markov_sample import (
            _launch_partial,
            _markov_sample_finish_kernel,
        )

        logits, best = _logits(torch, num_rows, width, dtypes[0])
        bias = None
        if has_bias:
            g = torch.Generator(device="cuda").manual_seed(1)
            bias = torch.randn(num_rows, width, device="cuda", generator=g).to(logits.dtype)
        stored = torch.empty(num_rows, width, dtype=torch.float32, device="cuda")
        tokens = torch.empty(num_rows, dtype=torch.int64, device="cuda")
        temperatures = torch.zeros(num_rows, device="cuda")
        offset = torch.zeros(1, dtype=torch.int64, device="cuda")

        def call() -> None:
            blocks = _launch_partial(
                logits,
                bias,
                width=width,
                store=stored,
                temperatures=temperatures,
                key=0,
                offset=offset,
                step=0,
                step_dtype=torch.float32,
                has_sampled_rows=None,
                select=returns_argmax,
            )
            if returns_argmax:
                parts = blocks.shape[1] // 2
                _markov_sample_finish_kernel[(num_rows,)](
                    blocks, tokens, num_rows, parts, 1, triton.next_power_of_2(parts), num_warps=4
                )

        call()
        want = logits.float() if bias is None else logits.float() + bias.float()
        expect_equal(backend, "the stored logits", stored, want)
        if returns_argmax:
            expect_equal(backend, "the tokens", tokens, best)
        element = dtypes[0].size_bytes() * (2 if has_bias else 1) + 4
        return call, num_rows * width * element

    return profile_call(backend, prepare)


def profile_biased_token_select_sglang_cast(
    num_rows: int,
    width: int,
    has_bias: bool,
    returns_argmax: bool,
    input_dtype: DType | str,
    store_dtype: DType | str,
) -> ComputeMetrics:
    backend = "biased_token_select:sglang_cast"
    dtypes = _validate(
        backend, num_rows, width, has_bias, returns_argmax, (input_dtype, store_dtype)
    )
    if has_bias or returns_argmax or dtypes[0] is not DType.BF16:
        raise ProfilerNotImplemented(f"{backend} only copies bf16 logits to fp32")

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.activation.softcap import cast_to_float32_logits

        logits, _ = _logits(torch, num_rows, width, dtypes[0])
        stored = torch.empty(num_rows, width, dtype=torch.float32, device="cuda")

        def call() -> Any:
            return cast_to_float32_logits(logits, stored)

        call()
        expect_equal(backend, "the stored logits", stored, logits.float())
        return call, num_rows * width * 6

    return profile_call(backend, prepare)


__all__ = [
    "profile_biased_token_select_sglang_cast",
    "profile_biased_token_select_sglang_triton",
]
