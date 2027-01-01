"""MLA's two per-head multiplies as SGLang's model code calls them (``batched_gemm``).

``forward_absorb_core`` (python/sglang/srt/models/deepseek_common/attention_forward_methods/
forward_mla.py) calls ``torch.bmm`` on weights ``post_load_weights`` stores one contiguous
``[heads, n, k]`` tensor per half, read through a transposed view.

- ``sglang_mla_q_absorb``: the query is the first ``k`` of every head's ``k + 64`` values in the
  token-major query projection (the rest is its RoPE part), and the product is head-major.
- ``sglang_mla_v_up``: the attention output is token-major and has the padding heads of SGLang's
  sparse FlashMLA on SM10x (``dsa_backend.py``): room for 64 heads when the rank has at most 32,
  else for 128. The product is written token-major without them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import expect_close, generator, positive_ints, profile_call

_ROPE_DIM = 64
_SMALL_HEADS = 32
_MAX_HEADS = 128
_CHECK_ROWS = 256


def _profile(
    backend: str,
    launch: Callable[[Any, Any, Any], tuple[Callable[[], Any], Any, Any]],
    num_batches: int,
    m: int,
    n: int,
    k: int,
    dtype: DType | str,
) -> ComputeMetrics:
    positive_ints(backend, num_batches=num_batches, m=m, n=n, k=k)
    if DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{backend} multiplies bf16, not {dtype}")

    def prepare(torch: Any) -> tuple[Callable[[], Any], float]:
        def randn(*shape: int) -> Any:
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=g)

        g = generator(torch)
        weight = randn(num_batches, n, k).transpose(1, 2)
        call, x, out = launch(torch, randn, weight)
        rows = slice(0, min(m, _CHECK_ROWS))
        want = torch.bmm(x[rows].transpose(0, 1).float(), weight.float())
        expect_close(backend, "the product", out[:, rows], want)
        return call, 2 * num_batches * (m * k + k * n + m * n)

    return profile_call(backend, prepare)


def profile_sglang_mla_q_absorb(
    num_batches: int, m: int, n: int, k: int, dtype: DType | str
) -> ComputeMetrics:
    def launch(torch: Any, randn: Any, weight: Any) -> tuple[Callable[[], Any], Any, Any]:
        q_nope = randn(m, num_batches, k + _ROPE_DIM)[..., :k]

        def call() -> Any:
            return torch.bmm(q_nope.transpose(0, 1), weight)

        return call, q_nope, call()

    return _profile("batched_gemm:sglang_mla_q_absorb", launch, num_batches, m, n, k, dtype)


def profile_sglang_mla_v_up(
    num_batches: int, m: int, n: int, k: int, dtype: DType | str
) -> ComputeMetrics:
    name = "batched_gemm:sglang_mla_v_up"

    def launch(torch: Any, randn: Any, weight: Any) -> tuple[Callable[[], Any], Any, Any]:
        if num_batches > _MAX_HEADS:
            raise ProfilerNotImplemented(f"{name} takes at most {_MAX_HEADS} heads")
        padded = 64 if num_batches <= _SMALL_HEADS else _MAX_HEADS
        attn_output = randn(m, padded, k)[:, :num_batches]
        out = torch.empty(m, num_batches * n, device="cuda", dtype=torch.bfloat16)
        out = out.view(-1, num_batches, n).transpose(0, 1)

        def call() -> Any:
            return torch.bmm(attn_output.transpose(0, 1), weight, out=out)

        return call, attn_output, call()

    return _profile(name, launch, num_batches, m, n, k, dtype)


__all__ = ["profile_sglang_mla_q_absorb", "profile_sglang_mla_v_up"]
