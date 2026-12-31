"""Profile the per-head multiplies of vLLM's nightly (c314ea5e) on contiguous head weights.

The activation ``[m, heads, k]`` and the output ``[m, heads * n]`` are token-major, as
``GlmLoopAttention._project_values`` holds them; the weight is ``[heads, k, n]``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from profiling.db.args import DType
from profiling.profilers.copies import COUNT_COPIES
from profiling.runners.attention.mla_token_ops_vllm import bf16_rows, measure
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics


def _profile(
    name: str,
    launch: Callable[[Any, Any, Any, Any], Callable[[], Any]],
    sizes: tuple[int, int, int, int],
    dtype: DType | str,
) -> ComputeMetrics:
    heads, m, n, k = sizes
    if min(sizes) < 1 or DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{name} takes bf16 and positive sizes")

    def build(torch: Any) -> Callable[[], Any]:
        x, w = bf16_rows(torch, 0, m, heads, k), bf16_rows(torch, 1, heads, k, n)
        out = torch.empty((m, heads * n), dtype=torch.bfloat16, device="cuda").view(m, heads, n)
        run = launch(torch, x, w, out)
        run()
        rows = slice(0, min(m, 16))
        want = torch.einsum("thk,hkn->thn", x[rows].float(), w.float())
        torch.testing.assert_close(out[rows].float(), want, rtol=2e-2, atol=2e-1)
        return run

    elements = heads * (m * k + k * n + m * n)
    # At some shapes cuBLASLt fills a workspace first.
    return measure(name, build, 2 * elements, flops=2 * heads * m * n * k, copies=COUNT_COPIES)


def profile_torch_bmm_head_weights(
    num_batches: int, m: int, n: int, k: int, dtype: DType | str
) -> ComputeMetrics:
    def launch(torch: Any, x: Any, w: Any, out: Any) -> Callable[[], Any]:
        return lambda: torch.bmm(x.transpose(0, 1), w, out=out.transpose(0, 1))

    return _profile("batched_gemm:torch_bmm_head_weights", launch, (num_batches, m, n, k), dtype)


def profile_vllm_cutedsl_head_gemv(
    num_batches: int, m: int, n: int, k: int, dtype: DType | str
) -> ComputeMetrics:
    name = "batched_gemm:vllm_cutedsl_head_gemv"

    def launch(torch: Any, x: Any, w: Any, out: Any) -> Callable[[], Any]:
        from vllm.models.glm_loop.nvidia.ops import gemv

        if not gemv.head_matmul_supported(x, w):
            raise ProfilerNotImplemented(
                f"{name} does not take {tuple(x.shape)} x {tuple(w.shape)}"
            )
        return lambda: gemv.head_matmul(x, w, out)

    return _profile(name, launch, (num_batches, m, n, k), dtype)
