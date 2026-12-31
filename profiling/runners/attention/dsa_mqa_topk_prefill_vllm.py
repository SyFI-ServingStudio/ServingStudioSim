"""Profile the fused prefill indexer score and top-k of vLLM's nightly (c314ea5e).

The timed call is the engine's: the two launches that turn the cached key scales into fp32,
the fill of the kernel's block counter, and the fused kernel.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from profiling.db.args import DType
from profiling.profilers.copies import COUNT_COPIES
from profiling.runners.attention.dsa_mqa_logits_prefill import _build_operands, ue8m0_x4
from profiling.runners.attention.mla_token_ops_vllm import measure
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics


def visible_keys(num_queries: int, num_keys: int) -> int:
    """Keys seen by all rows together: the last row sees every key, each row before one fewer."""
    return num_queries * num_keys - num_queries * (num_queries - 1) // 2


def check_selection(torch: Any, operands: Any, selected: Any, rows: list[int]) -> None:
    """Compare the scores of the selected keys with the exact fp32 top-k of ``rows``."""
    top_k = selected.shape[1]
    keys = operands.k.float().T
    for row in rows:
        end = int(operands.k_end[row])
        dots = (operands.q[row].float() @ keys[:, :end]).relu()
        scores = (operands.weights[row] @ dots) * operands.k_scale[:end]
        ids = selected[row][selected[row] >= 0].long()
        expected = min(top_k, end)
        if len(ids) != expected or len(ids.unique()) != expected or int(ids.max()) >= end:
            raise KernelLaunchFailed(f"row {row} did not select {expected} visible keys")
        torch.testing.assert_close(
            scores[ids].sort(descending=True).values,
            scores.topk(expected).values,
            rtol=2e-4,
            atol=1e-4,
        )


def profile_dsa_mqa_topk_prefill(
    num_queries: int, num_keys: int, num_heads: int, head_dim: int, top_k: int, dtype: DType | str
) -> ComputeMetrics:
    name = "dsa_mqa_topk_prefill:vllm_cuda"
    if not 1 <= num_queries <= num_keys <= 1 << 20:
        raise ProfilerNotImplemented(f"{name} needs 1 <= num_queries <= num_keys <= 2^20")
    if (num_heads, head_dim) != (32, 128) or top_k not in (512, 1024, 2048):
        raise ProfilerNotImplemented(f"{name} takes 32 heads of 128 and top_k 512, 1024 or 2048")
    if DType.from_value(dtype) is not DType.FP8_E4M3:
        raise ProfilerNotImplemented(f"{name} takes fp8_e4m3 queries and keys")

    def build(torch: Any) -> Callable[[], Any]:
        from vllm.model_executor.kernels.attention.dsa import fused_mqa_topk as fused

        operands = _build_operands(
            torch,
            num_queries=num_queries,
            num_keys=num_keys,
            num_heads=num_heads,
            head_dim=head_dim,
            device="cuda",
        )
        cached_scales = ue8m0_x4(torch, operands.k_scale)[:, None].view(torch.uint8)
        selected = torch.empty((num_queries, top_k), dtype=torch.int32, device="cuda")

        def launch() -> None:
            fused.fused_mqa_topk_prefill(
                operands.q,
                operands.k,
                fused.fused_mqa_topk_key_scales(cached_scales),
                operands.weights,
                operands.k_start,
                operands.k_end,
                selected,
            )

        launch()
        rows = sorted({0, num_queries // 2, num_queries - 1})
        check_selection(torch, operands, selected, rows)
        return launch

    query_bytes = num_heads * head_dim + 4 * num_heads + 8 + 4 * top_k
    return measure(
        name,
        build,
        num_queries * query_bytes + num_keys * (head_dim + 4),
        flops=2 * num_heads * head_dim * visible_keys(num_queries, num_keys),
        copies=COUNT_COPIES,
    )
