"""Profile ``grouped_topk`` of vLLM's nightly (c314ea5e) as its sigmoid router calls it."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from profiling.db.args import DType
from profiling.runners.attention.mla_token_ops_vllm import measure
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_SCALE = 2.5
_SIGMOID = 1


def reference(torch: Any, logits: Any, bias: Any, top_k: int) -> tuple[Any, Any]:
    """Weights and expert IDs of each row, in ID order."""
    scores = logits.sigmoid()
    ids = (scores + bias).topk(top_k, dim=-1).indices.sort(dim=-1).values
    weights = scores.gather(1, ids)
    return weights / weights.sum(dim=-1, keepdim=True) * _SCALE, ids


def profile_moe_grouped_topk(
    num_tokens: int, num_experts: int, top_k: int, dtype: DType | str
) -> ComputeMetrics:
    name = "moe_grouped_topk:vllm_cuda"
    if min(num_tokens, num_experts) < 1 or not 1 <= top_k <= num_experts:
        raise ProfilerNotImplemented(f"{name} needs positive sizes and top_k <= num_experts")
    if DType.from_value(dtype) is not DType.FP32:
        raise ProfilerNotImplemented(f"{name} takes fp32 logits")

    def build(torch: Any) -> Callable[[], Any]:
        from vllm import _custom_ops as ops

        gen = torch.Generator(device="cuda").manual_seed(0)
        logits = torch.randn((num_tokens, num_experts), device="cuda", generator=gen)
        bias = torch.randn(num_experts, device="cuda", generator=gen) * 0.01
        padding = torch.zeros(num_tokens, dtype=torch.bool, device="cuda")

        def launch() -> Any:
            return ops.grouped_topk(logits, 1, 1, top_k, True, _SCALE, bias, _SIGMOID, padding)

        weights, ids = launch()
        ids, order = ids.long().sort(dim=-1)
        want_weights, want_ids = reference(torch, logits, bias, top_k)
        if not torch.equal(ids, want_ids):
            raise KernelLaunchFailed(f"{name} selected other experts than the reference")
        torch.testing.assert_close(weights.gather(1, order), want_weights, rtol=1e-4, atol=1e-5)
        return launch

    num_bytes = 4 * (num_tokens * (num_experts + 2 * top_k) + num_experts) + num_tokens
    return measure(name, build, num_bytes)
