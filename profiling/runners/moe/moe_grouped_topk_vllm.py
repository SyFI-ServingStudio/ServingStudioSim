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


def check_selection(torch: Any, name: str, logits: Any, bias: Any, weights: Any, ids: Any) -> None:
    """Raise unless ``ids`` are ``top_k`` distinct best experts of each row, with their weights.

    Two experts can tie for the last place, and either is right, so this compares
    the selected scores and not the IDs.
    """
    scores = logits.sigmoid()
    ranked = scores + bias
    top_k = ids.shape[1]
    ordered = ids.sort(dim=-1).values
    if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
        raise KernelLaunchFailed(f"{name} selected an expert twice for one token")
    chosen = ranked.gather(1, ids).sort(dim=-1, descending=True).values
    if not torch.allclose(chosen, ranked.topk(top_k, dim=-1).values, rtol=0.0, atol=1e-6):
        raise KernelLaunchFailed(f"{name} selected experts below the best {top_k}")
    want = scores.gather(1, ids)
    want = want / want.sum(dim=-1, keepdim=True) * _SCALE
    torch.testing.assert_close(weights, want, rtol=1e-4, atol=1e-5)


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
        check_selection(torch, name, logits, bias, weights, ids.long())
        return launch

    num_bytes = 4 * (num_tokens * (num_experts + 2 * top_k) + num_experts) + num_tokens
    return measure(name, build, num_bytes)
