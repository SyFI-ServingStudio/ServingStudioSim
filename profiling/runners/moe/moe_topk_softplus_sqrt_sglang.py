"""SGLang's fused router selection with sqrt-softplus scores (``moe_topk_softplus_sqrt``,
backend ``sglang_auto``).

The call is ``moe_fused_gate`` (``kernels/ops/moe/moe_fused_gate.py``) with the arguments of
``biased_topk_jit_kernel_impl`` (``srt/layers/moe/topk.py``) for a model that scores with
``sqrtsoftplus``: fp32 logits and bias, renormalized weights times the routed scale, and the
packed ids that FlashInfer's MXFP4 MoE takes. SGLang picks the kernel inside: from 128 to 512
experts in steps of 32 and up to 32 choices it is one warp per token (``moe_route_warp``),
elsewhere the Triton router.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import expect_equal, generator, positive_ints, profile_call

_BACKEND = "moe_topk_softplus_sqrt:sglang_auto"
_ROUTED_SCALE = 1.5


def profile_moe_topk_softplus_sqrt_sglang(
    selection_mode: str,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    hash_vocab_size: int,
    logits_dtype: DType | str,
) -> ComputeMetrics:
    positive_ints(_BACKEND, num_tokens=num_tokens, num_experts=num_experts, top_k=top_k)
    if top_k > num_experts:
        raise ValueError(f"{_BACKEND}: top_k must not exceed num_experts")
    if selection_mode != "learned":
        raise ProfilerNotImplemented(
            f"{_BACKEND} selects by learned scores, not {selection_mode!r}"
        )
    if hash_vocab_size != 0:
        raise ValueError(f"{_BACKEND}: learned selection requires hash_vocab_size=0")
    if DType.from_value(logits_dtype) is not DType.FP32:
        raise ProfilerNotImplemented(f"{_BACKEND} takes fp32 logits, not {logits_dtype}")

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

        logits = torch.randn(num_tokens, num_experts, device="cuda", generator=generator(torch))
        bias = torch.linspace(-0.125, 0.125, num_experts, device="cuda")
        packed = torch.empty(num_tokens, top_k, dtype=torch.int32, device="cuda")

        def call() -> Any:
            return moe_fused_gate(
                logits,
                bias,
                topk=top_k,
                scoring_func="sqrtsoftplus",
                num_fused_shared_experts=0,
                renormalize=True,
                routed_scaling_factor=_ROUTED_SCALE,
                apply_routed_scaling_factor_on_output=True,
                packed_out=packed,
                sqrtsoftplus_log1p=True,
            )

        weights, ids = call()
        scores = torch.nn.functional.softplus(logits).sqrt()
        ranked = scores + bias
        # Two experts can tie for the last place: compare what was picked by its rank value.
        picked = ranked.gather(1, ids.long()).sort(1).values
        best = ranked.topk(top_k, dim=1).values.sort(1).values
        chosen = scores.gather(1, ids.long())
        want = chosen / chosen.sum(1, keepdim=True) * _ROUTED_SCALE
        if not torch.allclose(picked, best, atol=1e-5, rtol=0) or not torch.allclose(
            weights, want, atol=1e-5, rtol=1e-4
        ):
            raise KernelLaunchFailed(
                f"{_BACKEND}: the experts or weights differ from the reference"
            )
        if bool((ids.long().sort(1).values.diff(dim=1) == 0).any()):
            raise KernelLaunchFailed(f"{_BACKEND}: a token was sent to one expert twice")
        expect_equal(_BACKEND, "the packed ids", packed >> 16, ids)
        return call, 4 * (num_tokens * num_experts + 3 * num_tokens * top_k + num_experts)

    return profile_call(_BACKEND, prepare)


__all__ = ["profile_moe_topk_softplus_sqrt_sglang"]
