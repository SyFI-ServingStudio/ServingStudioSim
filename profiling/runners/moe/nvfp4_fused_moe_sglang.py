"""SGLang's whole NVFP4 expert call (``nvfp4_fused_moe:flashinfer_trtllm_sm100_sglang``).

``fused_experts_none_to_flashinfer_trtllm_fp4`` (``srt/layers/moe/moe_runner/flashinfer_trtllm.py``)
with the top-k left to the kernel: FlashInfer's ``trtllm_fp4_block_scale_moe`` from FP32 router
logits and bias to the combined BF16 output, with the SwiGLU inputs clamped.

Tactics follow SGLang's own rule (``srt/model_executor/runner/flashinfer_autotune.py``). Before it
serves, one dummy forward of its largest decode batch tunes every FlashInfer token bucket up to
that batch. A longer call, a prefill chunk, finds no tuned bucket and runs FlashInfer's default.
"""

from __future__ import annotations

import functools
import random
from typing import Any

from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.autotune_cache import tactic_cache_dir
from profiling.runners.cuda_graph import capture_graph
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.moe.exact_topk import exact_topk_ids
from profiling.runners.moe.nvfp4_fused_moe import (
    ROUTING_METHODS,
    SGLANG_PDL_MAX_TOKENS,
    _load_sglang_runtime,
    _logical_bytes,
    _prepared_weights,
    _PreparedExperts,
    _quantized_hidden,
    _validate_args,
    forced_routing,
)
from profiling.runners.nvfp4_reference import decode, round_to_nvfp4
from profiling.runners.sglang_call import expect_close

_BACKEND = "nvfp4_fused_moe:flashinfer_trtllm_sm100_sglang"
#: Rows of the dummy forward: 128 running requests of 8 speculative rows each. Calls up to this
#: length run tuned tactics.
TUNED_TOKENS = 1024
#: The model's ``swiglu_limit``. It bounds both halves of GEMM1's output.
SWIGLU_LIMIT = 10.0
_CHECKED_TOKENS = 16
# The call rounds to FP4 once more between its GEMMs, where a tie may fall either way.
_TOLERANCE = 2e-2


def profile_nvfp4_fused_moe_sglang_sm100(**kwargs: Any) -> ComputeMetrics:
    args = _validate_args(**kwargs)
    if args["routing_method"] != "deepseek_v3" or args["gated_activation"] is not None:
        raise ProfilerNotImplemented(f"{_BACKEND} runs deepseek_v3 routing and SwiGLU only")
    num_tokens = args["num_tokens"]
    batches = _spread_over_experts(args["per_expert_batches"], args["num_local_experts"])
    ids = exact_topk_ids(num_tokens=num_tokens, top_k=args["top_k"], per_expert_batches=batches)
    try:
        from flashinfer import autotune_v2

        torch, quantize, _ = _load_sglang_runtime()
        experts, linear_weights = _experts(
            args["num_local_experts"], args["hidden_size"], args["intermediate_size"]
        )
        clamp = SWIGLU_LIMIT / experts.output1_gate_scale

        def launch_of(tokens: int, logits: Any, bias: Any) -> Any:
            codes, scales, _ = _quantized_hidden(
                torch, quantize, tokens, args["hidden_size"], experts.hidden_global_scale
            )
            out = torch.empty(tokens, args["hidden_size"], dtype=torch.bfloat16, device="cuda")
            launch = functools.partial(
                _launch, experts, args, clamp, codes, scales, logits, bias, out
            )
            return launch, codes, scales

        cache_root = tactic_cache_dir()
        store = None if cache_root is None else cache_root / "sglang-managed"
        with torch.inference_mode():
            if num_tokens <= TUNED_TOKENS:
                shape = (TUNED_TOKENS, args["num_experts"])
                generator = torch.Generator("cuda").manual_seed(0)
                logits = torch.randn(shape, device="cuda", generator=generator)
                warm_up, *_ = launch_of(TUNED_TOKENS, logits, torch.zeros_like(logits[0]))
                # The store stays attached afterwards, so the calls below find the tactics.
                with autotune_v2(mode="tune", cache_root=store):
                    warm_up()
            logits, bias = forced_routing(torch, ids, args)
            launch, codes, scales = launch_of(num_tokens, logits, bias)
            sample = torch.linspace(0, num_tokens - 1, min(num_tokens, _CHECKED_TOKENS)).long()
            want = [
                _reference(torch, codes[t], scales[t], logits[t], experts, linear_weights, args)
                for t in sample.tolist()
            ]
            got = launch()[sample.cuda()]
            expect_close(_BACKEND, "the output", got, torch.stack(want), _TOLERANCE)
            graph, _ = capture_graph(torch, launch)
            time_ms = Timer.cupti(graph.replay, captured_call=launch, warmup=3, interval_union=True)
            energy_j = Energy.perf(graph.replay, per_iter_time_ms=time_ms)
    except (KernelLaunchFailed, ProfilerNotImplemented):
        raise
    except Exception as exc:
        if exc.__class__.__name__ == "OutOfMemoryError":
            raise OOMError(f"{_BACKEND} ran out of memory") from exc
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    local_rows = sum(args["per_expert_batches"][: args["num_local_experts"]])
    flops = 2 * local_rows * 3 * args["hidden_size"] * args["intermediate_size"]
    return ComputeMetrics(
        time_ms=time_ms,
        tflops=flops / time_ms / 1e9,
        memory_bandwidth_gbps=_logical_bytes(args, do_finalize=True) / time_ms / 1e6,
        energy_j=energy_j,
    )


def _spread_over_experts(batches: tuple[int, ...], num_local: int) -> tuple[int, ...]:
    """The counts in a random order over the local experts.

    A cost cache asks for them busiest expert first. The GEMMs hand out tiles in expert order, so
    then the full tiles all come first: 5% to 7% slower at 500 to 1800 tokens than a real routing,
    whose busy experts lie anywhere.
    """
    local = list(batches[:num_local])
    random.Random(0).shuffle(local)
    return (*local, *batches[num_local:])


@functools.cache
def _experts(num_experts: int, hidden: int, intermediate: int) -> tuple[_PreparedExperts, Any]:
    """The experts as the kernel takes them, and the same codes and scales in row order."""
    torch, quantize, prepare = _load_sglang_runtime()
    linear_weights: list[Any] = []

    def keep_and_prepare(*weights: Any, **dims: Any) -> Any:
        linear_weights.extend(weights)
        return prepare(*weights, **dims)

    experts = _prepared_weights(
        torch,
        quantize,
        keep_and_prepare,
        stack="sglang",
        experts=num_experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
    )
    return experts, linear_weights


def _launch(
    experts: _PreparedExperts,
    args: dict[str, Any],
    clamp: Any,
    codes: Any,
    scales: Any,
    logits: Any,
    bias: Any,
    out: Any,
) -> Any:
    from flashinfer.fused_moe import trtllm_fp4_block_scale_moe

    num_tokens = codes.shape[0]
    return trtllm_fp4_block_scale_moe(
        routing_logits=logits,
        routing_bias=bias,
        hidden_states=codes,
        hidden_states_scale=scales,
        gemm1_weights=experts.w1,
        gemm1_weights_scale=experts.s1,
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=clamp,
        gemm2_weights=experts.w2,
        gemm2_weights_scale=experts.s2,
        gemm2_bias=None,
        output1_scale_scalar=experts.output1_scale,
        output1_scale_gate_scalar=experts.output1_gate_scale,
        output2_scale_scalar=experts.output2_scale,
        per_token_scale=None,
        num_experts=args["num_experts"],
        top_k=args["top_k"],
        n_group=args["n_group"],
        topk_group=args["topk_group"],
        intermediate_size=args["intermediate_size"],
        local_expert_offset=0,
        local_num_experts=args["num_local_experts"],
        routed_scaling_factor=_routed_scale(args),
        routing_method_type=ROUTING_METHODS["deepseek_v3"],
        do_finalize=True,
        tune_max_num_tokens=1 << (num_tokens - 1).bit_length(),
        enable_pdl=num_tokens <= SGLANG_PDL_MAX_TOKENS,
        output=out,
    )[0]


def _routed_scale(args: dict[str, Any]) -> float:
    return args["routed_scaling_numerator"] / args["routed_scaling_denominator"]


def _reference(
    torch: Any,
    codes: Any,
    scales: Any,
    logits: Any,
    experts: _PreparedExperts,
    linear_weights: Any,
    args: dict[str, Any],
) -> Any:
    """One token's output in FP32, from the same FP4 codes: the local experts' share of it."""
    scores, ids = logits.sigmoid().topk(args["top_k"])
    scores = scores / scores.sum() * _routed_scale(args)
    local = ids < args["num_local_experts"]
    scores, ids = scores[local], ids[local]
    w1, w2, s1, s2 = (weights[ids] for weights in linear_weights)
    gemm1 = decode(torch, w1, s1) @ decode(torch, codes, scales)
    up, gate = (gemm1 * experts.output1_gate_scale[ids, None]).chunk(2, dim=-1)
    gate = torch.nn.functional.silu(gate.clamp(max=SWIGLU_LIMIT))
    hidden = gate * up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    # GEMM1 writes its output in NVFP4 as well.
    ratio = experts.output1_scale[ids] / experts.output1_gate_scale[ids]
    hidden = round_to_nvfp4(torch, hidden * ratio[:, None])
    gemm2 = (decode(torch, w2, s2) @ hidden[..., None])[..., 0]
    return (scores * experts.output2_scale[ids]) @ gemm2


__all__ = ["profile_nvfp4_fused_moe_sglang_sm100"]
