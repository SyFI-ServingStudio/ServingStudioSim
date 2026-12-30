"""Whole production FlashInfer NVFP4 fused-MoE profiler for SM100."""

from __future__ import annotations

import contextlib
import sys
from dataclasses import dataclass
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners import tactic_labels, vllm_tactic_policy
from profiling.runners.autotune_cache import autotune_cached, vllm_served_tactic
from profiling.runners.cuda_graph import capture_graph
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.moe import gated_activation as gated_activation_mod
from profiling.runners.moe.exact_topk import exact_topk_ids
from profiling.runners.moe.routing_methods import (
    UNBIASED_ROUTING_METHODS,
    forced_routing_logits,
    validate_routing_groups,
)

WEIGHT_FORMAT = DType.NVFP4_E2M1
GROUP_SIZE = 16
# flashinfer.fused_moe.RoutingMethodType. MiniMax2 and DeepSeekV3 are sigmoid +
# correction-bias top-k with renormalized weights; DeepSeekV3 also applies the
# routed scale. Ungrouped DeepSeekV3 runs the same routingCustom kernel as
# MiniMax2 (trtllm_fused_moe_runner.cu, `DeepSeekV3 && nGroup <= 1`).
# RenormalizeNaive is softmax -> top-k -> renormalize with no bias and no
# groups: vLLM picks it for softmax scoring with renormalize
# (fused_moe/config.py:get_routing_method_type), e.g. Qwen3-Next's norm_topk_prob.
ROUTING_METHODS = {"minimax2": 7, "deepseek_v3": 2, "renormalize_naive": 4}
# Bytes per router logit and per correction-bias element that vLLM passes.
# MiniMax2 rows keep the BF16 router of their model. DeepSeekV3 rows are for a
# model with `moe_router_dtype: float32`: GateLinear emits FP32 logits
# (router_logits_dtype = gate.out_dtype) and e_score_correction_bias is an FP32
# parameter, both passed to the kernel unchanged. RenormalizeNaive rows are for
# a GateLinear without out_dtype, whose F.linear emits BF16 logits.
ROUTING_ELEMENT_BYTES = {"minimax2": 2, "deepseek_v3": 4, "renormalize_naive": 2}
# The SGLang deferred-finalize backend is only measured for MiniMax2.
SGLANG_ROUTING_METHODS = frozenset({"minimax2"})
_PREPARED_WEIGHT_CACHE: dict[tuple[str, int, int, int, int], _PreparedExperts] = {}
SGLANG_PDL_MAX_TOKENS = 8192
FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
# Synthetic expert weights: seeded so every worker process times the same bytes
# for a shape. The kernel's work does not depend on the values, but its power
# draw, and so its clock, does: all-zero weights (an uninitialized allocation)
# ran FC1 7% faster than quantized Gaussian ones on B200.
_WEIGHT_SEED = 0
_HIDDEN_SEED = 1
_WEIGHT_STD = 0.02
_CALIBRATION_TOKENS = 256


def _load_vllm_runtime() -> tuple[Any, Any, Any]:
    try:
        import torch
        import vllm.model_executor.layers.fused_moe  # noqa: F401
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
            prepare_static_weights_for_trtllm_fp4_moe,
        )
    except ImportError as exc:
        raise ProfilerNotImplemented("FlashInfer and instrumented vLLM are required") from exc

    def quantize(source: Any, global_scale: Any) -> tuple[Any, Any, None]:
        packed, scales = ops.scaled_fp4_quant(source, global_scale, is_sf_swizzled_layout=False)
        return packed, scales.view(torch.float8_e4m3fn).reshape(*packed.shape[:-1], -1), None

    def prepare(w1: Any, w2: Any, s1: Any, s2: Any, **dims: Any) -> tuple[Any, ...]:
        return prepare_static_weights_for_trtllm_fp4_moe(
            w1, w2, s1, s2, **dims, is_gated_activation=True
        )

    return torch, quantize, prepare


def _load_sglang_runtime() -> tuple[Any, Any, Any]:
    try:
        import torch
        from flashinfer import fp4_quantize
        from sglang.srt.layers.quantization.utils import (
            prepare_static_weights_for_trtllm_fp4_moe,
        )
    except ImportError as exc:
        raise ProfilerNotImplemented("the SGLang environment is required") from exc

    def quantize(source: Any, global_scale: Any) -> tuple[Any, Any, Any]:
        return _quantize_sglang_hidden(torch, fp4_quantize, source, global_scale)

    def prepare(w1: Any, w2: Any, s1: Any, s2: Any, **dims: Any) -> tuple[Any, ...]:
        return prepare_static_weights_for_trtllm_fp4_moe(w1, w2, s1, s2, **dims, is_gated=True)

    return torch, quantize, prepare


def _quantize_sglang_hidden(
    torch: Any,
    fp4_quantize: Any,
    source: Any,
    input_scale: Any,
) -> tuple[Any, Any, Any]:
    # The compressed-tensors W4A4 scheme used by this checkpoint sets
    # `use_per_token_activation=False`. Match SGLang's
    # `quantize_hidden_states_fp4` branch rather than its optional per-token
    # activation path.
    packed, scales = fp4_quantize(source, input_scale, GROUP_SIZE, False, False)
    tokens, hidden = source.shape
    return (
        packed.reshape(tokens, hidden // 2),
        scales.view(torch.float8_e4m3fn).reshape(tokens, hidden // GROUP_SIZE),
        None,
    )


def _load_runtime(stack: str) -> tuple[Any, Any, Any]:
    loaders = {"vllm": _load_vllm_runtime, "sglang": _load_sglang_runtime}
    if stack not in loaders:
        raise ValueError(f"unknown serving stack: {stack}")
    return loaders[stack]()


@dataclass(frozen=True)
class _PreparedExperts:
    """One shape's quantized expert weights and the scales a checkpoint pairs with them.

    The scalars follow vLLM's TRT-LLM NVFP4 experts (trtllm_nvfp4_moe.py):
    g1_alphas = a13_scale * w13_scale_2, g1_scale_c = g1_alphas / a2_scale and
    g2_alphas = a2_scale * w2_scale_2, one value per local expert.
    """

    w1: Any
    s1: Any
    w2: Any
    s2: Any
    # 1 / a13_scale: the static global scale the hidden states are quantized with.
    hidden_global_scale: Any
    output1_scale: Any
    output1_gate_scale: Any
    output2_scale: Any


def _global_scale(torch: Any, amax: Any) -> Any:
    """ModelOpt's NVFP4 global scale: map the tensor's amax to FP8 max * FP4 max."""
    return (FP8_E4M3_MAX * FP4_E2M1_MAX / amax.float().clamp(min=1e-12)).reshape(())


def _prepared_weights(
    torch: Any,
    quantize: Any,
    prepare: Any,
    *,
    stack: str,
    experts: int,
    hidden_size: int,
    intermediate_size: int,
) -> _PreparedExperts:
    """Quantize seeded Gaussian BF16 expert weights the way a checkpoint holds them.

    Each expert's W13 and W2 get their own global scale from their amax, and the
    block scales come out of the same NVFP4 quantizer the hidden states use, so
    the FP4 codes and FP8 block scales are spread like a real checkpoint's
    rather than constant. The static activation scales (a13 for the hidden
    states, a2 for the SwiGLU output) are calibrated on seeded Gaussian tokens
    through these weights, as ModelOpt calibrates its input scales; vLLM keeps
    the maximum over experts. Generation is seeded, so every worker process
    builds the same weights for a shape.
    """

    key = (stack, torch.cuda.current_device(), experts, hidden_size, intermediate_size)
    cached = _PREPARED_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached

    generator = torch.Generator(device="cuda").manual_seed(_WEIGHT_SEED)
    calibration = torch.randn(
        (_CALIBRATION_TOKENS, hidden_size),
        generator=generator,
        dtype=torch.float32,
        device="cuda",
    ).to(torch.bfloat16)
    a13_scale = 1.0 / _global_scale(torch, calibration.abs().amax())
    w1_parts, s1_parts, w2_parts, s2_parts = [], [], [], []
    w13_scale_2 = torch.empty(experts, dtype=torch.float32, device="cuda")
    w2_scale_2 = torch.empty(experts, dtype=torch.float32, device="cuda")
    a2_amax = torch.zeros((), dtype=torch.float32, device="cuda")
    for expert in range(experts):
        w13 = (
            torch.randn(
                (2 * intermediate_size, hidden_size),
                generator=generator,
                dtype=torch.float32,
                device="cuda",
            )
            * _WEIGHT_STD
        ).to(torch.bfloat16)
        w2 = (
            torch.randn(
                (hidden_size, intermediate_size),
                generator=generator,
                dtype=torch.float32,
                device="cuda",
            )
            * _WEIGHT_STD
        ).to(torch.bfloat16)
        gate_up = (calibration @ w13.T).float()
        gate, up = gate_up.chunk(2, dim=-1)
        a2_amax = torch.maximum(a2_amax, (torch.nn.functional.silu(gate) * up).abs().amax())
        for weight, packed_parts, scale_parts, scale_2 in (
            (w13, w1_parts, s1_parts, w13_scale_2),
            (w2, w2_parts, s2_parts, w2_scale_2),
        ):
            global_scale = _global_scale(torch, weight.abs().amax())
            packed, block_scale, _ = quantize(weight, global_scale)
            packed_parts.append(packed)
            scale_parts.append(block_scale)
            scale_2[expert] = 1.0 / global_scale
    a2_scale = 1.0 / _global_scale(torch, a2_amax)
    w1, s1, w2, s2 = prepare(
        torch.stack(w1_parts),
        torch.stack(w2_parts),
        torch.stack(s1_parts),
        torch.stack(s2_parts),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=experts,
    )
    g1_alphas = a13_scale * w13_scale_2
    cached = _PreparedExperts(
        w1=w1,
        s1=s1,
        w2=w2,
        s2=s2,
        hidden_global_scale=1.0 / a13_scale,
        output1_scale=g1_alphas / a2_scale,
        output1_gate_scale=g1_alphas,
        output2_scale=a2_scale * w2_scale_2,
    )
    _PREPARED_WEIGHT_CACHE[key] = cached
    return cached


def _quantized_hidden(
    torch: Any,
    quantize: Any,
    num_tokens: int,
    hidden_size: int,
    global_scale: Any,
) -> tuple[Any, Any, Any]:
    generator = torch.Generator(device="cuda").manual_seed(_HIDDEN_SEED)
    source = torch.randn(
        (num_tokens, hidden_size), generator=generator, dtype=torch.float32, device="cuda"
    ).to(torch.bfloat16)
    return quantize(source, global_scale)


def _call_trtllm_fp4_moe(
    fn: Any,
    *,
    stack: str,
    per_token_scale: Any,
    kwargs: dict[str, Any],
) -> Any:
    call_kwargs = dict(kwargs)
    if stack == "sglang":
        call_kwargs["per_token_scale"] = per_token_scale
    return fn(**call_kwargs)


def vllm_tune_max_num_tokens(num_tokens: int) -> int:
    """FlashInfer's tuning bound for both of vLLM's TRT-LLM NVFP4 MoE calls.

    vLLM passes ``fi_moe_largest_bucket``, max(max_num_batched_tokens * dp_size,
    8192), to the monolithic call, and that capped at the chunk size to the
    precomputed-routing call (``trtllm_nvfp4_moe.py``). Neither the batch budget
    nor the DP size is a kernel argument, so use the smallest power of two that
    covers this call and is at least 8192; the bucket chosen for num_tokens is
    the same for any bound at or above it.
    """
    return max(8192, 1 << (num_tokens - 1).bit_length())


def _precomputed_routing_kwargs(torch: Any, ids: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Routing arguments of vLLM's TrtLlmNvFp4ExpertsModular call: fp32 weights
    and int32 IDs selected before dispatch, with the kernel's routing stage idle
    (trtllm_nvfp4_moe.py `_invoke_kernel`)."""
    topk_ids = torch.tensor(ids, dtype=torch.int32, device="cuda")
    topk_weights = torch.full(
        topk_ids.shape, 1.0 / args["top_k"], dtype=torch.float32, device="cuda"
    )
    return {
        "topk_ids": (topk_ids, topk_weights),
        "routing_bias": None,
        "n_group": 0,
        "topk_group": 0,
        "routed_scaling_factor": None,
        "routing_method_type": 1,
    }


def _vllm_served_decision(
    torch: Any, args: dict[str, Any], precomputed_routing: bool
) -> vllm_tactic_policy.VllmTactic:
    """The tactic vLLM serves for this call (``vllm_tactic_policy``): the batch
    budget and DP size come from the environment, the budget defaulting to
    vLLM's own default for this GPU."""

    budget = vllm_tactic_policy.configured_batch_tokens()
    if budget is None:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        budget = vllm_tactic_policy.vllm_default_batch_tokens(props.total_memory, props.name)
    chunk = (
        vllm_tactic_policy.trtllm_routed_chunk_size(args["top_k"], args["num_experts"])
        if precomputed_routing
        else None
    )
    return vllm_tactic_policy.vllm_tactic(
        args["num_tokens"],
        batch_tokens=budget,
        dp_size=vllm_tactic_policy.configured_dp_size(),
        routed_chunk=chunk,
    )


def _check_bucket_mirror(decision: vllm_tactic_policy.VllmTactic) -> None:
    """The policy mirrors FlashInfer's bucket functions; fail loudly if this
    FlashInfer's differ rather than reproduce the wrong rule."""

    try:
        from flashinfer.fused_moe.utils import (
            get_hybrid_num_tokens_buckets,
            map_to_hybrid_bucket,
        )
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "the vLLM tactic policy needs FlashInfer's hybrid MoE buckets; set "
            f"{vllm_tactic_policy.POLICY_ENV}={vllm_tactic_policy.POLICY_RUNNER_AUTOTUNE}"
        ) from exc
    fi_buckets = tuple(get_hybrid_num_tokens_buckets(decision.batch_tokens))
    fi_bucket = map_to_hybrid_bucket(decision.num_tokens, decision.tune_max)
    if fi_buckets != decision.tuning_buckets or fi_bucket != decision.bucket:
        raise KernelLaunchFailed(
            f"vllm_tactic_policy disagrees with FlashInfer: buckets {fi_buckets} vs "
            f"{decision.tuning_buckets}, bucket {fi_bucket} vs {decision.bucket}"
        )


def tuning_label(args: dict[str, Any], stack: str, precomputed_routing: bool) -> str:
    """Name of the persisted tactic file for this call's runner configuration
    (``profiling.runners.tactic_labels.nvfp4_fused_moe``)."""

    return tactic_labels.nvfp4_fused_moe(args, stack, precomputed_routing)


def forced_routing(
    torch: Any, ids: list[list[int]], args: dict[str, Any], device: Any = "cuda"
) -> tuple[Any, Any]:
    """Router logits and correction bias whose top-k is exactly ``ids``.

    Both are in the dtype vLLM passes for the routing method (see
    ``ROUTING_ELEMENT_BYTES``): FP32 for DeepSeekV3, BF16 otherwise. Biased
    methods get a zero bias, so sigmoid + top-k picks the distinct high logits
    regardless of the routed scale; softmax + top-k picks them too. Unbiased
    methods get ``None`` for the bias, as vLLM passes.
    """

    dtype = torch.float32 if args["routing_method"] == "deepseek_v3" else torch.bfloat16
    logits = forced_routing_logits(torch, ids, args["num_experts"], device, dtype)
    if args["routing_method"] in UNBIASED_ROUTING_METHODS:
        return logits, None
    return logits, torch.zeros(args["num_experts"], dtype=dtype, device=device)


def _validate_args(*, stack: str = "vllm", **kwargs: Any) -> dict[str, Any]:
    args = dict(kwargs)
    for name in (
        "num_tokens",
        "hidden_size",
        "intermediate_size",
        "num_experts",
        "num_local_experts",
        "top_k",
        "group_size",
        "n_group",
        "topk_group",
        "routed_scaling_numerator",
        "routed_scaling_denominator",
    ):
        args[name] = int(args[name])
        # Ungrouped routers pass n_group = topk_group = 0.
        floor = 0 if name in ("n_group", "topk_group") else 1
        if args[name] < floor:
            raise ValueError(f"{name} must be at least {floor}")
    args["per_expert_batches"] = tuple(int(value) for value in args["per_expert_batches"])
    if DType.from_value(args["input_dtype"]) is not DType.BF16:
        raise ValueError("NVFP4 fused MoE requires BF16 router/output precision")
    if args["weight_format"] != WEIGHT_FORMAT or args["group_size"] != GROUP_SIZE:
        raise ValueError("NVFP4 fused MoE requires nvfp4_e2m1 weights with group_size=16")
    if args["routing_method"] not in ROUTING_METHODS:
        raise ValueError(f"unsupported routing method: {args['routing_method']}")
    if stack == "sglang" and args["routing_method"] not in SGLANG_ROUTING_METHODS:
        raise ValueError(f"unsupported routing method for SGLang: {args['routing_method']}")
    validate_routing_groups(args["routing_method"], args["n_group"], args["topk_group"])
    activation = gated_activation_mod.parse(args.get("gated_activation"))
    if stack == "sglang" and not activation.is_default:
        raise ValueError("the SGLang NVFP4 MoE path is profiled with SwiGLU only")
    args["gated_activation"] = None if activation.is_default else activation.canonical()
    # vLLM pads checkpoint weights to these alignments before the shuffle
    # (flashinfer_fp4_moe.py: align_trtllm_fp4_moe_hidden_dim_for_fi to 256,
    # align_fp4_moe_weights_for_fi to 64 for the gated gate/up), so the kernel
    # only ever sees aligned dimensions. The SGLang path keeps the 256 rule for
    # both: no SGLang source was checked for a finer intermediate alignment.
    intermediate_alignment = 256 if stack == "sglang" else 64
    if args["hidden_size"] % 256 or args["intermediate_size"] % intermediate_alignment:
        raise ValueError(
            "TRT-LLM NVFP4 needs hidden_size divisible by 256 and intermediate_size by "
            f"{intermediate_alignment}"
        )
    if len(args["per_expert_batches"]) != args["num_experts"]:
        raise ValueError("per_expert_batches must contain one count per global expert")
    if args["num_experts"] % args["num_local_experts"]:
        raise ValueError("num_local_experts must divide num_experts")
    exact_topk_ids(
        num_tokens=args["num_tokens"],
        top_k=args["top_k"],
        per_expert_batches=args["per_expert_batches"],
    )
    return args


def _logical_bytes(
    args: dict[str, Any], *, do_finalize: bool, precomputed_routing: bool = False
) -> int:
    """Return useful algorithmic traffic for this rank's fused MoE call.

    Routed activations are counted once per local expert assignment and expert
    weights/scales only for experts with at least one local row. This matches the
    logical-work convention used by the other grouped-MoE profilers; it is
    deliberately not a claim about physical HBM transactions or cache reuse.

    The output term follows the finalize mode, because the two production
    dispatches do not produce the same thing. A finalized call writes one row per
    input token; a deferred call writes one unfinalized row per local expert
    assignment and leaves the combine to `moe_finalize_fuse_shared`. Its small
    `expert_weights` / `expanded_idx_to_permuted_idx` side outputs are excluded:
    FlashInfer does not document their layout, and at production shapes they are
    three orders of magnitude below the activation rows.
    """

    local_batches = args["per_expert_batches"][: args["num_local_experts"]]
    local_rows = sum(local_batches)
    active_experts = sum(batch > 0 for batch in local_batches)
    tokens = args["num_tokens"]
    hidden = args["hidden_size"]
    intermediate = args["intermediate_size"]
    experts = args["num_experts"]

    # Router logits + correction bias at the router's element size, or fp32
    # weights + int32 IDs already selected.
    routing_element = ROUTING_ELEMENT_BYTES[args["routing_method"]]
    bias_elements = 0 if args["routing_method"] in UNBIASED_ROUTING_METHODS else experts
    routing = (
        8 * tokens * args["top_k"]
        if precomputed_routing
        else routing_element * (tokens * experts + bias_elements)
    )
    # Packed FP4 routed activations + one FP8 scale per group of GROUP_SIZE.
    activations = local_rows * (hidden // 2 + hidden // GROUP_SIZE)
    # W13 and W2 packed FP4 weights and their FP8 group scales. W13 is the fused
    # gate/up weight, so its packed size is 2 * intermediate * hidden / 2.
    weights = active_experts * (
        intermediate * hidden
        + intermediate * hidden // 8
        + hidden * intermediate // 2
        + hidden * intermediate // GROUP_SIZE
    )
    # Three FP32 per-expert scaling vectors consumed by the production call.
    expert_scales = 3 * active_experts * 4
    output = 2 * hidden * (tokens if do_finalize else local_rows)
    return routing + activations + weights + expert_scales + output


def _profile_nvfp4_fused_moe_sm100(
    *,
    stack: str,
    do_finalize: bool,
    precomputed_routing: bool = False,
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    num_local_experts: int,
    top_k: int,
    input_dtype: DType | str,
    weight_format: DType | str,
    group_size: int,
    routing_method: str,
    n_group: int,
    topk_group: int,
    routed_scaling_numerator: int,
    routed_scaling_denominator: int,
    per_expert_batches: tuple[int, ...],
    gated_activation: str | None = None,
) -> ComputeMetrics:
    spec = dict(locals())
    spec.pop("stack")
    spec.pop("do_finalize")
    spec.pop("precomputed_routing")
    args = _validate_args(stack=stack, **spec)
    try:
        import flashinfer
        from flashinfer.autotuner import autotune

        torch, quantize, prepare = _load_runtime(stack)
        ids = exact_topk_ids(
            num_tokens=args["num_tokens"],
            top_k=args["top_k"],
            per_expert_batches=args["per_expert_batches"],
        )
        routing_logits, routing_bias = forced_routing(torch, ids, args)
        experts = _prepared_weights(
            torch,
            quantize,
            prepare,
            stack=stack,
            experts=args["num_local_experts"],
            hidden_size=args["hidden_size"],
            intermediate_size=args["intermediate_size"],
        )
        hidden, hidden_scale, per_token_scale = _quantized_hidden(
            torch,
            quantize,
            args["num_tokens"],
            args["hidden_size"],
            experts.hidden_global_scale,
        )
        output = (
            torch.empty(
                (args["num_tokens"], args["hidden_size"]),
                dtype=torch.bfloat16,
                device="cuda",
            )
            if do_finalize
            else None
        )
        routed_scale = args["routed_scaling_numerator"] / args["routed_scaling_denominator"]
        stack_kwargs: dict[str, Any] = (
            {
                "tune_max_num_tokens": 1 << (args["num_tokens"] - 1).bit_length(),
                "enable_pdl": args["num_tokens"] <= SGLANG_PDL_MAX_TOKENS,
            }
            if stack == "sglang"
            else {
                "enable_pdl": True,
                "tune_max_num_tokens": vllm_tune_max_num_tokens(args["num_tokens"]),
            }
        )
        if precomputed_routing:
            routing_kwargs = _precomputed_routing_kwargs(torch, ids, args)
            # vLLM's modular call leaves enable_pdl at FlashInfer's default.
            stack_kwargs = {"tune_max_num_tokens": vllm_tune_max_num_tokens(args["num_tokens"])}
            fused_moe_fn = flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe
        else:
            routing_kwargs = {
                "routing_logits": routing_logits,
                "routing_bias": routing_bias,
                "n_group": args["n_group"],
                "topk_group": args["topk_group"],
                "routed_scaling_factor": routed_scale,
                "routing_method_type": ROUTING_METHODS[args["routing_method"]],
            }
            fused_moe_fn = flashinfer.fused_moe.trtllm_fp4_block_scale_moe
        # GEMM1's gated activation and its constants, as vLLM's
        # TrtLlmNvFp4ExpertsBase passes them (gated_activation.py). The default
        # is the SwiGLU call every earlier row measured.
        activation_kwargs = gated_activation_mod.gemm1_kwargs(
            torch, gated_activation_mod.parse(args["gated_activation"]), args["num_local_experts"]
        )

        def run_once() -> Any:
            return _call_trtllm_fp4_moe(
                fused_moe_fn,
                stack=stack,
                per_token_scale=per_token_scale,
                kwargs={
                    **routing_kwargs,
                    "hidden_states": hidden,
                    "hidden_states_scale": hidden_scale,
                    "gemm1_weights": experts.w1,
                    "gemm1_weights_scale": experts.s1,
                    "gemm1_bias": None,
                    **activation_kwargs,
                    "gemm2_weights": experts.w2,
                    "gemm2_weights_scale": experts.s2,
                    "gemm2_bias": None,
                    "output1_scale_scalar": experts.output1_scale,
                    "output1_scale_gate_scalar": experts.output1_gate_scale,
                    "output2_scale_scalar": experts.output2_scale,
                    "num_experts": args["num_experts"],
                    "top_k": args["top_k"],
                    "intermediate_size": args["intermediate_size"],
                    "local_expert_offset": 0,
                    "local_num_experts": args["num_local_experts"],
                    "do_finalize": do_finalize,
                    "output": output,
                    **stack_kwargs,
                },
            )

        # Tactic choice. SGLang tunes a dummy precomputed-top-k signature, so
        # an autotune here would select a tactic its production invocation
        # does not use. vLLM serves what its start-up warm-up tuned for the
        # hybrid buckets up to the batch budget, and tactic -1 for any bucket
        # beyond (vllm_tactic_policy); the legacy policy autotunes this shape
        # in-process instead.
        label = tuning_label(args, stack, precomputed_routing)
        if stack == "sglang":
            scope: Any = contextlib.nullcontext()
            run_once()
        elif vllm_tactic_policy.tactic_policy() == vllm_tactic_policy.POLICY_VLLM:
            decision = _vllm_served_decision(torch, args, precomputed_routing)
            _check_bucket_mirror(decision)
            print(f"[vllm-tactic] {label}: {decision.describe()}", file=sys.stderr)
            scope = vllm_served_tactic(
                autotune, label, decision, vllm_tactic_policy.NVFP4_MOE_CUSTOM_OP, run_once
            )
        else:
            with autotune_cached(autotune, label):
                run_once()
            scope = contextlib.nullcontext()
        with scope:
            run_once()
            torch.cuda.synchronize()
            # A deferred call returns the experts' rows, the weights, and the row of each
            # (token, top-k slot): the routing kernel orders an expert's rows as it likes.
            graph, _ = capture_graph(torch, run_once, rows_from=None if do_finalize else 2)
            time_ms = Timer.cupti(
                graph.replay, captured_call=run_once, warmup=3, interval_union=True
            )
            energy_j = Energy.perf(graph.replay, per_iter_time_ms=time_ms)
    except ProfilerNotImplemented:
        raise
    except Exception as exc:
        if exc.__class__.__name__ == "OutOfMemoryError":
            raise OOMError("SM100 NVFP4 fused MoE ran out of memory") from exc
        raise KernelLaunchFailed(f"SM100 NVFP4 fused MoE failed: {exc}") from exc

    local_rows = sum(args["per_expert_batches"][: args["num_local_experts"]])
    h, i = args["hidden_size"], args["intermediate_size"]
    flops = 2 * local_rows * (h * 2 * i + i * h)
    elapsed_s = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=time_ms,
        tflops=flops / elapsed_s / 1e12,
        memory_bandwidth_gbps=_logical_bytes(
            args, do_finalize=do_finalize, precomputed_routing=precomputed_routing
        )
        / elapsed_s
        / 1e9,
        energy_j=energy_j,
    )


def profile_nvfp4_fused_moe_sm100(**kwargs: Any) -> ComputeMetrics:
    return _profile_nvfp4_fused_moe_sm100(stack="vllm", do_finalize=True, **kwargs)


def profile_nvfp4_fused_moe_routed_sm100(**kwargs: Any) -> ComputeMetrics:
    return _profile_nvfp4_fused_moe_sm100(
        stack="vllm", do_finalize=True, precomputed_routing=True, **kwargs
    )


def profile_nvfp4_fused_moe_deferred_finalize_sm100(**kwargs: Any) -> ComputeMetrics:
    return _profile_nvfp4_fused_moe_sm100(stack="sglang", do_finalize=False, **kwargs)


__all__ = [
    "profile_nvfp4_fused_moe_deferred_finalize_sm100",
    "profile_nvfp4_fused_moe_routed_sm100",
    "profile_nvfp4_fused_moe_sm100",
]
