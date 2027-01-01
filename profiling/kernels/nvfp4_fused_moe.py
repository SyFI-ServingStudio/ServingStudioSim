"""Whole FlashInfer TRT-LLM block-quantized MoE callable used on B200.

The operation starts with already-quantized activations (BF16 ones for the
weight-only MXFP4/BF16 backend) and contains routing, both expert GEMMs,
SwiGLU, and finalize routing.  It is intentionally one L1
kind: SM100 uses PDL between several physical launches, so summing independently
profiled stages would double-count overlap and could select different tactics.

Despite the kind name, `weight_format` selects the expert weight recipe: the
NVFP4 backends take `nvfp4_e2m1` / group 16, and the FP8 block-scale backend
(`trtllm_fp8_block_scale_moe`) takes `fp8_e4m3` / group 128: 128x128 weight
blocks with per-token-group-128 FP8 activations. The MXFP4 backend
(`trtllm_fp4_block_scale_routed_moe`) takes `mxfp4_e2m1` / group 32 with MXFP8
activations and `routing_method="precomputed_dsv4"`: finished top-k ids and
weights come in, so it only permutes (n_group = topk_group = 1, routed scale
1/1; the router already applied the scale). The MXFP4/BF16 backend
(`trtllm_fp4_block_scale_moe`) takes the same `mxfp4_e2m1` / group 32 weights
but leaves the activations in BF16: the GEMMs cast the weights and run BF16
MMA, and it routes inside the call (`deepseek_v3`, ungrouped). `input_dtype`
is the unquantized activation and output precision in every backend. The CUTLASS
MXFP4 backend (`cutlass_fused_moe` with `use_mxfp8_act_scaling`) takes the same
weights and `precomputed_dsv4` routing, but its row starts from the BF16 hidden
states: SGLang quantizes them inside the same function.
"""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import (
    CUPTI_METHOD,
    EP_RANKS_BY_LOAD,
    MOE_GRAPH_METHOD,
    BackendDoc,
    KernelDoc,
    arg,
    optional_arg,
)
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)
from profiling.runners import tactic_labels

KIND = "nvfp4_fused_moe"


@dataclass(frozen=True)
class Nvfp4FusedMoeArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Tokens entering the routed MoE layer.")
    hidden_size: int = arg(unit="elements", doc="Width of each token's hidden state.")
    intermediate_size: int = arg(unit="elements", doc="Width of each expert's intermediate state.")
    num_experts: int = arg(unit="experts", doc="Routed experts across all GPUs.")
    num_local_experts: int = arg(
        unit="experts", doc="Routed experts whose weights reside on this GPU."
    )
    top_k: int = arg(unit="experts", doc="Experts selected for each token.")
    input_dtype: DType = arg(
        doc=(
            "Element type of the hidden states before any quantization, and of the"
            " output. The MXFP4/BF16 backend keeps the activations in it."
        )
    )
    weight_format: DType = arg(
        doc=(
            "Packed expert weight format. It is also the tensor-core precision"
            " when the activations are quantized to it: nvfp4_e2m1 for the NVFP4"
            " backends, fp8_e4m3 for the FP8 block-scale backend, mxfp4_e2m1 for"
            " the MXFP4 backend (whose activations are MXFP8). The MXFP4/BF16"
            " backend takes mxfp4_e2m1 weights but runs BF16 MMA on input_dtype"
            " activations."
        )
    )
    group_size: int = arg(
        unit="elements",
        doc=(
            "Elements sharing one scale: 16 for NVFP4; 128 for FP8, per 1x128 activation"
            " group and 128x128 weight block; 32 for MXFP4."
        ),
    )
    routing_method: str = arg(
        doc=(
            "Router selection rule. minimax2: sigmoid + bias top-k over BF16 logits."
            " deepseek_v3: DeepSeekV3 sigmoid + bias top-k with the routed scale, over"
            " FP32 logits and bias. renormalize_naive: softmax top-k renormalized,"
            " over BF16 logits with no bias and no groups (n_group = topk_group = 0)."
            " precomputed_dsv4: finished top-k ids and weights."
            " The vLLM NVFP4 backends take minimax2, deepseek_v3 or renormalize_naive,"
            " flashinfer_trtllm_sm100_deferred_finalize minimax2, flashinfer_trtllm_sm100_sglang"
            " deepseek_v3, the FP8 block-scale backend deepseek_v3 or"
            " renormalize_naive, the MXFP4/BF16 backend deepseek_v3, the"
            " MXFP4 backend precomputed_dsv4."
        )
    )
    n_group: int = arg(unit="groups", doc="Expert groups considered by the router.")
    topk_group: int = arg(unit="groups", doc="Expert groups retained before expert selection.")
    routed_scaling_numerator: int = arg(
        unit="parts", doc="Numerator of the routed output scaling factor."
    )
    routed_scaling_denominator: int = arg(
        unit="parts", doc="Denominator of the routed output scaling factor."
    )
    per_expert_batches: tuple[int, ...] = arg(
        unit="tokens", doc="Selected token count for each global expert, in expert order."
    )
    gated_activation: str | None = optional_arg(
        absent="swiglu",
        doc=(
            "GEMM1's gated activation. Absent means swiglu (FlashInfer"
            " ActivationType.Swiglu, no alpha, beta or clamp), what every row measured"
            " before the field existed. 'situ:beta=<b>,linear_beta=<lb>' is"
            " SiTU-GLU (ActivationType.Situ) with the model's activation_situ_beta and"
            " activation_situ_linear_beta, passed per expert as gemm1_alpha and"
            " gemm1_beta the way vLLM's TRT-LLM NVFP4 experts pass them; it runs the"
            " siTuGlu GEMM1 cubins. Only the vLLM NVFP4 backends take it."
        ),
    )


DOC = KernelDoc(
    title="Block-scaled fused MoE",
    summary="Route block-quantized tokens through packed expert weights and produce their MoE outputs.",
    description=(
        "A routed MoE layer runs as this one FlashInfer call on hidden states"
        " already quantized to weight_format (NVFP4, FP8 with 128-wide "
        "block scales, or MXFP8 for MXFP4 weights), or on the BF16 hidden "
        "states themselves for the weight-only MXFP4/BF16 backend: routing, the "
        "gate-up projection, SwiGLU "
        "and the down projection. per_expert_batches gives the tokens routed to"
        " every expert across all GPUs, and the first num_local_experts are "
        "this GPU's. The vLLM backends and "
        "flashinfer_trtllm_sm100_sglang also combine the expert outputs; "
        "flashinfer_trtllm_sm100_deferred_finalize leaves the combine to a later kernel, "
        "moe_finalize_fuse_shared. The FP8 block-scale, MXFP4 and MXFP4/BF16 "
        "backends also combine. The routed backend takes top-k IDs and weights chosen before the "
        "call, as vLLM does under data plus expert parallelism, so routing_method, "
        "n_group, topk_group and the scaling factor do not reach the kernel. The "
        "MXFP4 backend takes finished top-k ids and weights, so its routing step "
        "only groups tokens by expert."
    ),
    category="MoE",
    subcategory="Expert compute",
    formula=(
        "local_rows = sum(per_expert_batches[:num_local_experts])",
        "active_experts = count(per_expert_batches[:num_local_experts] > 0)",
        "TFLOPS = 2·local_rows·(hidden_size·2·intermediate_size "
        "+ intermediate_size·hidden_size) / time",
        "output_rows = num_tokens; local_rows for flashinfer_trtllm_sm100_deferred_finalize",
        "routing_bytes = b·(num_tokens·num_experts + num_experts); "
        "b = 2 for minimax2 (BF16 logits and bias), 4 for deepseek_v3 (FP32); "
        "renormalize_naive: routing_bytes = 2·num_tokens·num_experts (BF16 logits, no bias)",
        "routed backend: routing_bytes = 8·num_tokens·top_k",
        "activation_bytes = local_rows·(hidden_size/2 + hidden_size/group_size)",
        "weight_bytes = active_experts·(intermediate_size·hidden_size "
        "+ intermediate_size·hidden_size/8 + hidden_size·intermediate_size/2 "
        "+ hidden_size·intermediate_size/group_size)",
        "GB/s = (routing_bytes + activation_bytes + weight_bytes "
        "+ 12·active_experts + 2·hidden_size·output_rows) / time",
        "FP8 block-scale: routing_bytes = 4·num_tokens·num_experts + 4·num_experts "
        "(deepseek_v3), 2·num_tokens·num_experts (renormalize_naive); "
        "activation_bytes = local_rows·(hidden_size + 4·hidden_size/128); "
        "weight_bytes = active_experts·(3·intermediate_size·hidden_size "
        "+ 4·3·intermediate_size·hidden_size/128²); "
        "GB/s = (routing_bytes + activation_bytes + weight_bytes + 2·hidden_size·num_tokens) / time",
        "MXFP4: routing_bytes = 8·num_tokens·top_k; "
        "activation_bytes = local_rows·(hidden_size + hidden_size/32); "
        "weight_bytes = active_experts·(3·intermediate_size·hidden_size/2 "
        "+ 3·intermediate_size·hidden_size/32); GB/s = (routing_bytes + activation_bytes "
        "+ weight_bytes + 4·num_local_experts + 2·hidden_size·num_tokens) / time",
        "MXFP4/BF16: routing_bytes = 4·(num_tokens·num_experts + num_experts) "
        "(FP32 logits and bias, deepseek_v3); activation_bytes = 2·local_rows·hidden_size "
        "(BF16, no scale); weight_bytes as MXFP4; GB/s = (routing_bytes + activation_bytes "
        "+ weight_bytes + 2·hidden_size·num_tokens) / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} "
        f"{MOE_GRAPH_METHOD} "
        "The vLLM backends autotune the call first, as vLLM does. "
        "flashinfer_trtllm_sm100_deferred_finalize does not, because SGLang tunes a "
        "different signature there. flashinfer_trtllm_sm100_sglang tunes the token buckets "
        "up to 1024, as SGLang's start-up forward of 128 requests x 8 speculative rows "
        "does, and runs FlashInfer's default tactic above."
    ),
    caveats=(
        "The backends end at different points, so their times cover "
        "different work: flashinfer_trtllm_sm100_deferred_finalize leaves out the combine, "
        "the others include it.",
        "deepseek_v3 routing is accepted only ungrouped (n_group = topk_group = 1), "
        "where forced logits can realize any per-expert histogram; FlashInfer then runs "
        "the same routing kernel as minimax2, with the routed scale and FP32 inputs.",
        "The FP8 block-scale backend's autotuner stops at 8192 tokens, so larger "
        "shapes reuse the largest tuned bucket.",
        "The MXFP4 backend accepts only precomputed_dsv4 routing with group 32, "
        "n_group = topk_group = 1 and routed scaling 1/1, with the SwiGLU clamp "
        "applied; it too tunes up to 8192 tokens.",
        "The MXFP4/BF16 backend accepts only ungrouped deepseek_v3 routing over FP32 "
        "logits and bias, with group 32 and no SwiGLU clamp, bias, alpha or beta; it "
        "too tunes up to 8192 tokens. Its tensor cores run BF16, not the weight format: "
        "the Rust config states that with activation_format, and the precision column "
        "still shows the weight format.",
        "Activation quantization is outside the call, except in the CUTLASS MXFP4 backend, "
        "which times SGLang's mxfp8_quantize too. The router logits are synthetic.",
        "The CUTLASS MXFP4 backend tunes up to 2048 tokens, what SGLang does for 2048-token "
        "prefill chunks without attention DP.",
        "The vLLM NVFP4 backends tune up to max(8192, next power of two ≥ num_tokens); "
        "vLLM tunes up to max_num_batched_tokens·dp_size, which picks the same "
        "bucket for every shape it serves.",
        "gated_activation selects SwiGLU (absent) or SiTU-GLU for the vLLM NVFP4 "
        "backends; SiTU rows pass the SiTU constants but keep the SwiGLU rows' "
        "scale scalars, which change values, not kernels or timing.",
        "flashinfer_trtllm_sm100_sglang clamps the SwiGLU inputs at 10. The other NVFP4 "
        "backends pass no clamp (gemm1_clamp_limit is None); vLLM passes the model's "
        "swiglu_limit when it has one. FP8 block-scale "
        "deepseek_v3 rows were measured with SwiGLU clamp 10, renormalize_naive rows "
        "without; the clamp is not a key axis.",
        "flashinfer_trtllm_sm100_sglang spreads the counts over the local experts at random. "
        "The other backends give them to the experts in the order listed; listed busiest "
        "first, they run up to 7% slower.",
        "renormalize_naive routing takes n_group = topk_group = 0 and no correction "
        "bias, and does not apply the routed scale.",
        "GB/s counts logical traffic for the local rows and the experts that "
        "have rows; small side outputs are left out.",
    ),
    # No separate PyTorch reference module exists for this fused call.
    reference=None,
    view=EP_RANKS_BY_LOAD,
    routed_experts=True,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_trtllm_sm100",
        # TRT-LLM-gen cubins target the SM10x family, where vLLM enables this kernel
        # (TrtLlmNvFp4ExpertsBase: is_device_capability_family(100)).
        supports=BackendSupport(
            compute=frozenset({DType.NVFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.nvfp4_fused_moe",
            function_name="profile_nvfp4_fused_moe_sm100",
        ),
        tactic_label=tactic_labels.nvfp4_fused_moe_vllm,
        table_name=KIND,
        args_schema=Nvfp4FusedMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "FlashInfer trtllm_fp4_block_scale_moe through vLLM's NVFP4 path, "
                "including final expert combination."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/experts/trtllm_nvfp4_moe.py",
        ),
        subprocess_env="vllm_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_trtllm_routed_sm100",
        # Same SM10x TRT-LLM-gen cubins as flashinfer_trtllm_sm100.
        supports=BackendSupport(
            compute=frozenset({DType.NVFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.nvfp4_fused_moe",
            function_name="profile_nvfp4_fused_moe_routed_sm100",
        ),
        tactic_label=tactic_labels.nvfp4_fused_moe_vllm_routed,
        table_name=KIND,
        args_schema=Nvfp4FusedMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "FlashInfer trtllm_fp4_block_scale_routed_moe through vLLM's modular "
                "NVFP4 path under data plus expert parallelism: top-k IDs and fp32 "
                "weights are selected before dispatch, and the call finalizes."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/experts/trtllm_nvfp4_moe.py",
        ),
        subprocess_env="vllm_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="cutedsl_routed_fused_fc1_fc2_sm100",
        # Same logical I/O as flashinfer_trtllm_routed_sm100 (top-k IDs and fp32
        # weights in, finalized BF16 out). The kernels are a temporary vendored copy
        # (runners/moe/pfused_vendor) built for H=4096 I=2048 top-8 and 1..128 local
        # experts in one call (EP8 36, EP4 72); other shapes raise ProfilerNotImplemented.
        supports=BackendSupport(
            compute=frozenset({DType.NVFP4_E2M1}),
            sm_targets=frozenset({"sm_100a"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.nvfp4_fused_moe_cutedsl_fused",
            function_name="profile_nvfp4_fused_moe_cutedsl_fused",
        ),
        table_name=KIND,
        args_schema=Nvfp4FusedMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "A routing kernel that permutes and gathers the NVFP4 tokens per local "
                "expert, then one persistent CuTe DSL launch that runs FC1 with SwiGLU "
                "and NVFP4 requantization, FC2, and the weighted finalize, overlapped "
                "with the router by PDL. The chain is fixed per token band."
            ),
        ),
        subprocess_env="vllm_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_trtllm_routed_sm100_fork",
        # The routed call above, run in the alignment vLLM checkout's env
        # (vllm_env). It was added when vllm_env's image was an older fork
        # build whose FlashInfer picked different trtllm-gen tactics at large
        # token counts; vllm_env now builds the checkout itself, so this backend
        # measures the same stack as flashinfer_trtllm_routed_sm100.
        supports=BackendSupport(
            compute=frozenset({DType.NVFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.nvfp4_fused_moe",
            function_name="profile_nvfp4_fused_moe_routed_sm100",
        ),
        tactic_label=tactic_labels.nvfp4_fused_moe_vllm_routed,
        table_name=KIND,
        args_schema=Nvfp4FusedMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "flashinfer_trtllm_routed_sm100's trtllm_fp4_block_scale_routed_moe "
                "call, measured with the alignment vLLM checkout's FlashInfer "
                "instead of the pinned profiler image's."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/experts/trtllm_nvfp4_moe.py",
        ),
        subprocess_env="vllm_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_trtllm_sm100_deferred_finalize",
        # Same SM10x TRT-LLM-gen cubins as flashinfer_trtllm_sm100.
        supports=BackendSupport(
            compute=frozenset({DType.NVFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.nvfp4_fused_moe",
            function_name="profile_nvfp4_fused_moe_deferred_finalize_sm100",
        ),
        table_name=KIND,
        args_schema=Nvfp4FusedMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "FlashInfer trtllm_fp4_block_scale_moe through SGLang, leaving "
                "expert combination to a later call."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py",
        ),
        subprocess_env="sglang_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_trtllm_fp8_block_sm100",
        # TRT-LLM-gen cubins target the SM10x family, where vLLM enables this kernel
        # (TrtLlmFp8ExpertsBase: is_device_capability_family(100)).
        supports=BackendSupport(
            compute=frozenset({DType.FP8_E4M3}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.fp8_block_fused_moe",
            function_name="profile_fp8_block_fused_moe_sm100",
        ),
        tactic_label=tactic_labels.fp8_block_fused_moe,
        table_name=KIND,
        args_schema=Nvfp4FusedMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "FlashInfer trtllm_fp8_block_scale_moe through vLLM's FP8 block-scale "
                "path, including final expert combination."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/experts/trtllm_fp8_moe.py",
        ),
        subprocess_env="vllm_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_trtllm_sm100_mxfp4",
        # TRT-LLM-gen cubins target the SM10x family, where vLLM enables this kernel
        # (TrtLlmMxfp4ExpertsBase: is_device_capability_family(100)).
        supports=BackendSupport(
            compute=frozenset({DType.MXFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.mxfp4_fused_moe",
            function_name="profile_mxfp4_fused_moe_sm100",
        ),
        tactic_label=tactic_labels.mxfp4_fused_moe,
        table_name=KIND,
        args_schema=Nvfp4FusedMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "FlashInfer trtllm_fp4_block_scale_routed_moe (MXFP4 weights, MXFP8 "
                "activations) on precomputed top-k, as vLLM's TRT-LLM MXFP4 experts "
                "call it, including final expert combination."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_trtllm_sm100_mxfp4_bf16",
        # Same SM10x TRT-LLM-gen cubins as flashinfer_trtllm_sm100_mxfp4 (vLLM:
        # TrtLlmMxfp4ExpertsBase, is_device_capability_family(100)). The GEMMs run
        # BF16 MMA on the unquantized activations, so the compute dtype the
        # launcher gates on is bf16 (the config's activation_format).
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.mxfp4_bf16_fused_moe",
            function_name="profile_mxfp4_bf16_fused_moe_sm100",
        ),
        tactic_label=tactic_labels.mxfp4_bf16_fused_moe,
        table_name=KIND,
        args_schema=Nvfp4FusedMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "FlashInfer trtllm_fp4_block_scale_moe with MXFP4 weights and BF16 "
                "activations (BF16 MMA), routing inside the call, as vLLM's "
                "FLASHINFER_TRTLLM_MXFP4_BF16 monolithic experts call it, including "
                "final expert combination."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_cutlass_sm120_mxfp4",
        # SGLang sends MXFP4 experts to this call on SM120; SM100 takes the TRT-LLM one and
        # SM90 the bf16-activation one.
        supports=BackendSupport(
            compute=frozenset({DType.MXFP4_E2M1}),
            sm_targets=frozenset({"sm_120f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.mxfp4_mxfp8_cutlass_fused_moe",
            function_name="profile_mxfp4_mxfp8_cutlass_fused_moe",
        ),
        table_name=KIND,
        args_schema=Nvfp4FusedMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "FlashInfer's cutlass_fused_moe with MXFP4 weights and MXFP8 activations, "
                "preceded by the mxfp8_quantize of the hidden states, as SGLang runs them on "
                "SM120."
            ),
            url="https://github.com/sgl-project/sglang",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_trtllm_sm100_sglang",
        # Same SM10x TRT-LLM-gen cubins as flashinfer_trtllm_sm100.
        supports=BackendSupport(
            compute=frozenset({DType.NVFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.nvfp4_fused_moe_sglang",
            function_name="profile_nvfp4_fused_moe_sglang_sm100",
        ),
        table_name=KIND,
        args_schema=Nvfp4FusedMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_hy41_env",
        doc=BackendDoc(
            summary=(
                "FlashInfer trtllm_fp4_block_scale_moe through SGLang, from router logits to "
                "the combined output, with the SwiGLU inputs clamped."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py",
        ),
    )
)
