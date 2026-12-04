"""DeepGEMM's non-gated ReLU² + post-expert RMSNorm fused EP MoE layer.

Wire string: ``"mega_moe_relu2_postnorm"`` -- matches Rust ``KernelSpec::KIND``
in ``simulator/src/timing/kernels/mega_moe_relu2_postnorm.rs``.

One launch of ``sm100_fp8_fp4_mega_moe_impl`` (via
``deep_gemm.fp8_fp4_mega_moe(..., activation="relu2",
post_expert_norm_scales=..., post_expert_norm_eps=1e-12, x_bf16=...)``) runs the
whole expert-parallel MoE layer of one rank:
- NVLink symmetric-buffer dispatch of MXFP8 tokens to local routed slots;
- non-gated ``relu2`` routed experts (MXFP8 activations x MXFP4 weights, L1 has
  ``intermediate_size`` rows rather than ``2 * intermediate_size``);
- per-expert FP32 output RMSNorm before the routing-weighted top-k combine;
- replicated BF16 non-gated ``relu2`` shared expert(s) of width
  ``shared_intermediate_size`` with FP32 output RMSNorm fused into the same
  launch (reading ``x_bf16`` directly).

Why a new kind (separate from ``mega_moe``):
- L1 is non-gated (half the L1 rows and 4 H I FLOPs per token vs 6 H I for
  clamped SwiGLU);
- every routed expert output and the fused shared expert output pass through an
  FP32 RMSNorm with per-expert scales before the weighted combine;
- the fused shared expert has an independent width
  (``shared_intermediate_size``) and runs in BF16 (``shared_weight_dtype``) over
  unquantized BF16 activations rather than MXFP8.

Key: model geometry and dtypes only, plus ``ep_size``, ``num_tokens``, and the
``per_slot_rows`` routing histogram. Symmetric-buffer capacity
(``num_max_tokens_per_rank``) is not a key.
"""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import CUPTI_METHOD, BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)
from profiling.db.work import KernelWork, ep_exchange_bytes, mxfp8_row_bytes

KIND = "mega_moe_relu2_postnorm"


@dataclass(frozen=True)
class MegaMoeRelu2PostnormArgs(KernelArgs):
    ep_size: int = arg(
        unit="GPUs",
        doc=(
            "GPUs in the expert-parallel group; 1 runs every expert on one GPU (no NVLink traffic)."
        ),
    )
    num_tokens: int = arg(
        unit="tokens",
        doc="Tokens entering the MoE layer on each GPU (every GPU has the same count).",
    )
    hidden_size: int = arg(unit="elements", doc="Width of each token's hidden state.")
    intermediate_size: int = arg(
        unit="elements",
        doc="Width of each non-gated routed expert's intermediate state (L1 rows = intermediate_size).",
    )
    shared_intermediate_size: int = arg(
        unit="elements",
        doc=(
            "Width of each fused non-gated shared expert's intermediate state "
            "(0 when num_shared_experts is 0; total shared width must be a multiple of intermediate_size)."
        ),
    )
    num_experts: int = arg(
        unit="experts",
        doc=(
            "Physical routed expert slots across all GPUs, redundant (EPLB) slots "
            "included; each GPU holds num_experts / ep_size of them."
        ),
    )
    num_shared_experts: int = arg(
        unit="experts",
        doc="Replicated shared experts fused into the same launch, run on every token.",
    )
    top_k: int = arg(unit="experts", doc="Distinct expert slots selected for each token.")
    activation_dtype: DType = arg(
        doc="Tensor-core precision of routed activations: mxfp8_e4m3 (one UE8M0 scale per 32)."
    )
    weight_dtype: DType = arg(
        doc="Routed expert weight format: mxfp4_e2m1 (one UE8M0 scale per 32)."
    )
    shared_weight_dtype: DType = arg(
        doc="Fused shared expert weight and activation format: bf16."
    )
    per_slot_rows: tuple[int, ...] = arg(
        unit="rows",
        doc=(
            "Rows each physical slot receives over the whole group, rank-major "
            "(num_experts entries summing to ep_size * num_tokens * top_k)."
        ),
    )


DOC = KernelDoc(
    title="Fused EP MoE layer (ReLU² + post-expert RMSNorm)",
    summary=(
        "One kernel per GPU that dispatches tokens across EP ranks, runs non-gated "
        "ReLU² MXFP4 routed experts and BF16 shared experts with per-expert FP32 "
        "output RMSNorm, and combines the results."
    ),
    description=(
        "DeepGEMM's SM100 fp8_fp4_mega_moe with activation='relu2' and "
        "post_expert_norm_scales runs a complete expert-parallel MoE layer as one "
        "persistent kernel per GPU. Each rank dispatches MXFP8 tokens over NVLink "
        "symmetric memory, executes non-gated ReLU² (relu(x)^2) MXFP8 x MXFP4 routed "
        "expert GEMMs (L1 has intermediate_size rows), applies per-expert FP32 RMSNorm "
        "(eps=1e-12) before routing-weighted top-k combine, and fuses replicated BF16 "
        "non-gated ReLU² shared expert(s) with FP32 output RMSNorm into the same launch."
    ),
    category="MoE",
    subcategory="Expert compute",
    formula=(
        "routed rows of GPU r = sum(per_slot_rows[r·L:(r+1)·L]), L = num_experts / ep_size",
        "shared_total_inter = shared_intermediate_size · num_shared_experts",
        "FLOPs per GPU = 4 · hidden_size · (routed rows · intermediate_size + num_tokens · shared_total_inter)",
        "bytes per GPU = touched local FP4 routed weights + FP32 post-norm scales + routed activations + BF16 shared weights and activations",
    ),
    default_metric="time_ms",
    method=(
        CUPTI_METHOD + " All GPUs launch together: each launch follows a GPU sleep "
        "and a one-element NCCL all-reduce, so no GPU waits on another's late "
        "launch. The time is the median over launches of the slowest GPU's kernel "
        "time in that launch."
    ),
    caveats=(
        "Which source GPU a routed row comes from is not an input: the runner "
        "spreads each slot's rows over the source GPUs with a fixed-seed shuffle.",
        "Every GPU runs the same token count; unequal per-GPU counts are not measured.",
        "Post-expert RMSNorm eps is fixed at 1e-12; it is a numerical stabilizer with no timing effect.",
        "Energy is the mean per-GPU energy of back-to-back launches.",
    ),
    reference="profiling.runners.moe.mega_moe_relu2_postnorm_reference",
    fuses_communication=True,
    routed_experts=True,
)


def work(args: MegaMoeRelu2PostnormArgs) -> KernelWork:
    """The bytes the busiest GPU sends over NVLink: MXFP8 rows dispatched to
    the expert GPUs and bf16 results combined back. The row's own FLOP/s and
    HBM GB/s already give the local work."""

    return KernelWork(
        network_bytes=ep_exchange_bytes(
            args.per_slot_rows,
            args.ep_size,
            args.num_tokens,
            args.top_k,
            dispatch_bytes_per_row=mxfp8_row_bytes(args.hidden_size),
            combine_bytes_per_row=2.0 * args.hidden_size,
        )
    )


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="deepgemm_sm100",
        # vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:
        # post_expert_norm_eps and non-gated relu2 with BF16 shared experts run in
        # the SM100 fp8_fp4_mega_moe kernel only (not SM90).
        supports=BackendSupport(
            compute=frozenset({DType.MXFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.mega_moe_relu2_postnorm",
            function_name="profile_mega_moe_relu2_postnorm_batch",
        ),
        table_name=KIND,
        args_schema=MegaMoeRelu2PostnormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        gpu_count_fn=lambda spec: int(spec["ep_size"]),
        # One rank-group spawn, NCCL init and symmetric-memory rendezvous serve
        # the whole chunk.
        list_native=True,
        doc=BackendDoc(
            summary=(
                "DeepGEMM SM100 fp8_fp4_mega_moe with activation='relu2', "
                "per-expert/shared FP32 post-expert RMSNorm (eps=1e-12), MXFP8 x MXFP4 "
                "routed experts, and replicated BF16 shared expert fused."
            ),
            url="https://github.com/vllm-project/vllm",
        ),
    )
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_deepgemm",
        # sglang/srt/layers/moe/ergo_mega_moe.py: SGLANG_ERGO_MEGAMOE_IMPL=deepgemm,
        # gather_output buffer + broadcast_y (attention TP holds every token).
        supports=BackendSupport(
            compute=frozenset({DType.MXFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.mega_moe_relu2_postnorm_sglang",
            function_name="profile_mega_moe_relu2_postnorm_sglang_batch",
        ),
        table_name=KIND,
        args_schema=MegaMoeRelu2PostnormArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_ergo_env",
        gpu_count_fn=lambda spec: int(spec["ep_size"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "SGLang's DeepGEMM MegaMoE for Ergo: fp8_fp4_mega_moe with relu2, "
                "post_expert_norm and broadcast_y=True on a gather_output SymmBuffer "
                "(each rank routes its ceil(T/tp) slice and receives every rank's rows); "
                "no fused shared expert."
            ),
            url="https://github.com/sgl-project/sglang",
        ),
    )
)
