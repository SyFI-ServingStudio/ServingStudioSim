"""KDA (Kimi Delta Attention) chunked training backward (``kda_chunk_train_backward``).

Reads the forward's q, k, v, gate and beta, the output gradient and each segment's
final-state gradient; writes the q, k, v, gate and beta gradients and each segment's
initial-state gradient. num_sequences equal-length segments are packed into one call.
Wire string and fields match Rust ``simulator/engine/src/timing/kernels/kda_chunk_train_backward.rs``.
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

KIND = "kda_chunk_train_backward"


@dataclass(frozen=True)
class KdaChunkTrainBackwardArgs(KernelArgs):
    num_sequences: int = arg(unit="sequences", doc="Equal-length segments packed in the call.")
    sequence_length: int = arg(unit="tokens", doc="Tokens in each segment.")
    num_heads: int = arg(unit="heads", doc="KDA heads on this GPU.")
    head_dim: int = arg(unit="elements", doc="Key and value head width.")
    dtype: DType = arg(doc="Element type of q, k, v, the output and their gradients.")


DOC = KernelDoc(
    title="KDA chunked training backward",
    summary=(
        "Gradients of Kimi Delta Attention's chunked delta-rule recurrence, all segments in one "
        "call."
    ),
    description=(
        "The backward of KDA's chunk form: it recomputes the chunk-local quantities and "
        "scans the recurrent state backwards through every segment, producing dq, dk, dv, "
        "the gate and beta gradients, and each segment's initial-state gradient (which "
        "context parallelism hands to the previous rank). FLA's chunk_kda is the reference "
        "training kernel; cuDNN frontend's kimi_delta_attention is its drop-in "
        "(cudnn.fla.kda) on Blackwell, with fused q/k L2 norm and safe gate as GLM-5.3-Flash "
        "uses them."
    ),
    category="Attention",
    subcategory="Gated DeltaNet",
    formula=(
        "S_t = (I − β_t k_t k_tᵀ) Diag(α_t) S_{t−1} + β_t k_t v_tᵀ,  o_t = Sᵀ_t q_t",
        "work ∝ num_sequences · sequence_length · num_heads · head_dim²",
    ),
    default_metric="time_ms",
    method=f"{CUPTI_METHOD} Every launch of the autograd backward is summed (kernel_name=None).",
    caveats=(
        "Inputs are random: q, k, v normal, raw gate logits normal, beta uniform in (0, 1).",
        "The initial state is zero but passed in, so its gradient is computed, as under CP.",
        "TFLOPS and GB/s are not reported (0).",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="cudnn_frost",
        # cudnn.fla.kda: the native KDA graphs (FROST engine) run on Blackwell (SM100) only.
        supports=BackendSupport(
            compute=frozenset({DType.BF16, DType.FP16}),
            min_compute_capability=(10, 0),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.training.kda_chunk_train_backward",
            function_name="profile_kda_chunk_train_backward_cudnn_frost",
        ),
        table_name=KIND,
        args_schema=KdaChunkTrainBackwardArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "The autograd backward of cudnn.linear_attention.ops.kimi_delta_attention "
                "(cuDNN's KDA_BWD graph on the FROST engine), the drop-in cuDNN frontend "
                "provides for FLA's chunk_kda; q/k L2 norm and safe gate fused."
            ),
            url="https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda",
        ),
    )
)

__all__ = ["KIND"]
