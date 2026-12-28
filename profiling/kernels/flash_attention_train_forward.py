"""Training attention forward (``flash_attention_train_forward``).

Fields match Rust ``simulator/engine/src/timing/kernels/flash_attention_train_forward.rs``: the sequence
length is
part of the config and the number of equal-length sequences is the runtime input.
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

KIND = "flash_attention_train_forward"


@dataclass(frozen=True)
class FlashAttentionTrainForwardArgs(KernelArgs):
    num_sequences: int = arg(unit="sequences", doc="Equal-length sequences in the micro-batch.")
    sequence_length: int = arg(unit="tokens", doc="Tokens in each sequence.")
    num_qo_heads: int = arg(unit="heads", doc="Query and output heads on this GPU.")
    num_kv_heads: int = arg(unit="heads", doc="Key and value heads on this GPU.")
    head_dim: int = arg(unit="elements", doc="Width of one head.")
    causal: bool = arg(doc="Whether each token attends only to earlier tokens.")
    dtype: DType = arg(doc="Element type of q, k, v and the output.")


DOC = KernelDoc(
    title="Training attention forward",
    summary=(
        "Fixed-length causal attention forward that also saves each row's logsumexp for the "
        "backward."
    ),
    description=(
        "The attention of a training step: every sequence in the micro-batch has "
        "the same length, so sequence_length is fixed and num_sequences is the batch. "
        "Unlike inference prefill the forward also writes the fp32 logsumexp of every "
        "(token, head) for the backward. Megatron-LM runs it through Transformer "
        "Engine's cuDNN fused attention; PyTorch's scaled_dot_product_attention "
        "reaches the same cuDNN SDPA graph through its CUDNN_ATTENTION backend."
    ),
    category="Attention",
    subcategory="MHA / GQA",
    formula=(
        "output = softmax(q·kᵀ · scale, causal) · v; logsumexp saved in fp32",
        "TFLOPS = 4·B·Hq·S²·D / time, halved when causal",
    ),
    default_metric="tflops",
    method=f"{CUPTI_METHOD} Every launch of the call is summed (kernel_name=None).",
    caveats=(
        "Inputs are random normal tensors in (batch, heads, tokens, head_dim) layout.",
        "Grouped-query attention uses enable_gqa; shapes cuDNN does not support fail instead of "
        "falling back.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch_sdpa_cudnn",
        # cuDNN's fused flash attention needs SM80 or newer (cuDNN frontend SDPA support matrix).
        supports=BackendSupport(
            compute=frozenset({DType.BF16, DType.FP16}),
            min_compute_capability=(8, 0),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.training.flash_attention_train",
            function_name="profile_flash_attention_train_forward_torch_sdpa_cudnn",
        ),
        table_name=KIND,
        args_schema=FlashAttentionTrainForwardArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "torch.nn.functional.scaled_dot_product_attention under "
                "sdpa_kernel(CUDNN_ATTENTION) on inputs that require grad, so the cuDNN forward "
                "also writes logsumexp."
            ),
            url=(
                "https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cu"
                "da/attention.cu"
            ),
        ),
    )
)

__all__ = ["KIND"]
