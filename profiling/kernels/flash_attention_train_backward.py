"""Training attention backward (``flash_attention_train_backward``).

Fields match Rust ``simulator/engine/src/timing/kernels/flash_attention_train_backward.rs``: the sequence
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

KIND = "flash_attention_train_backward"


@dataclass(frozen=True)
class FlashAttentionTrainBackwardArgs(KernelArgs):
    num_sequences: int = arg(unit="sequences", doc="Equal-length sequences in the micro-batch.")
    sequence_length: int = arg(unit="tokens", doc="Tokens in each sequence.")
    num_qo_heads: int = arg(unit="heads", doc="Query and output heads on this GPU.")
    num_kv_heads: int = arg(unit="heads", doc="Key and value heads on this GPU.")
    head_dim: int = arg(unit="elements", doc="Width of one head.")
    causal: bool = arg(doc="Whether each token attends only to earlier tokens.")
    dtype: DType = arg(doc="Element type of q, k, v and the output.")


DOC = KernelDoc(
    title="Training attention backward",
    summary=(
        "Fixed-length causal attention backward: query, key and value gradients from the output "
        "gradient and saved logsumexp."
    ),
    description=(
        "The backward of a training step's attention. It recomputes the attention "
        "probabilities from q, k and the saved logsumexp and produces dq, dk and dv. "
        "Megatron-LM runs it through Transformer Engine's cuDNN fused attention; "
        "PyTorch's scaled_dot_product_attention reaches the same cuDNN SDPA backward "
        "graph through its CUDNN_ATTENTION backend."
    ),
    category="Attention",
    subcategory="MHA / GQA",
    formula=(
        "dq, dk, dv from q, k, v, output, logsumexp and d_output",
        "TFLOPS = 10·B·Hq·S²·D / time, halved when causal (2.5× the forward)",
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
            function_name="profile_flash_attention_train_backward_torch_sdpa_cudnn",
        ),
        table_name=KIND,
        args_schema=FlashAttentionTrainBackwardArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "The autograd backward of scaled_dot_product_attention under "
                "sdpa_kernel(CUDNN_ATTENTION) (aten._scaled_dot_product_cudnn_attention_backward),"
                " timed through torch.autograd.grad."
            ),
            url=(
                "https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cu"
                "da/attention.cu"
            ),
        ),
    )
)

__all__ = ["KIND"]
