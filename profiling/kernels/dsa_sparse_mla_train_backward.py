"""DSA sparse MLA attention backward (``dsa_sparse_mla_train_backward``), a training kernel.

MQA form: one latent KV head shared by every query head, each query attending to its
selected_k indexer-chosen keys. Reads q, the full-sequence latent kv, the selected
indices, the forward output and logsumexp, and the output gradient; writes dq and dkv
(keys selected by several queries accumulate). Wire string and fields match Rust
``simulator/engine/src/timing/kernels/dsa_sparse_mla_train_backward.rs``.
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

KIND = "dsa_sparse_mla_train_backward"


@dataclass(frozen=True)
class DsaSparseMlaTrainBackwardArgs(KernelArgs):
    num_queries: int = arg(unit="tokens", doc="Query tokens on this GPU (local tokens under CP).")
    num_cache_tokens: int = arg(unit="tokens", doc="Latent KV tokens the indices point into.")
    num_heads: int = arg(unit="heads", doc="Query heads sharing the one latent KV head.")
    latent_dim: int = arg(unit="elements", doc="Width of the latent KV (kv_lora_rank).")
    rope_dim: int = arg(unit="elements", doc="Width of the positional part (0: none).")
    value_dim: int = arg(unit="elements", doc="Width of the value: the latent itself.")
    selected_k: int = arg(unit="tokens", doc="Keys each query attends to.")
    dtype: DType = arg(doc="Element type of q, kv, the output and the gradients.")


DOC = KernelDoc(
    title="DSA sparse MLA attention backward",
    summary="Gradients of the indexer-selected sparse MLA attention for q and the latent KV.",
    description=(
        "The backward of DeepSeek Sparse Attention's main attention in its MQA form: each "
        "query head attends to the selected_k keys the indexer chose, over one latent KV "
        "head whose first value_dim elements are also the value. The backward recomputes "
        "the attention probabilities from the saved logsumexp and writes dq and dkv; a key "
        "chosen by many queries collects all their contributions. Megatron-LM's DSA runs "
        "it through cuDNN frontend's DSA sparse attention backward."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "P = softmax(q·kvᵀ · scale over the selected keys);  dP = P ⊙ (dO·vᵀ − Δ)",
        "dq = scale · dP · kv;  dkv += scale · dPᵀ · q + Pᵀ · dO",
        "TFLOPS = 2 · num_queries · num_heads · selected_k · (3·d_qk + 2·value_dim) / time",
    ),
    default_metric="tflops",
    method=f"{CUPTI_METHOD} Every launch of the call is summed (kernel_name=None).",
    caveats=(
        "Each query's selected_k indices are distinct keys scattered over the whole "
        "sequence with a fixed stride; real indexer selections cluster.",
        "Every selected slot is a valid key; the top-k is padded to a multiple of 128 with -1, as "
        "cuDNN's training adapter does.",
        "No attention sink: the sink is -inf, which leaves the output unchanged.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="cudnn_dsa",
        # The backward has SM90 and SM100/SM103 kernels, but the forward that builds its
        # inputs (sparse_attention_forward_wrapper) is SM100-family only (cuDNN DSA docs).
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.training.dsa_sparse_mla_train_backward",
            function_name="profile_dsa_sparse_mla_train_backward_cudnn_dsa",
        ),
        table_name=KIND,
        args_schema=DsaSparseMlaTrainBackwardArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "cuDNN frontend DSA.sparse_attention_backward_wrapper, the backward that "
                "cudnn.deepseek_sparse_attention.training.sparse_attention (Megatron-LM's "
                "cuDNN DSA backend) runs; forward output and logsumexp come from "
                "sparse_attention_forward_wrapper outside timing."
            ),
            url="https://docs.nvidia.com/cudnn/operations/sparse_attention/dsa",
        ),
    )
)

__all__ = ["KIND"]
