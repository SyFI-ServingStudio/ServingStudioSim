"""GDN prefill causal convolution and the preparation of its output, in one launch."""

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

KIND = "gdn_prefill_conv_prep"


@dataclass(frozen=True)
class GdnPrefillConvPrepArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Tokens across the input sequences.")
    num_sequences: int = arg(unit="sequences", doc="Sequences the tokens are split into evenly.")
    num_qk_heads: int = arg(unit="heads", doc="Query and key heads per token.")
    num_value_heads: int = arg(unit="heads", doc="Value heads and gate values per token.")
    head_dim: int = arg(unit="elements", doc="Features in each query, key or value head.")
    dtype: DType = arg(doc="Element type of the inputs, the filter, the state and q, k, v.")


DOC = KernelDoc(
    title="Prefill convolution and split",
    summary=(
        "Convolve the packed queries, keys and values of the prefill sequences and prepare "
        "them for the delta rule, in one launch."
    ),
    description=(
        "The first half of Gated DeltaNet prefill. A depthwise causal convolution of width 4 "
        "with SiLU runs over every sequence of a packed batch, starting from the sequence's "
        "stored last three inputs and storing the new ones. The same launch L2-normalizes "
        "queries and keys per head and turns the two raw gates into the decay and the update "
        "strength beta. One warp handles one head of one chunk of 16, 32 or 64 tokens; the "
        "kernel picks the chunk length by num_tokens."
    ),
    category="Attention",
    subcategory="Gated DeltaNet",
    formula=(
        "C = (2·num_qk_heads + num_value_heads)·head_dim",
        "p[t] = SiLU(Σᵢ w[i]·x[t − 3 + i]); q, k = p_q, p_k / √(sum(features²) + 1e−6); v = p_v",
        "g = exp(−exp(A_log)·softplus(a + dt_bias)); beta = sigmoid(b)",
        "bytes = num_tokens·(4·C + 12·num_value_heads) + 8·C + 12·num_sequences·C",
        "GB/s = bytes / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} The call is compared with the PyTorch references of the two steps, "
        "then five warm-up calls precede capture of gdn_prefill_conv_kernel."
    ),
    caveats=("Every sequence reads its stored state; a new sequence skips that small read.",),
    reference="profiling.runners.attention.gdn_prefill_post_conv_reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cuda",
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.gdn_prefill_conv_prep_vllm_cuda",
            function_name="profile_gdn_prefill_conv_prep_vllm_cuda",
        ),
        table_name=KIND,
        args_schema=GdnPrefillConvPrepArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's gdn_prefill_conv CUDA op.",
            url="https://github.com/vllm-project/vllm/blob/v0.36.0/csrc/mamba/gdn_prefill_conv.cu",
        ),
    )
)

__all__ = ["KIND", "GdnPrefillConvPrepArgs"]
