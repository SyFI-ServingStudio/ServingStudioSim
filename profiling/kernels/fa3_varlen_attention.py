"""FlashAttention-3 varlen attention kernel kind.

All Python-side per-kernel knowledge for ``fa3_varlen_attention`` lives here:
the wire string ``KIND``, the ``Fa3VarlenAttentionArgs`` schema, and the
``register(...)`` call that wires the kind into ``profiling.db.registry``.

Source: vLLM ``FlashAttentionImpl.forward``
(``vllm/v1/attention/backends/flash_attn.py``) where the engine runs FA3. Per
layer and scheduler step it makes ONE ``flash_attn_varlen_func(fa_version=3)``
call over the whole varlen batch, decode and prefill requests together, with the
tile schedule built once per step ahead of the layers
(``get_scheduler_metadata``). The call issues:

- ``FlashAttnFwdSm90``, the forward kernel;
- ``FlashAttnFwdCombine`` when the passed split count, or the one FA3 picks for
  0, is above 1.

The whole call is the L1 unit; CUPTI takes the busy union of its launches. The
schedule's own launch (``prepare_varlen_num_blocks``) is not part of it.

``query_context_pairs`` is the exact batch in its order: ``(query tokens,
context tokens)`` per request, the context including the query. The order
matters: the SMs take the tiles from one counter in batch order.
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

KIND = "fa3_varlen_attention"


@dataclass(frozen=True)
class Fa3VarlenAttentionArgs(KernelArgs):
    num_qo_heads: int = arg(unit="heads", doc="Query and output heads on this GPU.")
    num_kv_heads: int = arg(unit="heads", doc="KV heads on this GPU.")
    head_dim: int = arg(unit="elements", doc="Dimension of each head.")
    page_size: int = arg(unit="tokens", doc="Tokens per KV-cache page.")
    q_dtype: DType = arg(doc="Query element type; the output is bf16.")
    kv_dtype: DType = arg(doc="Key and value cache element type.")
    num_splits: int = arg(
        unit="splits",
        doc=(
            "Most ways one request's KV range is split, as passed to the call; "
            "0 lets FA3 choose from the longest query and context."
        ),
    )
    query_context_pairs: tuple[tuple[int, int], ...] = arg(
        doc=(
            "(query tokens, context tokens) per request in the one varlen call, in "
            "batch order; the context includes the query."
        )
    )


DOC = KernelDoc(
    title="FlashAttention-3 varlen attention",
    summary="Paged causal GQA attention over one mixed decode and prefill batch.",
    description=(
        "One flash_attn_varlen_func(fa_version=3) call covers the whole varlen batch "
        "of a scheduler step over a paged fp8 cache. Each request is cut into tiles of "
        "query rows and, when the call allows splits, of KV range: a request splits by "
        "its share of the batch's work. The SMs take the tiles in batch order, and a "
        "combine launch merges the partial outputs of a call that may split."
    ),
    category="Attention",
    subcategory="MHA / GQA",
    formula=(
        "O = softmax(Q · Kᵀ · scale) · V",
        "n_i = keys query i sees: every key up to its own",
        "TFLOPS = 4 · num_qo_heads · head_dim · Σ n_i / time",
        "GB/s = (Q + O + each request's K and V once) bytes / time",
    ),
    default_metric="tflops",
    method=(
        f"{CUPTI_METHOD} "
        "Both launches of the call, the forward kernel and the combine, are counted "
        "as the busy union of their intervals. The tile schedule is built before "
        "timing, as the engine builds it once per step. Before timing, the output is "
        "checked against a PyTorch reference on sampled query rows."
    ),
    caveats=(
        "Queries, keys and values are random; the fp8 scales are 1.",
        "The KV-cache insert and the per-step schedule launch are not in this call.",
        "KV pages are shuffled across a pool sized to the batch.",
    ),
    reference="profiling.runners.attention.fa4_varlen_attention_reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_fa3",
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.fa3_varlen_attention",
            function_name="profile_fa3_varlen_attention_vllm_fa3",
        ),
        table_name=KIND,
        args_schema=Fa3VarlenAttentionArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # FA3's forward kernel uses SM90 instructions SM100 does not have.
        supports=BackendSupport(
            compute=frozenset({DType.FP8_E4M3}),
            kv=frozenset({DType.FP8_E4M3}),
            sm_targets=frozenset({"sm_90a"}),
        ),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's vllm_flash_attn flash_attn_varlen_func(fa_version=3) with "
                "scheduler_metadata, as FlashAttentionImpl.forward calls it."
            ),
        ),
    )
)

__all__ = ["Fa3VarlenAttentionArgs", "KIND"]
