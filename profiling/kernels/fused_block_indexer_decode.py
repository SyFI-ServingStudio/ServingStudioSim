"""Paged compressed-key block selection for decode and speculative verification."""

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

KIND = "fused_block_indexer_decode"


@dataclass(frozen=True)
class FusedBlockIndexerDecodeArgs(KernelArgs):
    batch_size: int = arg(unit="requests", doc="Requests on this rank.")
    context_len: int = arg(
        unit="tokens", doc="Final query position, inclusive length in original tokens."
    )
    next_n: int = arg(unit="tokens", doc="Consecutive causal query rows per request.")
    num_heads: int = arg(unit="heads", doc="Index query heads per row.")
    head_dim: int = arg(unit="elements", doc="Dimensions per index query and compressed key.")
    compress_ratio: int = arg(unit="tokens", doc="Tokens pooled into one completed index key.")
    block_size: int = arg(unit="tokens", doc="Original tokens per selected block.")
    page_size: int = arg(unit="keys", doc="Compressed keys per physical page.")
    top_k: int = arg(unit="blocks", doc="Maximum blocks kept per query row, including the first and local block.")
    dtype: DType = arg(doc="Index query and key storage format, including its group scales.")


DOC = KernelDoc(
    title="Fused compressed-key block selection",
    summary="Select sparse attention blocks from paged MXFP4 keys for a causal query group.",
    description=(
        "Each request shares a paged key tile across its rows. A block scores the largest dot "
        "product over index heads and completed compressed keys. Rank FP16 scores with "
        "smaller block ID winning ties. The first block and the query's own block are mandatory."
    ),
    category="Attention",
    subcategory="DSA",
    formula=("FLOPs = 2 × heads × head_dim × sum of valid compressed keys over query rows",),
    default_metric="time_ms",
    method=CUPTI_METHOD
    + " Displaces 256 MiB of L2 before the entire selection. Checks IDs against PyTorch.",
    reference="profiling.runners.attention.fused_block_indexer_decode",
)


for backend, runner, summary in (
    (
        "split_context",
        "profile_split_context",
        "Context-parallel scoring followed by a row-parallel radix selection.",
    ),
    (
        "persistent_tiles",
        "profile_persistent_tiles",
        "Persistent paged tiles write compact block scores for a row-parallel radix select.",
    ),
    (
        "cooperative_grid",
        "profile_cooperative_grid",
        "A single resident CUDA grid scores the keys, synchronizes and selects blocks.",
    ),
):
    register(
        KernelProfilerSpec(
            kernel_kind=KIND,
            backend=backend,
            supports=BackendSupport(
                compute=frozenset({DType.MXFP4_E2M1}), sm_targets=frozenset({"sm_100a", "sm_103a"})
            ),
            runner_ref=RunnerRef(
                module_name="profiling.runners.attention.fused_block_indexer_decode",
                function_name=runner,
            ),
            table_name=KIND,
            args_schema=FusedBlockIndexerDecodeArgs,
            metric_family=MetricFamily.COMPUTE,
            batch_outlier_policy=BatchOutlierPolicy(),
            subprocess_env="deepinfer_env",
            doc=BackendDoc(summary=summary),
        )
    )
