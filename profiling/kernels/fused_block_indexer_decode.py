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
    top_k: int = arg(
        unit="blocks", doc="Maximum blocks kept per query row, including the forced blocks."
    )
    dtype: DType = arg(doc="Index query and key storage format, including its group scales.")


DOC = KernelDoc(
    title="Fused compressed-key block selection",
    summary="Select sparse attention blocks from paged NVFP4 keys for a causal query group.",
    description=(
        "Each request shares a paged key tile across its rows. A block scores the largest dot "
        "product over index heads and completed compressed keys. Rank FP32 scores with "
        "smaller block ID winning ties. The first block and the last nine visible blocks are "
        "mandatory."
    ),
    category="Attention",
    subcategory="DSA",
    formula=("FLOPs = 2 × heads × head_dim × sum of valid compressed keys over query rows",),
    default_metric="time_ms",
    method=CUPTI_METHOD
    + " Displaces 256 MiB of L2 before the entire selection. Checks IDs against PyTorch.",
    reference="profiling.runners.attention.block_indexer_q4.reference",
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="persistent_tiles",
        # The official MSA v2 key and selection contract (block_indexer_q4): NVFP4
        # keys in 32-key pages, BF16 Q quantized in the call, FP32 scores, forced
        # first + last 9 blocks, as msa2_official_q4kv4 below.
        supports=BackendSupport(
            compute=frozenset({DType.NVFP4_E2M1}), sm_targets=frozenset({"sm_100a", "sm_103a"})
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.fused_block_indexer_decode",
            function_name="profile_persistent_tiles",
        ),
        table_name=KIND,
        args_schema=FusedBlockIndexerDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="deepinfer_env",
        doc=BackendDoc(
            summary=(
                "Persistent paged tiles write compact block scores for a row-parallel "
                "radix select."
            )
        ),
    )
)

# MiniMax's official MSA v2 Q4KV4 indexer (MiniMax-AI/MSA nv_dev, built for
# sm_100a and sm_103a per its README) in the msa2 profiler image, on its own key
# (see profiling/runners/attention/fused_block_indexer_msa2.py): NVFP4 (E4M3
# scale per 16) in 32-key (128-token) pages, forced first + last 9 blocks, and
# BF16 Q quantized to NVFP4 inside the timed call.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="msa2_official_q4kv4",
        supports=BackendSupport(
            compute=frozenset({DType.NVFP4_E2M1}), sm_targets=frozenset({"sm_100a", "sm_103a"})
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.fused_block_indexer_msa2",
            function_name="profile_msa2_official_q4kv4",
        ),
        table_name=KIND,
        args_schema=FusedBlockIndexerDecodeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="msa2_env",
        doc=BackendDoc(
            summary=(
                "MiniMax's official MSA v2 Q4KV4 indexer on NVFP4 keys (E4M3 scale per 16) in "
                "32-key (128-token) pages; forces the first and last 9 blocks; BF16 Q is "
                "quantized to NVFP4 inside the timed call."
            ),
            url="https://github.com/MiniMax-AI/MSA/tree/8d4b5a107654af86bffa3c6051bfc1a95548ce26/inference/msa_v2/indexer",
        ),
    )
)
