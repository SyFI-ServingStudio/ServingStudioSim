"""Physical attention or index launch in the MiniMax MSA v2 decode graph."""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import KernelArgs
from profiling.db.doc import BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)


@dataclass(frozen=True)
class OfficialTargetAttentionArgs(KernelArgs):
    stack: str = arg(doc="Official source stack, dcp8 or tp7_batch.")
    operation: str = arg(doc="Attention, index-only, or lookahead work performed in this launch.")
    rank: int = arg(unit="rank", doc="Physical tensor-parallel rank (0 through 7).")
    histories: tuple[int, ...] = arg(
        unit="tokens", doc="Resident target history before the first verify row of each request."
    )


DOC = KernelDoc(
    title="Official target attention and index",
    summary="One physical IA or indexer launch from the eight-rank MSA v2 decode graph.",
    description=(
        "DCP8 fuses index lookahead into attention and issues two additional index-only launches. "
        "TP7 uses rank zero for the index and the remaining seven ranks for attention. Request "
        "count selects the paged single-request or one of five multi-request specializations."
    ),
    category="Attention",
    subcategory="DSA",
    formula=(
        "Visible blocks at position p = floor(p / sparse_block_size) + 1.",
        "Selected blocks per row = min(visible blocks, sparse_topk_blocks).",
    ),
    default_metric="time_ms",
    method="Profile each rank during a replay of the official full-depth CUDA graphs. "
    "Average durations of the source-matched launches with identical roles within a step. "
    "The graphs are those of MSA nv_dev 8d4b5a10, inference/high_tps/msa_v2/tp8.",
)

register(
    KernelProfilerSpec(
        kernel_kind="official_target_attention",
        backend="minimax_msa_v2_sm103",
        supports=BackendSupport(compute=None, sm_targets=frozenset({"sm_103a"})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.official_msa", function_name="profile_batch"
        ),
        table_name="official_target_attention",
        args_schema=OfficialTargetAttentionArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        gpu_count_fn=lambda _: 8,
        list_native=True,
        reports_exposed_time=True,
        subprocess_env="msa2_env",
        doc=BackendDoc(summary="Pinned B300 IA/index kernels with per-rank CUPTI activity."),
    )
)
