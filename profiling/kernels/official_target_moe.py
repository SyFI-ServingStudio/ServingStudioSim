"""Official MiniMax fused verify FFN half, including the eight-rank IPC reduction."""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import BackendDoc, KernelDoc, arg, optional_arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)
from profiling.db.work import KernelWork

KIND = "official_target_moe"
BACKEND = "minimax_msa_v2_sm103"


@dataclass(frozen=True)
class OfficialTargetMoeArgs(KernelArgs):
    hidden_size: int = arg(unit="elements", doc="Target model hidden width.")
    intermediate_size: int = arg(
        unit="elements", doc="Full intermediate width of one routed expert before TP sharding."
    )
    num_experts: int = arg(unit="experts", doc="Number of logical routed experts.")
    top_k: int = arg(unit="experts", doc="Different experts selected per verify row.")
    input_dtype: DType = arg(doc="Activation and output dtype.")
    weight_format: DType = arg(doc="MXFP8 dense-as-MoE or NVFP4 routed expert storage.")
    stack: str = arg(
        doc="Official target stack, dcp8 or tp7_batch. B=1 in tp7_batch dispatches to tp7_paged."
    )
    rank_role: str = arg(doc="all for DCP8, index (rank 0) or attention (other ranks) for TP7.")
    tail: bool = arg(doc="Final target layer, including tail and the final feature capture.")
    batch_size: int = arg(unit="requests", doc="Concurrent requests, each with eight verify rows.")
    distinct_experts: int = arg(
        unit="experts", doc="Union of the actual top-k sets of this layer across all active rows."
    )
    history_tokens: int | None = optional_arg(
        absent=0,
        unit="tokens",
        doc=(
            "DCP8 prefix tokens before verify; the preceding IA launch changes PDL overlap. "
            "Absent for TP7 and legacy pooled samples."
        ),
    )


def work(args: OfficialTargetMoeArgs) -> KernelWork:
    """Count bytes published to the seven remote peers by the production RS and AG stores.

    The pinned single-request ABI reserves one 16-byte record per three FP32 values of
    each 64-output page for each selected expert and the shared component. Batched FIN
    merges those components locally before sending one record per three owner outputs.
    Both AG forms send eight BF16 payload records plus the sign/epoch header per page.
    """
    rows = 8 * args.batch_size
    owner_outputs = args.hidden_size // 8
    pages = owner_outputs // 64
    record_bytes = 16
    if args.batch_size == 1:
        rs_records = pages * ((64 + 2) // 3) * (args.top_k + 1)
    else:
        rs_records = (owner_outputs + 2) // 3
    ag_records = pages * (64 // 8 + 1)
    return KernelWork(network_bytes=rows * 7 * (rs_records + ag_records) * record_bytes)


DOC = KernelDoc(
    title="Official target MoE verify half-layer",
    summary="Run the target FFN from the attention output and residual through IPC combine.",
    description=(
        "The eight-rank stack applies residual RMSNorm, sigmoid+bias top-k and shared/routed "
        "expert projections. Its first four layers serve a dense FFN through four MXFP8 "
        "experts. Later layers use NVFP4 experts and a shared MXFP8 expert."
    ),
    category="MoE",
    subcategory="Expert compute",
    fuses_communication=True,
    # The independent official model counts the routed projections. This fused leaf also
    # runs dense layers, normalization, routing and IPC; its full R5 is not an expert floor.
    routed_experts=False,
    formula=(
        "rows = 8 × batch_size",
        "distinct_experts = cardinality of the union of all per-row top-k sets",
    ),
    default_metric="time_ms",
    method=(
        "Select graph nodes from a full-depth eight-rank replay. Store raw kernel duration "
        "and the same-device incremental busy time. Verify layer demand with an untimed replay."
    ),
    caveats=(
        "Raw time includes peer waits. Exposed time depends on preceding launches.",
        "IPC volume counts published RS/AG records. CUPTI timing does not count FP instructions "
        "or physical HBM transactions, so achieved FLOP and HBM rates are unavailable.",
    ),
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend=BACKEND,
        supports=BackendSupport(compute=frozenset({DType.BF16}), sm_targets=frozenset({"sm_103a"})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.official_msa", function_name="profile_batch"
        ),
        table_name=KIND,
        args_schema=OfficialTargetMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="msa2_env",
        gpu_count_fn=lambda spec: 8,
        list_native=True,
        reports_exposed_time=True,
        doc=BackendDoc(
            summary="MSA nv_dev 8d4b5a10 DCP8, TP7 paged and TP7 segmented persistent FFN kernels."
        ),
    )
)
