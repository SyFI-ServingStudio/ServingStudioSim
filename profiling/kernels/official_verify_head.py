"""Source-identified verify head and its decode-loop gather/control launches."""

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

KIND = "official_verify_head"


@dataclass(frozen=True)
class OfficialVerifyHeadArgs(KernelArgs):
    stack: str = arg(doc="DCP8 or TP7 stack that owns the CUDA graph.")
    operation: str = arg(doc="Physical verify-head, gather, or device-control launch.")
    rank: int = arg(unit="rank", doc="Physical rank of the vocabulary shard.")
    batch_size: int = arg(unit="requests", doc="Active requests in this verify step.")
    graph_capacity: int = arg(unit="requests", doc="Request capacity of the captured launch grid.")
    verify_width: int = arg(unit="tokens", doc="Target verify rows per request.")
    hidden_size: int = arg(unit="elements", doc="Hidden-state width.")
    vocab_size: int = arg(unit="tokens", doc="Global vocabulary before TP sharding.")


DOC = KernelDoc(
    title="Official vocabulary-parallel verify head and step control",
    summary="One physical head or control launch on a given rank of the MSA decode graph.",
    description=(
        "The verify head normalizes target rows, scores the local vocabulary, and completes "
        "the distributed decision with a PDL finish. The reference driver's token gathers and "
        "acceptance control launches are identified individually by their source call sites."
    ),
    category="Other",
    formula=("target_rows = batch_size × verify_width",),
    method="Measure each launch in the official full-depth replay using per-rank CUPTI activity.",
    default_metric="time_ms",
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="minimax_msa_v2_sm103",
        table_name=KIND,
        args_schema=OfficialVerifyHeadArgs,
        runner_ref=RunnerRef(
            module_name="profiling.runners.official_msa", function_name="profile_batch"
        ),
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        supports=BackendSupport(compute=None, sm_targets=frozenset({"sm_103a"})),
        subprocess_env="msa2_env",
        gpu_count_fn=lambda _: 8,
        list_native=True,
        reports_exposed_time=True,
        doc=BackendDoc(summary="MSA SM103a verify head and token-control graph launches."),
    )
)
