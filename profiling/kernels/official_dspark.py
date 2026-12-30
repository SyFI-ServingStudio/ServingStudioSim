"""Physical launches of the MSA DSpark TP8 draft on SM103a."""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import KernelArgs
from profiling.db.doc import CUPTI_METHOD, BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND = "official_dspark"


@dataclass(frozen=True)
class OfficialDsparkArgs(KernelArgs):
    path: str = arg(doc="dcp8, tp7_paged or tp7_batch graph.")
    role: str = arg(doc="Commit, first/regular attention or fused layer, FFN, or Markov head.")
    rank: int = arg(unit="rank", doc="Local TP8 rank whose device activity is measured.")
    batch_size: int = arg(unit="requests", doc="Active draft requests.")
    work_per_request: float = arg(
        unit="tokens/request",
        doc="Mean committed rows or window-clipped history tokens, or zero for a fixed role.",
    )
    draft_rows: int = arg(unit="tokens", doc="Draft block width.")
    draft_layers: int = arg(unit="layers", doc="Number of draft transformer layers.")
    sliding_window: int = arg(unit="tokens", doc="KV window including the current draft block.")
    hidden_size: int = arg(unit="elements", doc="Hidden width.")
    intermediate_size: int = arg(unit="elements", doc="Unsharded FFN intermediate width.")
    num_attention_heads: int = arg(unit="heads", doc="Unsharded query heads.")
    num_key_value_heads: int = arg(unit="heads", doc="Unsharded KV heads.")
    head_dim: int = arg(unit="elements", doc="Width of one attention head.")
    markov_rank: int = arg(unit="elements", doc="Rank of the Markov head.")
    feature_layers: int = arg(unit="layers", doc="Target hidden-state feature taps.")
    vocab_size: int = arg(unit="tokens", doc="Unsharded vocabulary size.")


DOC = KernelDoc(
    title="DSpark tensor-parallel draft",
    summary="Measure one DSpark device launch in the official eight-rank decode loop.",
    description=(
        "The single-request path separates attention and FFN. The multi-request path "
        "fuses each draft layer and executes layer zero's QKV in the commit launch. "
        "The Markov head emits the draft tokens. Each cache row identifies a role and rank."
    ),
    category="Other",
    formula=("effective_context = mean(min(draft_past_i, sliding_window - draft_rows))",),
    default_metric="time_ms",
    method=f"{CUPTI_METHOD} Select source-ordered nodes in the independent MSA grid.",
    caveats=(
        "Equal mean history or commit length can represent different per-request distributions.",
    ),
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="minimax_msa_v2_sm103",
        table_name=KIND,
        args_schema=OfficialDsparkArgs,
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
        doc=BackendDoc(summary="MSA nv_dev DSpark commit, layer and Markov head CUDA graph nodes."),
    )
)
