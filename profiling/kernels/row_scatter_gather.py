"""One-root scatter / gather of unequal bf16 row blocks within a GPU group.

Wire string ``"row_scatter_gather"`` — matches Rust ``KernelSpec::KIND`` in
``simulator/engine/src/timing/kernels/row_scatter_gather.rs`` and the facade stem
``get_row_scatter_gather_times``.

Rank 0 (the root) owns a contiguous ``[sum(peer_tokens), hidden_size]`` buffer.
``scatter`` sends peer ``i`` its own block of ``peer_tokens[i]`` rows;
``gather`` receives each peer's block into that buffer. The root's own rows
never move, so they are not part of the args. A context-parallel group uses
the pair around a sharded op: the chunk owner scatters each rank's hidden rows
to it, and gathers the op's output rows back.

``direction`` is a row key rather than a separate kind (as in ``moe_alltoall``):
the two legs are the same grouped point-to-point call with sends and receives
swapped, and share one args schema.
"""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND: str = "row_scatter_gather"

DIRECTIONS = ("scatter", "gather")


@dataclass(frozen=True)
class RowScatterGatherArgs(KernelArgs):
    num_gpus: int = arg(unit="GPUs", doc="GPUs in the group; rank 0 is the root.")
    peer_tokens: tuple[int, ...] = arg(
        unit="tokens",
        doc="Rows the root exchanges with each other GPU, ranks 1..num_gpus−1 in order; 0 allowed.",
    )
    hidden_size: int = arg(unit="elements", doc="Elements in each row.")
    dtype: DType = arg(doc="Element type of the rows; bf16 is measured.")
    direction: str = arg(doc="scatter (root sends) or gather (root receives).")
    # Fabric token (Rust `Fabric` serde wire form). A row/cache key only.
    fabric: str = arg(doc="Interconnect label; it keys the row, the reserved GPUs set the links.")


def spec_error(spec: dict) -> str | None:
    """Why a spec cannot run, or None. Checked before the rank group spawns so a
    bad spec fails its chunk without a deadlock-prone partial launch."""
    num_gpus = int(spec["num_gpus"])
    peers = [int(t) for t in spec["peer_tokens"]]
    if num_gpus < 2 or len(peers) != num_gpus - 1:
        return f"needs num_gpus >= 2 and one count per non-root GPU, got {spec}"
    if any(t < 0 for t in peers):
        return f"peer_tokens must be non-negative, got {peers}"
    if sum(peers) == 0:
        return "no rows to move"
    if str(spec["direction"]) not in DIRECTIONS:
        return f"direction must be one of {DIRECTIONS}, got {spec['direction']!r}"
    if DType.from_value(spec["dtype"]) is not DType.BF16:
        return "rows are measured at bf16 only"
    if int(spec["hidden_size"]) < 1:
        return "hidden_size must be positive"
    return None


DOC = KernelDoc(
    title="Row scatter / gather",
    summary="One GPU sends each peer its own rows, or receives each peer's rows.",
    description=(
        "The root (rank 0) holds sum(peer_tokens) rows of hidden_size elements. scatter "
        "sends peer i its block of peer_tokens[i] rows; gather receives each peer's block "
        "into the root's buffer. The root's own rows never move. A context-parallel group "
        "brackets a sharded op with it: the chunk owner scatters each rank's segment of "
        "hidden rows and gathers the output rows back."
    ),
    category="Communication",
    formula=(
        "row bytes = hidden_size · 2 (bf16)",
        "root bytes = sum(peer_tokens) · row bytes",
        "algbw = busbw = root bytes / time",
    ),
    default_metric="time_ms",
    method=(
        "One torch.distributed.batch_isend_irecv per call (isend/irecv for every peer with "
        "rows, grouped into one NCCL launch on each rank), waited on. Each shape is first "
        "checked bit for bit against the root's Torch row blocks, then 20 eager warm-up "
        "calls, 4 to 100 calls captured in one CUDA graph and replayed 20 times; "
        "CUDA-event time per call on each GPU, the slowest GPU kept."
    ),
    caveats=(
        "Graph replay excludes the host cost of issuing the grouped call (about 5 us per "
        "posted op in eager PyTorch); an eager serving step pays it on the CPU.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="nccl",
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.nccl_row_scatter_gather",
            function_name="profile_row_scatter_gather_batch",
        ),
        table_name=KIND,
        args_schema=RowScatterGatherArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "torch.distributed.batch_isend_irecv of one isend/irecv per peer between "
                "rank 0 and every other GPU, on NCCL."
            ),
            url="https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.batch_isend_irecv",
        ),
    )
)
