"""KDA context-parallel state exchange: a prefix scan of affine state maps over ranks.

Wire string ``"kda_cp_state_exchange"`` — matches Rust ``KernelSpec::KIND`` in
``simulator/engine/src/timing/kernels/kda_cp_state_exchange.rs`` and the facade stem
``get_kda_cp_state_exchange_times``.

A KDA layer split by context parallelism over ``num_gpus`` ranks runs each
rank's contiguous segment of one prefill chunk from a zero state. Each rank
``r`` then holds its segment's state map ``m_r(S) = S @ Q_r + B_r`` (``Q_r``,
``B_r`` fp32 ``[num_heads, head_dim, head_dim]``), and needs the state the
earlier segments leave, ``S_in(r) = m_{r-1}(...m_0(0))``, for its correction
pass. This kernel is that exchange: a tree (Kogge-Stone) inclusive scan over
the ranks, then a shift by one rank.

Round ``d = 1, 2, 4, ...`` (``d < num_gpus``): rank ``r`` writes its running
``(Q, B)`` into rank ``r + d``'s receive slot through a torch symmetric-memory
peer view and raises that slot's flag; rank ``r >= d`` waits for its flag and
composes ``B = B_p @ Q + B`` and ``Q = Q_p @ Q`` (TF32 batched GEMMs; the last
round skips ``Q``). Rank ``r`` then sends its inclusive ``B`` to rank ``r + 1``,
which is ``S_in(r + 1)``.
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

KIND: str = "kda_cp_state_exchange"


@dataclass(frozen=True)
class KdaCpStateExchangeArgs(KernelArgs):
    num_gpus: int = arg(unit="GPUs", doc="Ranks of the context-parallel group, one segment each.")
    num_heads: int = arg(unit="heads", doc="KDA heads whose state maps are scanned.")
    head_dim: int = arg(unit="elements", doc="Key and value width of each head's state.")
    dtype: DType = arg(doc="Element type of the state maps; fp32 is measured.")


def tree_distances(num_gpus: int) -> list[int]:
    """The scan's rounds: 1, 2, 4, ... below ``num_gpus``."""
    distances, d = [], 1
    while d < num_gpus:
        distances.append(d)
        d *= 2
    return distances


def busiest_rank_bytes(num_gpus: int, num_heads: int, head_dim: int, dtype: DType) -> int:
    """Bytes rank 0 writes to its peers in one call: a ``(Q, B)`` pair per
    round, then its inclusive ``B``."""
    state = num_heads * head_dim * head_dim * dtype.size_bytes()
    return int((2 * len(tree_distances(num_gpus)) + 1) * state)


def spec_error(spec: dict) -> str | None:
    """Why a spec cannot run, or None; checked before the rank group spawns."""
    if int(spec["num_gpus"]) < 2:
        return f"the scan needs num_gpus >= 2, got {spec['num_gpus']}"
    if int(spec["num_heads"]) < 1 or int(spec["head_dim"]) < 1:
        return f"num_heads and head_dim must be positive, got {spec}"
    if DType.from_value(spec["dtype"]) is not DType.FP32:
        return "the state maps are measured at fp32 only"
    return None


DOC = KernelDoc(
    title="KDA context-parallel state exchange",
    summary="Ranks of a context-parallel KDA layer scan their segments' state maps.",
    description=(
        "Each rank of a context-parallel KDA layer ran its segment from a zero state and "
        "holds the segment's map S -> S @ Q + B. A Kogge-Stone scan over the ranks "
        "composes the maps (each round writes the running pair to the rank d further "
        "through symmetric-memory peer views and a flag, then two TF32 batched GEMMs), "
        "and each rank finally hands its inclusive B to the next rank: the state that "
        "rank's segment starts from."
    ),
    category="Communication",
    formula=(
        "state bytes = num_heads · head_dim² · 4",
        "rank 0 bytes = (2 · rounds + 1) · state bytes, rounds = ceil(log2(num_gpus))",
        "algbw = busbw = rank 0 bytes / time",
    ),
    default_metric="time_ms",
    method=(
        "Each rank's maps are a scaled orthogonal Q and a unit-scale B. Every shape is "
        "first checked against an fp64 sequential scan of all ranks' maps (relative "
        "error below 1e-2 at TF32). Then 20 calls are captured back to back in one CUDA "
        "graph; each of 20 replays starts after a flag reset and a barrier, its CUDA-event "
        "time is divided by 20, and the median replay of the slowest rank is kept."
    ),
    caveats=(
        "Back-to-back calls in one graph let rank 0, which waits on nobody, run ahead; "
        "the slowest rank sets the time, as in a serving step.",
        "Energy is not measured.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="symm_mem_tree",
        supports=BackendSupport(compute=frozenset({DType.FP32})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.kda_cp_state_exchange",
            function_name="profile_kda_cp_state_exchange_batch",
        ),
        table_name=KIND,
        args_schema=KdaCpStateExchangeArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        # torch symmetric memory and Triton 3.6 system-scope atomics: the
        # FlashInfer KDA image carries both (torch 2.11).
        subprocess_env="flashinfer_kda_env",
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "torch symmetric-memory peer writes and Triton signal/wait flags around "
                "torch.bmm / torch.baddbmm compositions, TF32 allowed."
            ),
            url="https://docs.pytorch.org/docs/stable/symmetric_memory.html",
        ),
    )
)
