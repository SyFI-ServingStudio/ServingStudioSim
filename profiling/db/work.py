"""The work a kernel kind that fuses communication into compute does per call.

A profile row stores one metric family: compute rows carry FLOP/s and HBM GB/s,
communication rows carry bus GB/s. A kind whose DOC declares
``fuses_communication`` does both in one launch, so its row lacks one half: a
fused GEMM + collective measured as communication has no FLOPs, and a MoE layer
that dispatches its own tokens, measured as compute, has no network bytes.

Such a kind module defines a module-level ``work(args) -> KernelWork`` giving
the missing half analytically from the row's arguments. The simulator-facing
``get_<kind>_times`` facade turns each row into :class:`FusedMetrics`, which
carries all three rates, so the simulator logs the FLOPs and HBM bytes of a
local kernel and the optimality analyzer can bound the leaf by its network
bytes as well. The stored row is not changed.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from profiling.db.args import KernelArgs
from profiling.runners.metrics import CommMetrics, ComputeMetrics


@dataclass(frozen=True)
class KernelWork:
    """Work of one call on one GPU; ``None`` keeps the row's measured value."""

    flops: float | None = None
    hbm_bytes: float | None = None
    #: Bytes this GPU sends over the interconnect (the busier direction).
    network_bytes: float | None = None


@dataclass(frozen=True)
class FusedMetrics:
    """A fused compute + communication row as the simulator reads it: FLOP/s and
    HBM GB/s for the local work, bus GB/s for the bytes it moves per GPU."""

    time_ms: float
    tflops: float
    memory_bandwidth_gbps: float
    busbw_gbps: float
    energy_j: float = 0.0
    exposed_time_ms: float | None = None


WorkFn = Callable[[KernelArgs], KernelWork]


@cache
def kernel_work_fn(kernel_kind: str) -> WorkFn | None:
    """The ``work`` of ``profiling/kernels/<kernel_kind>.py``, or None."""

    try:
        module = importlib.import_module(f"profiling.kernels.{kernel_kind}")
    except ModuleNotFoundError:
        return None
    return getattr(module, "work", None)


def with_work(
    metrics: ComputeMetrics | CommMetrics, work: KernelWork
) -> ComputeMetrics | CommMetrics | FusedMetrics:
    """``metrics`` with ``work``'s missing half filled in as rates over its time."""

    seconds = metrics.time_ms / 1e3
    if not seconds > 0:
        return metrics
    if isinstance(metrics, ComputeMetrics):
        tflops = metrics.tflops
        gbps = metrics.memory_bandwidth_gbps
        busbw = 0.0
    else:
        tflops = 0.0
        gbps = 0.0
        busbw = metrics.busbw_gbps
    if work.flops is not None:
        tflops = work.flops / seconds / 1e12
    if work.hbm_bytes is not None:
        gbps = work.hbm_bytes / seconds / 1e9
    if work.network_bytes is not None:
        busbw = work.network_bytes / seconds / 1e9
    return FusedMetrics(
        time_ms=metrics.time_ms,
        tflops=tflops,
        memory_bandwidth_gbps=gbps,
        busbw_gbps=busbw,
        energy_j=metrics.energy_j,
        exposed_time_ms=getattr(metrics, "exposed_time_ms", None),
    )


def ep_exchange_bytes(
    per_slot_rows: tuple[int, ...],
    ep_size: int,
    num_tokens: int,
    top_k: int,
    dispatch_bytes_per_row: float,
    combine_bytes_per_row: float,
) -> float:
    """Bytes the busiest GPU moves in one direction when an EP MoE layer
    dispatches its tokens to the expert GPUs and combines the results back.

    GPU ``r`` receives the remote share of the rows routed to its slots
    (``per_slot_rows`` is rank-major) and sends their results back; it sends the
    remote share of its own ``num_tokens · top_k`` rows and receives their
    results. Source GPUs are spread evenly, so ``(ep_size − 1) / ep_size`` of
    each is remote. A one-GPU group moves nothing.
    """

    if ep_size <= 1:
        return 0.0
    remote = (ep_size - 1) / ep_size
    slots_per_gpu = len(per_slot_rows) // ep_size
    own = num_tokens * top_k * remote
    busiest = 0.0
    for rank in range(ep_size):
        received = sum(per_slot_rows[rank * slots_per_gpu : (rank + 1) * slots_per_gpu]) * remote
        inbound = received * dispatch_bytes_per_row + own * combine_bytes_per_row
        outbound = own * dispatch_bytes_per_row + received * combine_bytes_per_row
        busiest = max(busiest, inbound, outbound)
    return busiest


def mxfp8_row_bytes(width: int) -> float:
    """One MXFP8 row: a byte per element plus one UE8M0 scale byte per 32."""

    return width + width / 32
