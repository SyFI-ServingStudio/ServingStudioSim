"""Copy-engine batched copy: one ``cuMemcpyBatchAsync`` of N pieces of P bytes.

Wire string ``"copy_engine_batch"`` -- matches Rust ``KernelSpec::KIND`` in
``simulator/engine/src/timing/kernels/copy_engine_batch.rs`` and the facade stem
``get_copy_engine_batch_times`` / ``count_missing_copy_engine_batch``.

The operation is the KV pool mover's byte path (``pp-impl/ssengine/kvpool/mover.py``
``Driver.batch``): one ``cuMemcpyBatchAsync`` call at the CUDA 12.8 ABI with one
attribute for every copy (``srcAccessOrder = STREAM``), issued on a stream of its
own, no SMs. ``route`` names where the pieces sit and which GPU's stream issues
the batch:

- ``peer_pull``: device to device over NVLink, issued on the destination GPU
  (a stage pulling pages from a peer; the mover's write first hop);
- ``peer_push``: device to device over NVLink, issued on the source GPU (the
  mover's read second hop, ring to the peers' KV);
- ``h2d`` / ``d2h``: pinned host memory on the GPU's NUMA node to / from HBM
  (the mover's PCIe hops; host memory bound to the node and registered with
  ``cudaHostRegister`` as ``backends.py`` ``HostTier`` does).

Time is what the issuer waits: host clock from the batch call until the stream
has finished it. The simulator prices a batch with any N and P from this curve.
"""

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

KIND: str = "copy_engine_batch"

#: Routes the runner implements; the first two need two GPUs.
ROUTES: tuple[str, ...] = ("peer_pull", "peer_push", "h2d", "d2h")
PEER_ROUTES: frozenset[str] = frozenset({"peer_pull", "peer_push"})


@dataclass(frozen=True)
class CopyEngineBatchArgs(KernelArgs):
    route: str = arg(
        doc=(
            "Source and destination of every piece and the issuing GPU: peer_pull "
            "(peer HBM to this GPU's HBM, issued here), peer_push (this GPU's HBM to "
            "a peer's, issued here), h2d or d2h (pinned host memory on the GPU's "
            "NUMA node)."
        )
    )
    num_pieces: int = arg(unit="pieces", doc="Copies in the one batch call.")
    piece_bytes: int = arg(
        unit="bytes", doc="Bytes of each copy; pieces sit at scattered addresses."
    )


DOC = KernelDoc(
    title="Copy-engine batched copy",
    summary="Copy N scattered pieces of P bytes with one cuMemcpyBatchAsync on the copy engine.",
    description=(
        "A KV pool moves pages between GPUs and between host memory and HBM with "
        "the copy engine, without SMs: one cuMemcpyBatchAsync call lists every "
        "piece. The cost has a fixed part (the driver call and the stream "
        "completing), a part per piece (the copy engine's descriptor rate, which "
        "dominates pages of tens of KB) and a part per byte (the link's rate)."
    ),
    category="Communication",
    formula=(
        "bytes = num_pieces · piece_bytes",
        "algbw = bytes / time",
        "busbw = algbw",
    ),
    default_metric="time_ms",
    method=(
        "Host clock from the cuMemcpyBatchAsync call until the issuing stream is "
        "synchronized: the median over at least 20 repetitions and 0.1 s of timed "
        "batches (at most 200) after 3 warm-up batches, taken in 3 passes over the "
        "chunk's specs and the median of the passes kept; "
        "the stream is idle before each batch. Pieces sit at random distinct "
        "page-aligned slots of a pool twice the batch size on both sides. After "
        "timing, a fresh batch is checked byte-exact against the source on a "
        "sample of pieces."
    ),
    caveats=(
        "One batch alone on its link: concurrent batches on the same link (several "
        "GPUs reading host memory at once, both peers pulling at once) are not "
        "measured.",
        "Host memory is bound to the GPU's NUMA node (checked); a single GPU's host "
        "routes measured the same with the pool on the other node.",
        "The per-piece part of the host routes is CPU time in the driver call (about "
        "95% of a batch of 1 KiB pieces, 4% of 1 MiB pieces). It depends on the CPU the "
        "issuing thread runs on and on what else runs on its core and socket: 1,024 "
        "pieces of 1 KiB took 0.60-1.04 ms on different CPUs of one B200 job, so rows "
        "of small pieces move between jobs; pieces of 1 MiB and up stay within 2%.",
    ),
    reference=None,
)


def gpu_count(spec: dict) -> int:
    """GPUs a spec needs: two for a peer route, one for a host route."""
    return 2 if spec.get("route") in PEER_ROUTES else 1


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="cuda_driver",
        # Byte copies: no dtype; cuMemcpyBatchAsync exists from CUDA 12.8 (the
        # runner asks the driver for that ABI and fails clearly without it).
        supports=BackendSupport(compute=None),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.copy_engine_batch",
            function_name="profile_copy_engine_batch",
        ),
        table_name=KIND,
        args_schema=CopyEngineBatchArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        gpu_count_fn=gpu_count,
        # One pool allocation (and peer enable) per chunk, every spec inside it.
        list_native=True,
        doc=BackendDoc(
            summary=(
                "cuMemcpyBatchAsync through the CUDA driver at its 12.8 ABI, one "
                "attribute (source in stream order) for every copy, as the KV pool "
                "mover issues it."
            )
        ),
    )
)
