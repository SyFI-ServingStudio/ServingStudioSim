"""All-to-all of partial attention outputs with their softmax statistics."""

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
from profiling.kernels._collective import COLLECTIVE_METHOD

KIND = "partial_output_all_to_all"


@dataclass(frozen=True)
class PartialOutputAllToAllArgs(KernelArgs):
    num_gpus: int = arg(unit="GPUs", doc="GPUs of one node that exchange blocks.")
    blocks_per_peer: int = arg(
        unit="blocks",
        doc="Blocks each GPU sends to every GPU, itself included: the query rows of one owner.",
    )
    value_elements: int = arg(
        unit="elements", doc="Value elements in one block: one query row's heads x head width."
    )
    stats_elements: int = arg(
        unit="elements",
        doc="fp32 softmax statistics in one block: one per head; even and at least 2.",
    )
    value_dtype: DType = arg(doc="Element type of the values; bf16 is measured.")
    fabric: str = arg(doc="Interconnect label; the kernel requires nvlink.")


DOC = KernelDoc(
    title="Partial attention output all-to-all",
    summary="Send each GPU the partial attention outputs, with softmax statistics, of its rows.",
    description=(
        "When the KV cache of a sequence is split over a group, every GPU attends over its own "
        "part and gets, for each query row and head, a partial output and the statistics to "
        "weight it by (such as the log-sum-exp of its scores). This exchange gives every "
        "GPU all partial outputs of the rows it owns; the weighted sum that follows is not "
        "included."
    ),
    category="Communication",
    formula=(
        "block bytes = value_elements · 2 (bf16) + stats_elements · 4",
        "sent bytes = received bytes = (num_gpus − 1) · blocks_per_peer · block bytes",
        "algbw = busbw = sent bytes / time",
    ),
    default_metric="time_ms",
    method=(
        "Every shape is checked bit for bit against a Torch reference before and after the "
        "timing, which runs without programmatic dependent launch. " + COLLECTIVE_METHOD
    ),
    caveats=(
        "One block holds all heads of a query row. The kernel pads each block to 128-byte packets "
        "and moves one block per channel at a time, so one block per head is slower for many "
        "rows. For a single row it is less than 1 us faster (B300, 8 GPUs, 16 heads of 192).",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_mnnvl",
        supports=BackendSupport(compute=frozenset({DType.BF16}), min_compute_capability=(9, 0)),
        runner_ref=RunnerRef(
            module_name="profiling.runners.comm.flashinfer_direct_exchange",
            function_name="profile_partial_output_all_to_all_batch",
        ),
        table_name=KIND,
        args_schema=PartialOutputAllToAllArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        imex_channel=True,
        gpu_count_fn=lambda spec: int(spec["num_gpus"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "FlashInfer decode_cp_a2a_alltoall (portable kernel): one block per channel writes "
                "128-byte packets with sequence flags into each peer's FIFO in fabric (MNNVL) "
                "memory. FlashInfer 0.7.6.post1."
            ),
            url="https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/flashinfer/comm/dcp_alltoall.py",
        ),
    )
)
