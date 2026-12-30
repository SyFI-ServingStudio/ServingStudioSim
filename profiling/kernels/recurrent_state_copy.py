"""Copy requests' recurrent states to their next cache block, all layers in one launch."""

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

KIND = "recurrent_state_copy"


@dataclass(frozen=True)
class RecurrentStateCopyArgs(KernelArgs):
    num_requests: int = arg(unit="requests", doc="Requests the launch checks.")
    num_copied_requests: int = arg(
        unit="requests", doc="Requests entering a new cache block; their states are copied."
    )
    num_layers: int = arg(unit="layers", doc="Layers with one window state and one matrix state.")
    window_state_bytes: int = arg(
        unit="bytes", doc="Convolution window of one such layer and request."
    )
    matrix_state_bytes: int = arg(
        unit="bytes", doc="Recurrent matrix of one such layer and request."
    )
    extra_window_layers: int = arg(unit="layers", doc="Layers with a window state only.")
    extra_window_state_bytes: int = arg(
        unit="bytes", doc="Convolution window of one window-only layer and request; 0 without them."
    )


DOC = KernelDoc(
    title="Recurrent state copy",
    summary="Move requests' recurrent states to the cache block they enter.",
    description=(
        "With prefix caching, a recurrent state is saved at each cache-block boundary, so a "
        "request that enters a block continues from a copy of its state. One launch covers "
        "every request and state: a request that stays in its block only exits early. One "
        "program copies a window state; 16 programs share a matrix state."
    ),
    category="Other",
    formula=(
        "bytes = num_copied_requests · (num_layers · (window_state_bytes + matrix_state_bytes) "
        "+ extra_window_layers · extra_window_state_bytes)",
        "GB/s = 2 · bytes / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} Three warm-up calls precede capture. The copied blocks are compared "
        "with their sources, and the other requests' blocks must be unchanged."
    ),
    caveats=("The states are copied whole; after rejected drafts a window copy starts later.",),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton",
        # Moves bytes, whatever their dtype.
        supports=BackendSupport(compute=None),
        runner_ref=RunnerRef(
            module_name="profiling.runners.elementwise.recurrent_state_copy_vllm_triton",
            function_name="profile_recurrent_state_copy_vllm_triton",
        ),
        table_name=KIND,
        args_schema=RecurrentStateCopyArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's precopy_mamba_align_fused_kernel.",
            url="https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/mamba_utils.py",
        ),
    )
)

__all__ = ["KIND", "RecurrentStateCopyArgs"]
