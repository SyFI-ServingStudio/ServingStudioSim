"""L2 norm of a rank's gradient shard for gradient clipping (``multi_tensor_l2norm``), a training
kernel.

Every element of the fp32 gradient is read once and one norm comes out. Multi-tensor
kernels walk the tensor list in fixed chunks, so the cost depends on the total element
count, not on how it is split into tensors. Wire string and fields match Rust
``simulator/engine/src/timing/kernels/multi_tensor_l2norm.rs``.
"""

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

KIND = "multi_tensor_l2norm"


@dataclass(frozen=True)
class MultiTensorL2normArgs(KernelArgs):
    num_elements: int = arg(unit="elements", doc="Gradient elements this rank reduces.")


DOC = KernelDoc(
    title="Multi-tensor gradient L2 norm",
    summary=(
        "Reduce a rank's fp32 gradient shard to its L2 norm, the first half of gradient clipping."
    ),
    description=(
        "Gradient clipping needs the global gradient norm. Each rank first reduces "
        "its own gradients: TorchTitan's clip_grad_norm_ calls torch._foreach_norm "
        "over the gradient list (a multi-tensor kernel plus a cleanup reduction), and "
        "Apex / Transformer Engine's multi_tensor_l2norm is the same pattern. The "
        "cross-rank all-reduce of the result is a separate collective."
    ),
    category="Other",
    formula=("‖g‖₂ = sqrt(Σ g²)", "GB/s = 4 · num_elements / time"),
    default_metric="memory_bandwidth_gbps",
    method=f"{CUPTI_METHOD} Every launch of the call is summed (kernel_name=None).",
    caveats=(
        "The shard is one flat fp32 tensor; the multi-tensor kernel chunks it as it would many "
        "tensors.",
        "TFLOPS is not meaningful here and is reported as 0.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch_foreach",
        # No capability rule: torch._foreach_norm is built for every CUDA arch.
        supports=BackendSupport(compute=None),
        runner_ref=RunnerRef(
            module_name="profiling.runners.training.multi_tensor_l2norm",
            function_name="profile_multi_tensor_l2norm_torch_foreach",
        ),
        table_name=KIND,
        args_schema=MultiTensorL2normArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "torch._foreach_norm(grads, 2), what torch.nn.utils.clip_grad_norm_ runs with "
                "foreach=True."
            ),
            url="https://github.com/pytorch/pytorch/blob/main/torch/nn/utils/clip_grad.py",
        ),
    )
)

__all__ = ["KIND"]
