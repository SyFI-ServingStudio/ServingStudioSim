"""One AdamW optimizer step over a rank's parameter shard (``multi_tensor_adam``), a training
kernel.

Every element reads its fp32 gradient, master parameter and two moments and writes
the parameter and moments back. Multi-tensor kernels walk the tensor list in fixed
chunks, so the cost depends on the total element count, not on how it is split into
tensors. Wire string and fields match Rust
``simulator/engine/src/timing/kernels/multi_tensor_adam.rs``.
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

KIND = "multi_tensor_adam"


@dataclass(frozen=True)
class MultiTensorAdamArgs(KernelArgs):
    num_elements: int = arg(
        unit="elements", doc="Parameter elements this rank updates in the step."
    )


DOC = KernelDoc(
    title="Multi-tensor AdamW step",
    summary=(
        "Update every fp32 parameter, first and second moment of a rank's shard in one optimizer "
        "step."
    ),
    description=(
        "The optimizer step of mixed-precision training: each fp32 master parameter "
        "is updated from its fp32 gradient and two fp32 moments. TorchTitan's default "
        "AdamW (implementation 'fused') calls torch._fused_adamw_, a multi-tensor "
        "kernel that walks all parameter tensors in fixed-size chunks; Apex's "
        "FusedAdam and Transformer Engine's FusedAdam are the same pattern. "
        "num_elements is the size of this rank's shard."
    ),
    category="Other",
    formula=(
        "m = β1·m + (1-β1)·g;  v = β2·v + (1-β2)·g²;  p = p·(1-lr·wd) - lr·m̂/(√v̂ + ε)",
        "GB/s = 28 · num_elements / time  (read g, p, m, v; write p, m, v; fp32)",
    ),
    default_metric="memory_bandwidth_gbps",
    method=f"{CUPTI_METHOD} Every launch of the step is summed (kernel_name=None).",
    caveats=(
        "The shard is one flat fp32 tensor per state; the multi-tensor kernel chunks it as it "
        "would many tensors.",
        "No bf16 copy of the parameter is written: under FSDP2 the bf16 cast happens when the "
        "parameter is all-gathered, not in the optimizer.",
        "TFLOPS is not meaningful here and is reported as 0.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch_fused",
        # No capability rule: torch._fused_adamw_ is built for every CUDA arch.
        supports=BackendSupport(compute=None),
        runner_ref=RunnerRef(
            module_name="profiling.runners.training.multi_tensor_adam",
            function_name="profile_multi_tensor_adam_torch_fused",
        ),
        table_name=KIND,
        args_schema=MultiTensorAdamArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "torch._fused_adamw_, what torch.optim.AdamW(fused=True) runs for TorchTitan's "
                "default optimizer."
            ),
            url="https://github.com/pytorch/pytorch/blob/main/torch/optim/adamw.py",
        ),
    )
)

__all__ = ["KIND"]
