"""All-reduce collective kernel kind.

All Python-side per-kernel knowledge for ``all_reduce`` lives here: the wire
string ``KIND``, the ``AllReduceArgs`` schema, and the ``register(...)`` calls
that wire the ``nccl``, ``nvshmem``, ``vllm_communicator``, ``sglang_communicator``,
``sglang_communicator_eager`` and ``sglang_nccl`` backends into ``profiling.db.registry``.

Wire string: ``"all_reduce"`` — matches Rust ``KernelSpec::KIND`` in
``simulator/kernel/kernels/all_reduce.rs`` and the Python facade stem used
by ``profiling.facade`` to generate ``get_all_reduce_times`` /
``count_missing_all_reduce``.

Comm-specific vs the compute kernels: ``metric_family=COMM`` (the table carries
algbw/busbw/message_size, not tflops), and ``gpu_count_fn`` tells L1b each spec
needs ``num_gpus`` real GPUs reserved for the multi-rank launcher. The runner
modules are referenced lazily via ``RunnerRef`` so the main process never
eager-imports torch / a multi-process launcher.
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
from profiling.kernels._collective import COLLECTIVE_METHOD
from profiling.runners.comm._multinode import local_rank_count

KIND: str = "all_reduce"


@dataclass(frozen=True)
class AllReduceArgs(KernelArgs):
    num_gpus: int = arg(unit="GPUs", doc="GPUs in the group, one rank each.")
    # FULL buffer each rank all-reduces (the whole tensor handed to
    # dist.all_reduce), NOT a reduce-scatter shard. The ring 2(N-1)/N movement is
    # captured in the measured time, so callers pass the complete output size.
    message_size_bytes: int = arg(
        unit="bytes",
        doc="Full buffer each GPU contributes and receives, not a per-GPU shard.",
    )
    dtype: DType = arg(doc="Element type of the buffer. The simulator profiles bf16 only.")
    # Network fabric token (matches Rust `Fabric` serde wire form, e.g.
    # "nvlink"). A row/cache key only — the runner body does not use it.
    fabric: str = arg(
        doc=(
            "Interconnect label, such as nvlink. It keys the row; the run uses "
            "whatever links the reserved GPUs have."
        )
    )


DOC = KernelDoc(
    title="All-reduce",
    summary="Sum one buffer across the GPUs of a tensor-parallel group.",
    description=(
        "Tensor-parallel attention and MLP blocks end with an all-reduce of the "
        "row-parallel projection's output, so every GPU holds the full sum. "
        "message_size_bytes is the full buffer each GPU contributes, not a shard. "
        "Measured on the GPUs of one node, over whatever links connect them."
    ),
    category="Communication",
    formula=(
        "algbw = message_size_bytes / time",
        "busbw = algbw · 2(N − 1) / N, for N = num_gpus",
    ),
    default_metric="busbw_gbps",
    caveats=(
        "busbw is the number to compare with the link: it scales algbw by the "
        "2(N − 1)/N traffic of a ring all-reduce. The NVLink figure in the GPU "
        "catalog counts both directions.",
        "Cost is keyed by bytes, not dtype: rows are measured at bf16, and the "
        "simulator reads an fp8 payload as fewer bytes on the same curve.",
    ),
    method=COLLECTIVE_METHOD,
    reference=None,
)

_BACKEND_DOCS = {
    "nccl": BackendDoc(
        summary="torch.distributed.all_reduce with sum, on the NCCL backend.",
        url="https://github.com/NVIDIA/nccl",
    ),
    "nvshmem": BackendDoc(
        summary=(
            "nvshmem4py reduce with sum over TEAM_WORLD, on symmetric-memory "
            "buffers, so every GPU receives the sum."
        ),
        url="https://github.com/NVIDIA/nvshmem",
    ),
    "vllm_communicator": BackendDoc(
        summary=(
            "CudaCommunicator.all_reduce of a vLLM tensor-parallel group with the engine's "
            "defaults, on [rows, 2048] tensors. vLLM picks the implementation by size: "
            "FlashInfer's all-reduce, its custom all-reduce, a copy through NVLink symmetric "
            "memory, then PyNCCL. The time jumps where the choice changes. Groups other than "
            "the tensor-parallel one always get PyNCCL."
        ),
        url="https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/cuda_communicator.py",
    ),
    "sglang_communicator": BackendDoc(
        summary=(
            "GroupCoordinator.all_reduce of an SGLang process group with the engine's defaults. "
            "SGLang picks the implementation by size. On 8 Blackwell GPUs its custom all-reduce "
            "pushes into the peers' memory up to 8 MiB and pulls by NVLink multicast up to "
            "16 MiB; NCCL takes the rest. The time jumps where the choice changes. A size for "
            "which SGLang takes another kernel inside its own CUDA graphs than the timer can "
            "run has no row."
        ),
        url="https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py",
    ),
    "sglang_communicator_eager": BackendDoc(
        summary=(
            "GroupCoordinator.all_reduce of an SGLang process group as a step outside CUDA graphs "
            "runs it: of the two size tables SGLang keeps, the one for eager calls, at every size. "
            "On 2 Blackwell GPUs its custom all-reduce pushes into the peer's memory up to "
            "16 MiB and NCCL takes the rest, so the time jumps there. Inside a graph SGLang "
            "pushes up to 8 MiB too; from there to 16 MiB it may pull, which has no row."
        ),
        url="https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py",
    ),
    "sglang_nccl": BackendDoc(
        summary=(
            "GroupCoordinator.all_reduce of an SGLang tensor-parallel group whose custom "
            "all-reduce is off, as it is on GPUs without NVLink: torch.distributed.all_reduce "
            "in place, with the NCCL of SGLang's image. NCCL's own log shows the transport of "
            "every connection, and a batch has rows only if all of them match: fabric pcie_p2p "
            "is P2P between the GPUs without NVLink, pcie is SHM through host memory, nvlink "
            "is P2P over NVLink. The row's version note has the connections."
        ),
        url=(
            "https://github.com/sgl-project/sglang/blob/"
            "9d547e19ff519f0d1b964b0b1c014d98dc65caf4/python/sglang/srt/distributed/"
            "parallel_state.py"
        ),
    ),
}

# The backends that run an engine's own communicator.
_ENVS = {
    "vllm_communicator": "vllm_env",
    "sglang_communicator": "sglang_ergo_env",
    "sglang_communicator_eager": "sglang_hy41_env",
    "sglang_nccl": "sglang_env",
}


def _spec(
    backend: str, module_name: str, function_name: str = "profile_all_reduce_batch"
) -> KernelProfilerSpec:
    return KernelProfilerSpec(
        kernel_kind=KIND,
        backend=backend,
        # Comm is size-keyed (fewer bytes at fp8, same bf16 curve) — dtype-agnostic.
        supports=BackendSupport(compute=None),
        # list_native: the runner spawns its rank group once per chunk and loops
        # every size inside, so the worker hands it the whole spec list (no per-shape
        # re-init). function_name points at the batch entry, not the single-spec one.
        runner_ref=RunnerRef(module_name=module_name, function_name=function_name),
        table_name=KIND,
        args_schema=AllReduceArgs,
        metric_family=MetricFamily.COMM,
        subprocess_env=_ENVS.get(backend),
        batch_outlier_policy=BatchOutlierPolicy(),
        # NCCL spreads a group larger than a node over the job's nodes.
        gpu_count_fn=(
            (
                lambda spec: local_rank_count(
                    int(spec["num_gpus"]), str(spec.get("fabric", "nvlink"))
                )
            )
            if backend == "nccl"
            else (lambda spec: int(spec["num_gpus"]))
        ),
        list_native=True,
        row_provenance_ref=(
            RunnerRef(
                module_name="profiling.runners.comm._nccl_transport",
                function_name="row_provenance",
            )
            if backend == "sglang_nccl"
            else None
        ),
        doc=_BACKEND_DOCS[backend],
    )


register(_spec("nccl", "profiling.runners.comm.nccl"))
register(_spec("nvshmem", "profiling.runners.comm.nvshmem"))
register(_spec("vllm_communicator", "profiling.runners.comm.vllm_communicator"))
register(_spec("sglang_communicator", "profiling.runners.comm.sglang_communicator"))
register(
    _spec(
        "sglang_communicator_eager",
        "profiling.runners.comm.sglang_communicator",
        "profile_all_reduce_outside_graphs_batch",
    )
)
register(_spec("sglang_nccl", "profiling.runners.comm.sglang_nccl"))
