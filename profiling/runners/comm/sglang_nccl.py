"""The NCCL all-reduce of SGLang's process group -- ``all_reduce/sglang_nccl``.

``GroupCoordinator.all_reduce`` (``srt/distributed/parallel_state.py``) looks for a faster
implementation first: its custom all-reduce, FlashInfer's, a PCIe one that is off unless
``SGLANG_ENABLE_PCIE_IPC_ALLREDUCE`` is set. The custom one needs NVLink between all GPUs
(``custom_all_reduce_v2.can_use_custom_all_reduce_v2``). On GPUs that only have PCIe, all of
them decline and the call reduces the tensor in place with ``torch.distributed``.

The runner makes the engine's group with the custom all-reduce off, which on a machine with
NVLink is ``--disable-custom-all-reduce``, and refuses to time a size that would still go
elsewhere. The time comes from the shared multi-GPU timer, so no gap between launches is in it.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.comm._batch import all_error, run_comm_batch
from profiling.runners.comm._graph import collective_time_ms
from profiling.runners.comm._launcher import TorchMpLauncher
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult


def profile_all_reduce_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """All specs share ``num_gpus``: one group of ranks runs them all."""
    if not kwargs_list:
        return []
    num_gpus = int(kwargs_list[0]["num_gpus"])
    if num_gpus < 2:
        return all_error(len(kwargs_list), "all-reduce needs at least 2 GPUs")
    return run_comm_batch(TorchMpLauncher(num_gpus), _per_rank_batch, kwargs_list)


def element_count(message_size_bytes: int, element_size: int) -> int:
    count, rest = divmod(message_size_bytes, element_size)
    if rest or count < 1:
        raise ValueError(
            f"{message_size_bytes} bytes are not a whole number of {element_size}-byte elements"
        )
    return count


def _per_rank_batch(*, rank: int, world_size: int, specs: list[dict]) -> list[dict] | None:
    try:
        import torch
        from sglang.srt.distributed.parallel_state import init_model_parallel_group
    except ImportError as exc:
        raise ProfilerNotImplemented("SGLang is required for its process group") from exc

    group = init_model_parallel_group(
        [list(range(world_size))],
        local_rank=rank,
        backend="nccl",
        use_custom_allreduce=False,
        group_name="tp",
    )
    results: list[dict] = []
    for spec in specs:
        dtype = DType.from_value(spec["dtype"]).torch()
        nbytes = int(spec["message_size_bytes"])
        count = element_count(nbytes, torch.empty(0, dtype=dtype).element_size())
        tensor = torch.full((count,), rank + 1.0, dtype=dtype, device="cuda")
        other = group._resolve_outplace_all_reduce_method(input_=tensor)
        if other is not None:
            raise KernelLaunchFailed(f"SGLang takes {other} for {nbytes} bytes, not NCCL")
        reduced = group.all_reduce(tensor)
        if not bool((reduced == world_size * (world_size + 1) / 2).all()):
            raise KernelLaunchFailed(f"the all-reduce of {nbytes} bytes returned a wrong sum")
        # Each call reduces the last one's output; zeros stay finite.
        tensor.zero_()
        time_ms = collective_time_ms(torch, lambda t=tensor: group.all_reduce(t))
        del tensor, reduced
        algbw_gbps = nbytes / (time_ms / 1000.0) / 1e9
        busbw_gbps = algbw_gbps * 2 * (world_size - 1) / world_size
        results.append({"time_ms": time_ms, "algbw_gbps": algbw_gbps, "busbw_gbps": busbw_gbps})
    group.destroy()
    return results if rank == 0 else None


def row_provenance(**_spec: Any) -> str:
    """Whether the GPUs can read each other's memory. NCCL goes through the host where they
    cannot, and ``fabric`` says ``pcie`` for both."""
    import torch

    peers = torch.cuda.device_count() > 1 and torch.cuda.can_device_access_peer(0, 1)
    return f"GPU peer access {'on' if peers else 'off'}"
