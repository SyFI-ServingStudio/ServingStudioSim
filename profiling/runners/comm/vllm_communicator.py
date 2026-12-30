"""The all-reduce of vLLM's own communicator, which picks an implementation by size."""

from __future__ import annotations

from profiling.db.args import DType
from profiling.runners.comm._batch import all_error, run_comm_batch
from profiling.runners.comm._graph import collective_time_ms
from profiling.runners.comm._launcher import VllmTpGroupLauncher
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult

# vLLM reduces [rows, hidden] tensors; the FlashInfer tier takes no other shape.
_ROW_ELEMENTS = 2048


def profile_all_reduce_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """All specs share ``num_gpus``: one group of ranks runs them all."""
    if not kwargs_list:
        return []
    num_gpus = int(kwargs_list[0]["num_gpus"])
    if num_gpus < 2:
        return all_error(len(kwargs_list), "all-reduce needs at least 2 GPUs")
    return run_comm_batch(VllmTpGroupLauncher(num_gpus), _per_rank_batch, kwargs_list)


def _per_rank_batch(*, rank: int, world_size: int, specs: list[dict]) -> list[dict] | None:
    try:
        import torch
        from vllm.distributed import get_tp_group
    except ImportError as exc:
        raise ProfilerNotImplemented("vLLM is required for its communicator") from exc

    group = get_tp_group()
    communicator = group.device_communicator
    results: list[dict] = []
    for spec in specs:
        dtype = DType.from_value(spec["dtype"]).torch()
        row_bytes = _ROW_ELEMENTS * torch.empty(0, dtype=dtype).element_size()
        rows, rest = divmod(int(spec["message_size_bytes"]), row_bytes)
        if rest or not rows:
            raise KernelLaunchFailed(f"message_size_bytes must be a multiple of {row_bytes}")
        tensor = torch.full((rows, _ROW_ELEMENTS), rank + 1.0, dtype=dtype, device="cuda")
        reduced = communicator.all_reduce(tensor)
        if not bool((reduced == world_size * (world_size + 1) / 2).all()):
            raise KernelLaunchFailed("the all-reduce returned a wrong sum")
        del reduced
        time_ms = collective_time_ms(torch, lambda t=tensor: communicator.all_reduce(t))
        if rank == 0:
            print(f"[all_reduce] {rows * row_bytes} bytes: {_tier(communicator, tensor)}")
        del tensor
        algbw_gbps = rows * row_bytes / (time_ms / 1000.0) / 1e9
        busbw_gbps = algbw_gbps * 2 * (world_size - 1) / world_size
        results.append({"time_ms": time_ms, "algbw_gbps": algbw_gbps, "busbw_gbps": busbw_gbps})
    return results if rank == 0 else None


def _tier(communicator, tensor) -> str:
    """The implementation the communicator took, asked of its own tiers in its order."""
    fused, custom = communicator.fi_ar_comm, communicator.ca_comm
    symmetric = communicator.symm_mem_comm
    if fused is not None and not fused.disabled and fused.should_use_fi_ar(tensor):
        return "FlashInfer"
    if custom is not None and not custom.disabled and custom.should_custom_ar(tensor):
        return "custom all-reduce"
    if symmetric is not None and symmetric.should_use_symm_mem(tensor):
        return "symmetric memory"
    return "PyNCCL"
