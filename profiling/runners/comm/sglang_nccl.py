"""The NCCL collectives of SGLang's process group: ``all_reduce/sglang_nccl`` and
``fixed_collective/sglang_nccl``.

``GroupCoordinator.all_reduce`` (``srt/distributed/parallel_state.py``) looks for a faster
implementation first: its custom all-reduce, FlashInfer's, a PCIe one that is off unless
``SGLANG_ENABLE_PCIE_IPC_ALLREDUCE`` is set. The custom one needs NVLink between all GPUs
(``custom_all_reduce_v2.can_use_custom_all_reduce_v2``). On GPUs that only have PCIe, all of
them decline and the call reduces the tensor in place with ``torch.distributed``.

The runner makes the engine's group with the custom all-reduce off, which on a machine with
NVLink is ``--disable-custom-all-reduce``, and refuses to time a size that would still go
elsewhere. ``GroupCoordinator.all_gather_into_tensor`` has no other implementation on NVIDIA
GPUs.

The times come from the shared multi-GPU timer, so no gap between launches is in them. A batch
has rows only when NCCL's log shows the transport that the specs' ``fabric`` names
(``_nccl_transport``).
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.comm._batch import all_error
from profiling.runners.comm._graph import collective_time_ms
from profiling.runners.comm._launcher import TorchMpLauncher
from profiling.runners.comm._nccl_transport import run_on_fabric
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult


def profile_all_reduce_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """All specs share ``num_gpus``: one group of ranks runs them all."""
    if not kwargs_list:
        return []
    num_gpus = int(kwargs_list[0]["num_gpus"])
    if num_gpus < 2:
        return all_error(len(kwargs_list), "all-reduce needs at least 2 GPUs")
    return run_on_fabric(TorchMpLauncher(num_gpus), _all_reduce_batch, kwargs_list)


def element_count(message_size_bytes: int, element_size: int) -> int:
    count, rest = divmod(message_size_bytes, element_size)
    if rest or count < 1:
        raise ValueError(
            f"{message_size_bytes} bytes are not a whole number of {element_size}-byte elements"
        )
    return count


def _group(rank: int, world_size: int) -> tuple[Any, Any]:
    """``(torch, the engine's tensor-parallel group with its custom all-reduce off)``."""
    try:
        import torch
        from sglang.srt.distributed.parallel_state import init_model_parallel_group
    except ImportError as exc:
        raise ProfilerNotImplemented("SGLang is required for its process group") from exc
    return torch, init_model_parallel_group(
        [list(range(world_size))],
        local_rank=rank,
        backend="nccl",
        use_custom_allreduce=False,
        group_name="tp",
    )


def _all_reduce_batch(*, rank: int, world_size: int, specs: list[dict]) -> list[dict] | None:
    torch, group = _group(rank, world_size)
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


def profile_all_gather_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """``fixed_collective`` specs; SGLang gathers through its group and nothing else here."""
    if not kwargs_list:
        return []
    num_gpus = int(kwargs_list[0]["num_gpus"])
    if num_gpus < 2:
        return all_error(len(kwargs_list), "an all-gather needs at least 2 GPUs")
    other = {str(spec["operation"]) for spec in kwargs_list} - {"all_gather"}
    if other:
        return all_error(len(kwargs_list), f"only all_gather runs here, got {sorted(other)}")
    return run_on_fabric(TorchMpLauncher(num_gpus), _all_gather_batch, kwargs_list)


def _all_gather_batch(*, rank: int, world_size: int, specs: list[dict]) -> list[dict] | None:
    torch, group = _group(rank, world_size)
    results: list[dict] = []
    for spec in specs:
        count = element_count(int(spec["bytes_per_peer"]), 1)
        blocks = [source_block(torch, count, source) for source in range(world_size)]
        output = torch.empty(count * world_size, dtype=torch.uint8, device="cuda")
        group.all_gather_into_tensor(output, blocks[rank])
        if not torch.equal(output, torch.cat(blocks)):
            raise KernelLaunchFailed(f"the all-gather of {count} bytes a rank returned wrong bytes")
        own = blocks[rank]
        del blocks
        time_ms = collective_time_ms(
            torch, lambda out=output, own=own: group.all_gather_into_tensor(out, own)
        )
        gathered = count * world_size
        results.append(
            {
                "time_ms": time_ms,
                "algbw_gbps": gathered / time_ms / 1e6,
                "busbw_gbps": (gathered - count) / time_ms / 1e6,
            }
        )
    group.destroy()
    return results if rank == 0 else None


def source_block(torch: Any, count: int, source: int) -> Any:
    generator = torch.Generator(device="cuda").manual_seed(source)
    return torch.randint(0, 256, (count,), dtype=torch.uint8, device="cuda", generator=generator)
