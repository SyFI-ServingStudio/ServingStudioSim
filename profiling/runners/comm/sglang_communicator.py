"""The all-reduce of SGLang's own process group, which picks an implementation by size."""

from __future__ import annotations

import os
from collections.abc import Callable
from functools import partial

from profiling.db.args import DType
from profiling.runners.comm._batch import all_error, run_comm_batch
from profiling.runners.comm._graph import collective_time_ms
from profiling.runners.comm._launcher import TorchMpLauncher
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RefusedTime, RunnerResult


def profile_all_reduce_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """All specs share ``num_gpus``: one group of ranks runs them all."""
    return _profile(kwargs_list, _time_ms)


def profile_all_reduce_outside_graphs_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """The implementation SGLang takes outside its own CUDA graphs, at every size."""
    return _profile(kwargs_list, _time)


def _profile(kwargs_list: list[dict], time_call: Callable[..., float]) -> list[RunnerResult]:
    if not kwargs_list:
        return []
    num_gpus = int(kwargs_list[0]["num_gpus"])
    if num_gpus < 2:
        return all_error(len(kwargs_list), "all-reduce needs at least 2 GPUs")
    return run_comm_batch(
        TorchMpLauncher(num_gpus), partial(_per_rank_batch, time_call=time_call), kwargs_list
    )


def _per_rank_batch(
    *, rank: int, world_size: int, specs: list[dict], time_call: Callable[..., float]
) -> list[dict] | None:
    # SGLang asks the driver whether the GPUs reach each other, instead of starting a process per
    # pair to copy a tensor. Either way the answer only turns the custom all-reduce on or off.
    os.environ.setdefault("SGLANG_SKIP_P2P_CHECK", "1")
    try:
        import torch
        from sglang.srt.distributed.parallel_state import init_model_parallel_group
    except ImportError as exc:
        raise ProfilerNotImplemented("SGLang is required for its communicator") from exc

    group = init_model_parallel_group([list(range(world_size))], local_rank=rank, backend="nccl")
    if group.ca_comm is None or group.ca_comm.disabled:
        raise KernelLaunchFailed("SGLang turned its custom all-reduce off on this machine")
    results: list[dict] = []
    for spec in specs:
        dtype = DType.from_value(spec["dtype"]).torch()
        nbytes = int(spec["message_size_bytes"])
        elements, rest = divmod(nbytes, torch.empty(0, dtype=dtype).element_size())
        if rest or not elements:
            raise KernelLaunchFailed(f"{nbytes} bytes are not a whole number of {spec['dtype']}")
        tensor = torch.full((elements,), rank + 1.0, dtype=dtype, device="cuda")
        # SGLang reduces in place where it leaves the message to NCCL.
        reduced = group.all_reduce(tensor.clone())
        if not bool((reduced == world_size * (world_size + 1) / 2).all()):
            raise KernelLaunchFailed("the all-reduce returned a wrong sum")
        del reduced
        time_ms = time_call(torch, group, tensor, nbytes)
        if rank == 0:
            tier = "custom all-reduce" if group.ca_comm.should_custom_ar(tensor) else "NCCL"
            print(f"[all_reduce] {nbytes} bytes: {tier}")
        del tensor
        algbw_gbps = nbytes / (time_ms / 1000.0) / 1e9
        busbw_gbps = algbw_gbps * 2 * (world_size - 1) / world_size
        results.append({"time_ms": time_ms, "algbw_gbps": algbw_gbps, "busbw_gbps": busbw_gbps})
    # The ranks release the custom all-reduce's shared buffers together, while their group exists.
    group.destroy()
    return results if rank == 0 else None


def _time(torch, group, tensor, _nbytes: int) -> float:
    return collective_time_ms(torch, lambda: group.all_reduce(tensor))


def _time_ms(torch, group, tensor, nbytes: int) -> float:
    """SGLang captures its graphs inside ``ca_comm.capture()``, which picks from another size table
    and afterwards registers the captured inputs with the other ranks. The timer captures its own
    graph: a size is only timed if both tables give the same kernel and it needs no such input."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import choose_algo

    in_graph, outside = (
        choose_algo(group.ca_comm.config, nbytes, can_use_graph=graph) for graph in (True, False)
    )
    if in_graph != outside:
        return RefusedTime(f"in a CUDA graph SGLang takes {in_graph}, the timer {outside}")
    return _time(torch, group, tensor, nbytes)
