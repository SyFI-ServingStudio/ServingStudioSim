"""Fixed-count NCCL operations, checked byte for byte and timed by ``_graph``."""

from __future__ import annotations

from profiling.runners.comm._batch import all_error, run_comm_batch
from profiling.runners.comm._graph import collective_time_ms
from profiling.runners.comm._launcher import TorchMpLauncher


def profile_fixed_collective_batch(kwargs_list):
    if not kwargs_list:
        return []
    world = int(kwargs_list[0]["num_gpus"])
    for spec in kwargs_list:
        if (
            int(spec["num_gpus"]) != world or world < 2 or spec["fabric"] != "nvlink"
            or spec["operation"] not in ("all_to_all", "all_gather", "broadcast")
            or int(spec["bytes_per_peer"]) <= 0
        ):
            return all_error(len(kwargs_list), f"invalid fixed collective group or payload: {spec}")
    return run_comm_batch(TorchMpLauncher(world), _per_rank, kwargs_list)


def _block(torch, count, source, destination):
    # A distinct reproducible byte stream for every logical source/destination.
    generator = torch.Generator(device="cuda").manual_seed((source << 16) + destination)
    return torch.randint(0, 256, (count,), device="cuda", dtype=torch.uint8, generator=generator)


def _measure(torch, dist, rank, world, spec, first_rank=0):
    count = int(spec["bytes_per_peer"])
    operation = spec["operation"]
    if operation == "all_to_all":
        inputs = torch.cat([_block(torch, count, first_rank + rank, peer) for peer in range(world)])
        output = torch.empty_like(inputs)

        def run() -> None:
            dist.all_to_all_single(output, inputs)

    elif operation == "all_gather":
        inputs = _block(torch, count, first_rank + rank, 0)
        output = torch.empty(count * world, dtype=torch.uint8, device="cuda")

        def run() -> None:
            dist.all_gather_into_tensor(output, inputs)

    else:
        output = _block(torch, count, first_rank + rank, 0)

        def run() -> None:
            dist.broadcast(output, src=0)

    run()
    for peer, received in enumerate(output.split(count)):
        destination = rank if operation == "all_to_all" else 0
        if not torch.equal(received, _block(torch, count, first_rank + peer, destination)):
            raise ValueError(f"rank {rank} received a wrong block from {peer}: {spec}")

    ms = collective_time_ms(torch, run)
    if operation == "broadcast":
        logical_bytes = wire_bytes = count
    else:
        logical_bytes = count * world
        wire_bytes = count * (world - 1)
    return dict(time_ms=ms, algbw_gbps=logical_bytes / ms / 1e6, busbw_gbps=wire_bytes / ms / 1e6)


def _per_rank(*, rank, world_size, specs):
    import torch
    import torch.distributed as dist

    results = [_measure(torch, dist, rank, world_size, spec) for spec in specs]
    return results if rank == 0 else None
