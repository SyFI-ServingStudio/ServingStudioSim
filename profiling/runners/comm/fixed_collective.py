"""Measure one fixed-count NCCL operation per cold-cache CUDA graph replay."""

from __future__ import annotations

import math

from profiling.runners.comm._batch import all_error, run_comm_batch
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


def _measure(torch, dist, rank, world, spec, flush, first_rank=0):
    count = int(spec["bytes_per_peer"])
    operation = spec["operation"]
    if operation == "all_to_all":
        inputs = torch.cat([_block(torch, count, first_rank + rank, peer) for peer in range(world)])
        output = torch.empty_like(inputs)
        run = lambda: dist.all_to_all_single(output, inputs)
    elif operation == "all_gather":
        inputs = _block(torch, count, first_rank + rank, 0)
        output = torch.empty(count * world, dtype=torch.uint8, device="cuda")
        run = lambda: dist.all_gather_into_tensor(output, inputs)
    else:
        output = _block(torch, count, first_rank + rank, 0)
        run = lambda: dist.broadcast(output, src=0)

    run()
    for peer, received in enumerate(output.split(count)):
        destination = rank if operation == "all_to_all" else 0
        if not torch.equal(received, _block(torch, count, first_rank + peer, destination)):
            raise ValueError(f"rank {rank} received a wrong block from {peer}: {spec}")

    ms = cold_collective_ms(torch, dist, run, flush)
    if operation == "broadcast":
        logical_bytes = wire_bytes = count
    else:
        logical_bytes = count * world
        wire_bytes = count * (world - 1)
    return dict(time_ms=ms, algbw_gbps=logical_bytes / ms / 1e6, busbw_gbps=wire_bytes / ms / 1e6)


def cold_collective_ms(torch, dist, run, flush):
    # External event nodes survive capture and exclude both host launch latency
    # and the eviction kernel. The synchronous dist call joins its NCCL stream.
    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    fence = torch.ones(1, device="cuda", dtype=torch.int32)
    dist.all_reduce(fence)  # Initialize the NCCL stream before capture.
    world = dist.get_world_size()
    if fence.item() != world:
        raise ValueError("CUDA rank fence did not see the whole group")
    joined = torch.zeros_like(fence)
    dist.barrier()
    with torch.cuda.graph(graph):
        flush.add_(1)
        # Align the ranks after eviction so its cross-rank skew is outside timing.
        fence.fill_(1)
        dist.all_reduce(fence)
        start.record()
        run()
        end.record()
        joined.add_(fence)

    samples = []
    for _ in range(13):
        graph.replay()
        torch.cuda.current_stream().synchronize()
        samples.append(start.elapsed_time(end))
    if joined.item() != world * len(samples) or not all(math.isfinite(s) and s > 0 for s in samples):
        raise ValueError(f"invalid captured rank fence or local CUDA event interval: {samples}")
    times = torch.tensor(samples[2:], device="cuda", dtype=torch.float64)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    return times.median().item()


def _per_rank(*, rank, world_size, specs, warmup, rep):
    import torch
    import torch.distributed as dist

    from profiling.profilers.cupti_kernel_profiler import default_l2_flush_bytes

    size = max(256 << 20, default_l2_flush_bytes(rank))
    flush = torch.randint(0, 256, (size,), device="cuda", dtype=torch.uint8)
    results = [_measure(torch, dist, rank, world_size, spec, flush) for spec in specs]
    return results if rank == 0 else None
