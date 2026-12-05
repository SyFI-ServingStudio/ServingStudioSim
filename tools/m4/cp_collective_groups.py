"""Eight-rank validation runner for all-to-all on disjoint TP groups.

The campaign mounts this file into a scratch profiler. Data from this runner
is only written to the validation DB. The ordinary fixed_collective runner
continues to measure one group.
"""
from __future__ import annotations

from profiling.runners.comm._batch import run_comm_batch
from profiling.runners.comm._launcher import TorchMpLauncher
from profiling.runners.comm.fixed_collective import _measure


def profile_fixed_collective_batch(kwargs_list):
    return run_comm_batch(TorchMpLauncher(8), _per_rank, kwargs_list)


class _ConcurrentGroups:
    """The timed all-to-all uses one TP group. Timing fences span all eight ranks."""

    def __init__(self, dist, group):
        self._dist = dist
        self._group = group
        self.barrier = dist.barrier
        self.all_reduce = dist.all_reduce
        self.ReduceOp = dist.ReduceOp
        self.get_world_size = dist.get_world_size

    def all_to_all_single(self, output, inputs):
        return self._dist.all_to_all_single(output, inputs, group=self._group)


def _per_rank(*, rank, world_size, specs, warmup, rep):
    import torch
    import torch.distributed as dist

    assert world_size == 8
    groups = {}
    for width in sorted({int(s["num_gpus"]) for s in specs}):
        assert width in (2, 4)
        for first in range(0, world_size, width):
            members = list(range(first, first + width))
            group = dist.new_group(members, backend="nccl")
            if rank in members:
                groups[width] = _ConcurrentGroups(dist, group)
    flush = torch.randint(0, 256, (256 << 20,), device="cuda", dtype=torch.uint8)
    results = []
    for spec in specs:
        width = int(spec["num_gpus"])
        assert spec["operation"] == "all_to_all"
        results.append(_measure(torch, groups[width], rank % width, width, spec, flush, rank // width * width))
    return results if rank == 0 else None
