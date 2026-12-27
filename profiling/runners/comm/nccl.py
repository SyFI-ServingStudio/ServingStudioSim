"""NCCL (torch.distributed) collective runners.

L1a-only, list-native: spawn K ranks via ``TorchMpLauncher`` **once per chunk**,
time each all-reduce size on the rank-0 stream inside the live group, and return
one ``RunnerResult`` per spec. DB writes, JIT policy, and registry routing live
in L1b. Mirrors ``ref/profile/network/allreduce_nccl.py`` for the real kernel
call (``dist.all_reduce``) and the alg/bus bandwidth formulas.

``fabric`` is carried as a row/key field (it pins the cache namespace) but the
runner body does not use it — the physical fabric is whatever the reserved GPU
chunk happens to sit on (intra-node NVLink for this milestone).
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.runners.comm._batch import all_error, run_comm_batch
from profiling.runners.comm._graph import graph_time_ms
from profiling.runners.comm._launcher import TorchMpLauncher
from profiling.runners.comm._multinode import MultiNodeTorchLauncher, spans_nodes
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult


def profile_all_reduce_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """Profile a homogeneous chunk of NCCL all-reduce configs with ONE rank-group
    spawn. All specs share ``num_gpus`` (the chunk is grouped by gpu_count), so
    the launcher is sized from the first spec and reused for every size."""
    if not kwargs_list:
        return []
    num_gpus = int(kwargs_list[0]["num_gpus"])
    if num_gpus < 2:
        return all_error(len(kwargs_list), "all-reduce needs at least 2 GPUs")
    fabric = str(kwargs_list[0].get("fabric", "nvlink"))
    launcher = (
        MultiNodeTorchLauncher(num_gpus, backend="nccl")
        if spans_nodes(num_gpus, fabric)
        else TorchMpLauncher(num_gpus, backend="nccl")
    )
    return run_comm_batch(launcher, _all_reduce_per_rank_batch, kwargs_list)


def _all_reduce_per_rank_batch(
    *,
    rank: int,
    world_size: int,
    specs: list[dict],
    warmup: int,
    rep: int,
) -> list[dict] | None:
    """Runs inside each spawned rank (torch.distributed already initialized by
    ``TorchMpLauncher``). Loops every size in the live group — allocating/freeing
    per size (the spawn is the amortized cost; alloc is µs and a fresh buffer per
    size avoids perturbing the measured BW). No per-size try/except: a failure
    raises out of the whole group so the ranks never desync (see ``_batch``).
    Only rank 0 returns the ordered timing payloads."""
    try:
        import torch
        import torch.distributed as dist
    except ImportError as exc:
        raise ProfilerNotImplemented("torch is required for the NCCL all-reduce runner") from exc

    results: list[dict] = []
    try:
        for spec in specs:
            torch_dtype = DType.from_value(spec["dtype"]).torch()
            element_size = torch.tensor([], dtype=torch_dtype).element_size()
            num_elements = max(1, int(spec["message_size_bytes"]) // element_size)
            actual_bytes = num_elements * element_size
            tensor = torch.randn(num_elements, dtype=torch_dtype, device="cuda")

            for _ in range(warmup):
                dist.all_reduce(tensor)
            torch.cuda.synchronize()

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            dist.barrier()
            start.record()
            for _ in range(rep):
                dist.all_reduce(tensor)
            end.record()
            torch.cuda.synchronize()
            time_ms = start.elapsed_time(end) / rep

            del tensor  # free this size before the next alloc

            latency_s = time_ms / 1000.0
            algbw_gbps = (actual_bytes / latency_s) / 1e9 if latency_s > 0 else 0.0
            # Ring all-reduce moves 2(N-1)/N of the payload across the bus.
            busbw_gbps = algbw_gbps * 2 * (world_size - 1) / world_size
            results.append({"time_ms": time_ms, "algbw_gbps": algbw_gbps, "busbw_gbps": busbw_gbps})
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc

    if rank != 0:
        return None
    return results


def profile_nccl_broadcast_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """Profile a homogeneous chunk of NCCL broadcast sizes (root = rank 0) with ONE
    rank-group spawn, like ``profile_all_reduce_batch``."""
    if not kwargs_list:
        return []
    num_gpus = int(kwargs_list[0]["num_gpus"])
    if num_gpus < 2:
        return all_error(len(kwargs_list), "broadcast needs at least 2 GPUs")
    launcher = TorchMpLauncher(num_gpus, backend="nccl")
    return run_comm_batch(launcher, _broadcast_per_rank_batch, kwargs_list)


def _broadcast_payload(torch, num_bytes: int):
    """The root's deterministic buffer; every rank can rebuild it for the check."""
    generator = torch.Generator(device="cuda").manual_seed(0x5EED + num_bytes)
    return torch.randint(
        0, 256, (num_bytes,), generator=generator, dtype=torch.uint8, device="cuda"
    )


def _broadcast_per_rank_batch(
    *,
    rank: int,
    world_size: int,
    specs: list[dict],
    warmup: int,
    rep: int,
) -> list[dict] | None:
    """Runs inside each spawned rank. Per size: check bit-exact delivery of the
    root's buffer once (outside timing), then time the broadcast under CUDA-graph
    replay (``_graph``) and keep the slowest rank's mean (the root's send can
    retire before the last receiver has its copy). Graph replay keeps the eager
    host launch cost (14-26 us per call, varying run to run) out of small sizes."""
    del world_size, warmup, rep
    try:
        import torch
        import torch.distributed as dist
    except ImportError as exc:
        raise ProfilerNotImplemented("torch is required for the NCCL broadcast runner") from exc

    results: list[dict] = []
    try:
        for spec in specs:
            torch_dtype = DType.from_value(spec["dtype"]).torch()
            element_size = torch.tensor([], dtype=torch_dtype).element_size()
            num_elements = max(1, int(spec["message_size_bytes"]) // element_size)
            actual_bytes = num_elements * element_size

            if rank == 0:
                raw = _broadcast_payload(torch, actual_bytes)
            else:
                raw = torch.zeros(actual_bytes, dtype=torch.uint8, device="cuda")
            tensor = raw.view(torch_dtype)
            dist.broadcast(tensor, src=0)
            torch.cuda.synchronize()
            if rank != 0:
                expected = _broadcast_payload(torch, actual_bytes)
                if not torch.equal(raw, expected):
                    raise KernelLaunchFailed(
                        f"broadcast of {actual_bytes} B delivered wrong bytes on rank {rank}"
                    )
                del expected

            time_ms = graph_time_ms(torch, lambda t=tensor: dist.broadcast(t, src=0), actual_bytes)

            del tensor, raw
            torch.cuda.empty_cache()

            latency_s = time_ms / 1000.0
            algbw_gbps = (actual_bytes / latency_s) / 1e9 if latency_s > 0 else 0.0
            # Every non-root GPU receives the whole buffer once: busbw == algbw.
            results.append({"time_ms": time_ms, "algbw_gbps": algbw_gbps, "busbw_gbps": algbw_gbps})
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc

    if rank != 0:
        return None
    return results


def profile_nccl_reduce_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """Profile a homogeneous chunk of NCCL sum-reduce sizes (root = rank 0) with
    ONE rank-group spawn, like ``profile_nccl_broadcast_batch``."""
    if not kwargs_list:
        return []
    num_gpus = int(kwargs_list[0]["num_gpus"])
    if num_gpus < 2:
        return all_error(len(kwargs_list), "reduce needs at least 2 GPUs")
    launcher = TorchMpLauncher(num_gpus, backend="nccl")
    return run_comm_batch(launcher, _reduce_per_rank_batch, kwargs_list)


_REDUCE_CHECK_CHUNK = 1 << 26


def _reduce_values(torch, start: int, stop: int, rank: int):
    """Rank ``rank``'s deterministic values for elements ``[start, stop)``:
    integers in [0, 8), so the sum over up to 8 ranks (< 64) is exact in bf16
    and the root's check can be bitwise. Built chunk by chunk so an 8 GiB buffer
    needs no full-size int64 index."""
    index = torch.arange(start, stop, dtype=torch.int64, device="cuda")
    return (index * 31 + rank * 7) % 8


def _fill_reduce_payload(torch, tensor, rank: int) -> None:
    for start in range(0, tensor.numel(), _REDUCE_CHECK_CHUNK):
        stop = min(tensor.numel(), start + _REDUCE_CHECK_CHUNK)
        tensor[start:stop] = _reduce_values(torch, start, stop, rank).to(tensor.dtype)


def _reduce_sum_is_exact(torch, tensor, world_size: int) -> bool:
    for start in range(0, tensor.numel(), _REDUCE_CHECK_CHUNK):
        stop = min(tensor.numel(), start + _REDUCE_CHECK_CHUNK)
        expected = sum(_reduce_values(torch, start, stop, peer) for peer in range(world_size))
        if not torch.equal(tensor[start:stop].to(torch.int64), expected):
            return False
    return True


def _reduce_per_rank_batch(
    *,
    rank: int,
    world_size: int,
    specs: list[dict],
    warmup: int,
    rep: int,
) -> list[dict] | None:
    """Runs inside each spawned rank. Per size: check that the root holds the
    exact sum of every rank's buffer once (outside timing), then time the reduce
    under CUDA-graph replay (``_graph``) on a zeroed buffer (the in-place sum
    would otherwise grow every replay) and keep the slowest rank's mean."""
    del warmup, rep
    try:
        import torch
        import torch.distributed as dist
    except ImportError as exc:
        raise ProfilerNotImplemented("torch is required for the NCCL reduce runner") from exc

    results: list[dict] = []
    try:
        for spec in specs:
            torch_dtype = DType.from_value(spec["dtype"]).torch()
            element_size = torch.tensor([], dtype=torch_dtype).element_size()
            num_elements = max(1, int(spec["message_size_bytes"]) // element_size)
            actual_bytes = num_elements * element_size

            tensor = torch.empty(num_elements, dtype=torch_dtype, device="cuda")
            _fill_reduce_payload(torch, tensor, rank)
            dist.reduce(tensor, dst=0, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize()
            if rank == 0 and not _reduce_sum_is_exact(torch, tensor, world_size):
                raise KernelLaunchFailed(
                    f"reduce of {actual_bytes} B delivered a wrong sum on the root"
                )
            tensor.zero_()

            time_ms = graph_time_ms(
                torch,
                lambda t=tensor: dist.reduce(t, dst=0, op=dist.ReduceOp.SUM),
                actual_bytes,
            )

            del tensor
            torch.cuda.empty_cache()

            latency_s = time_ms / 1000.0
            algbw_gbps = (actual_bytes / latency_s) / 1e9 if latency_s > 0 else 0.0
            # Every non-root GPU sends its whole buffer once: busbw == algbw.
            results.append({"time_ms": time_ms, "algbw_gbps": algbw_gbps, "busbw_gbps": algbw_gbps})
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc

    if rank != 0:
        return None
    return results


def profile_all_gather_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """Profile a homogeneous chunk of NCCL all-gather configs with one rank-group
    spawn (as ``profile_all_reduce_batch``). ``message_size_bytes`` is the full
    gathered buffer; each rank contributes ``1 / num_gpus`` of it."""
    if not kwargs_list:
        return []
    num_gpus = int(kwargs_list[0]["num_gpus"])
    if num_gpus < 2:
        return all_error(len(kwargs_list), "all-gather needs at least 2 GPUs")
    launcher = TorchMpLauncher(num_gpus, backend="nccl")
    return run_comm_batch(launcher, _all_gather_per_rank_batch, kwargs_list)


def profile_reduce_scatter_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """Profile a homogeneous chunk of NCCL reduce-scatter configs with one
    rank-group spawn (as ``profile_all_reduce_batch``). ``message_size_bytes`` is
    the full buffer each rank hands in; each rank keeps ``1 / num_gpus`` of the sum."""
    if not kwargs_list:
        return []
    num_gpus = int(kwargs_list[0]["num_gpus"])
    if num_gpus < 2:
        return all_error(len(kwargs_list), "reduce-scatter needs at least 2 GPUs")
    launcher = TorchMpLauncher(num_gpus, backend="nccl")
    return run_comm_batch(launcher, _reduce_scatter_per_rank_batch, kwargs_list)


def _all_gather_per_rank_batch(
    *,
    rank: int,
    world_size: int,
    specs: list[dict],
    warmup: int,
    rep: int,
) -> list[dict] | None:
    """As ``_all_reduce_per_rank_batch``, timing ``dist.all_gather_into_tensor`` from a
    ``1 / world_size`` shard into the full buffer. The full buffer is
    rounded down to a multiple of ``world_size`` elements so the shards are
    equal; the bandwidths use the bytes actually moved."""
    try:
        import torch
        import torch.distributed as dist
    except ImportError as exc:
        raise ProfilerNotImplemented("torch is required for the NCCL all-gather runner") from exc

    results: list[dict] = []
    try:
        for spec in specs:
            torch_dtype = DType.from_value(spec["dtype"]).torch()
            element_size = torch.tensor([], dtype=torch_dtype).element_size()
            shard_elements = max(1, int(spec["message_size_bytes"]) // element_size // world_size)
            full_elements = shard_elements * world_size
            actual_bytes = full_elements * element_size
            full_buffer = torch.randn(full_elements, dtype=torch_dtype, device="cuda")
            shard = torch.randn(shard_elements, dtype=torch_dtype, device="cuda")

            for _ in range(warmup):
                dist.all_gather_into_tensor(full_buffer, shard)
            torch.cuda.synchronize()

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            dist.barrier()
            start.record()
            for _ in range(rep):
                dist.all_gather_into_tensor(full_buffer, shard)
            end.record()
            torch.cuda.synchronize()
            time_ms = start.elapsed_time(end) / rep

            del full_buffer, shard  # free this size before the next alloc

            latency_s = time_ms / 1000.0
            algbw_gbps = (actual_bytes / latency_s) / 1e9 if latency_s > 0 else 0.0
            # Ring all-gather: each GPU receives the other N-1 shards, (N-1)/N
            # of the full buffer.
            busbw_gbps = algbw_gbps * (world_size - 1) / world_size
            results.append({"time_ms": time_ms, "algbw_gbps": algbw_gbps, "busbw_gbps": busbw_gbps})
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc

    if rank != 0:
        return None
    return results


def _reduce_scatter_per_rank_batch(
    *,
    rank: int,
    world_size: int,
    specs: list[dict],
    warmup: int,
    rep: int,
) -> list[dict] | None:
    """As ``_all_reduce_per_rank_batch``, timing ``dist.reduce_scatter_tensor`` (sum)
    from the full buffer into a ``1 / world_size`` shard. The full buffer is
    rounded down to a multiple of ``world_size`` elements so the shards are
    equal; the bandwidths use the bytes actually moved."""
    try:
        import torch
        import torch.distributed as dist
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "torch is required for the NCCL reduce-scatter runner"
        ) from exc

    results: list[dict] = []
    try:
        for spec in specs:
            torch_dtype = DType.from_value(spec["dtype"]).torch()
            element_size = torch.tensor([], dtype=torch_dtype).element_size()
            shard_elements = max(1, int(spec["message_size_bytes"]) // element_size // world_size)
            full_elements = shard_elements * world_size
            actual_bytes = full_elements * element_size
            full_buffer = torch.randn(full_elements, dtype=torch_dtype, device="cuda")
            shard = torch.randn(shard_elements, dtype=torch_dtype, device="cuda")

            for _ in range(warmup):
                dist.reduce_scatter_tensor(shard, full_buffer)
            torch.cuda.synchronize()

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            dist.barrier()
            start.record()
            for _ in range(rep):
                dist.reduce_scatter_tensor(shard, full_buffer)
            end.record()
            torch.cuda.synchronize()
            time_ms = start.elapsed_time(end) / rep

            del full_buffer, shard  # free this size before the next alloc

            latency_s = time_ms / 1000.0
            algbw_gbps = (actual_bytes / latency_s) / 1e9 if latency_s > 0 else 0.0
            # Ring reduce-scatter: each GPU sends the other N-1 shards, (N-1)/N
            # of the full buffer.
            busbw_gbps = algbw_gbps * (world_size - 1) / world_size
            results.append({"time_ms": time_ms, "algbw_gbps": algbw_gbps, "busbw_gbps": busbw_gbps})
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc

    if rank != 0:
        return None
    return results
