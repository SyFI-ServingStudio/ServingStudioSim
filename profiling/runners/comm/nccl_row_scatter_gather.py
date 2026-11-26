"""NCCL one-root row scatter / gather runner (``row_scatter_gather`` / ``nccl``).

List-native: spawn the ``num_gpus`` rank group once per chunk with
``TorchMpLauncher`` and loop every shape inside it. One call is one
``torch.distributed.batch_isend_irecv`` per rank: the root (rank 0) posts an
isend (scatter) or irecv (gather) for every peer that has rows, each peer posts
the matching irecv/isend, and the grouped ops go out as one NCCL launch. A peer
with zero rows posts nothing. Each shape is checked bit for bit against the
root's Torch row blocks outside timing; the timed loop matches the NCCL
all-reduce runner (CUDA events around ``rep`` back-to-back calls after
``warmup``), keeping the slowest rank's mean.
"""

from __future__ import annotations

from profiling.kernels.row_scatter_gather import spec_error
from profiling.runners.comm._batch import all_error, run_comm_batch
from profiling.runners.comm._launcher import TorchMpLauncher
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult


def profile_row_scatter_gather_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """Profile a homogeneous chunk (one ``num_gpus``) with ONE rank-group spawn."""
    if not kwargs_list:
        return []
    for spec in kwargs_list:
        error = spec_error(spec)
        if error:
            return all_error(len(kwargs_list), error)
    launcher = TorchMpLauncher(int(kwargs_list[0]["num_gpus"]), backend="nccl")
    return run_comm_batch(launcher, _per_rank_batch, kwargs_list)


def peer_offsets(peer_tokens: list[int]) -> list[int]:
    """Row offset of each peer's block in the root's buffer (peer order)."""
    offsets, total = [], 0
    for count in peer_tokens:
        offsets.append(total)
        total += count
    return offsets


def _rows(torch, peer: int, count: int, hidden: int):
    """Peer ``peer``'s deterministic block; any rank can rebuild it for the check."""
    generator = torch.Generator(device="cuda").manual_seed(1000 + peer)
    return (torch.randn((count, hidden), generator=generator, device="cuda") * 2).to(torch.bfloat16)


def _ops(dist, rank: int, direction: str, root_buf, own_buf, peer_tokens: list[int]):
    """This rank's P2P ops for one call; empty when it has nothing to move."""
    if rank == 0:
        op = dist.isend if direction == "scatter" else dist.irecv
        return [
            dist.P2POp(op, root_buf[offset : offset + count], peer + 1)
            for peer, (offset, count) in enumerate(
                zip(peer_offsets(peer_tokens), peer_tokens, strict=True)
            )
            if count > 0
        ]
    if peer_tokens[rank - 1] == 0:
        return []
    op = dist.irecv if direction == "scatter" else dist.isend
    return [dist.P2POp(op, own_buf, 0)]


def _call(dist, ops) -> None:
    if ops:
        for request in dist.batch_isend_irecv(ops):
            request.wait()


def _per_rank_batch(
    *,
    rank: int,
    world_size: int,
    specs: list[dict],
    warmup: int,
    rep: int,
) -> list[dict] | None:
    del world_size
    try:
        import torch
        import torch.distributed as dist
    except ImportError as exc:
        raise ProfilerNotImplemented("torch is required for the NCCL row scatter/gather") from exc

    results: list[dict] = []
    try:
        # Bring the group's communicator up with a collective every rank joins, so
        # the first grouped P2P call (which some ranks skip) never initializes it.
        init = torch.zeros(1, device="cuda")
        dist.all_reduce(init)
        torch.cuda.synchronize()
        for spec in specs:
            peer_tokens = [int(t) for t in spec["peer_tokens"]]
            hidden = int(spec["hidden_size"])
            direction = str(spec["direction"])
            total = sum(peer_tokens)
            blocks = None
            root_buf = own_buf = None
            if rank == 0:
                blocks = [_rows(torch, p, c, hidden) for p, c in enumerate(peer_tokens)]
                root_buf = (
                    torch.cat(blocks)
                    if direction == "scatter"
                    else torch.zeros((total, hidden), dtype=torch.bfloat16, device="cuda")
                )
            else:
                count = peer_tokens[rank - 1]
                own_buf = (
                    torch.zeros((count, hidden), dtype=torch.bfloat16, device="cuda")
                    if direction == "scatter"
                    else _rows(torch, rank - 1, count, hidden)
                )
            ops = _ops(dist, rank, direction, root_buf, own_buf, peer_tokens)

            _call(dist, ops)
            torch.cuda.synchronize()
            if direction == "scatter" and rank != 0:
                expected = _rows(torch, rank - 1, peer_tokens[rank - 1], hidden)
                if not torch.equal(own_buf, expected):
                    raise KernelLaunchFailed(f"scatter delivered wrong rows to rank {rank}")
            if direction == "gather" and rank == 0 and not torch.equal(root_buf, torch.cat(blocks)):
                raise KernelLaunchFailed("gather delivered wrong rows to the root")
            del blocks

            for _ in range(warmup):
                _call(dist, ops)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            dist.barrier()
            start.record()
            for _ in range(rep):
                _call(dist, ops)
            end.record()
            torch.cuda.synchronize()
            slowest = torch.tensor(
                [start.elapsed_time(end) / rep], dtype=torch.float64, device="cuda"
            )
            dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
            time_ms = float(slowest.item())
            del ops, root_buf, own_buf
            torch.cuda.empty_cache()

            seconds = time_ms / 1e3
            moved = total * hidden * 2
            gbps = moved / seconds / 1e9 if seconds > 0 else 0.0
            results.append({"time_ms": time_ms, "algbw_gbps": gbps, "busbw_gbps": gbps})
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc

    return results if rank == 0 else None
