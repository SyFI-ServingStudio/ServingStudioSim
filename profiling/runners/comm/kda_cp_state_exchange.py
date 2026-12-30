"""KDA context-parallel state exchange runner (``kda_cp_state_exchange`` / ``symm_mem_tree``).

List-native: one ``TorchMpLauncher`` rank group per chunk (one ``num_gpus``),
every shape looped inside it. One call is the tree scan of
``profiling.kernels.kda_cp_state_exchange``: per round, peer-view copies of the
running ``(Q, B)`` into rank ``r + d``'s receive slot and a flag raise
(``_symm_flags``), a flag wait, and the composition as ``torch.baddbmm`` /
``torch.bmm`` with TF32 allowed; then the inclusive ``B`` to rank ``r + 1``.

Each shape is checked against an fp64 sequential scan of every rank's maps
(gathered with NCCL outside timing). ``_graph`` times it; every captured call has its own
receive slots.
"""

from __future__ import annotations

import itertools

from profiling.db.args import DType
from profiling.kernels.kda_cp_state_exchange import (
    busiest_rank_bytes,
    spec_error,
    tree_distances,
)
from profiling.runners.comm._batch import all_error, run_comm_batch
from profiling.runners.comm._graph import GRAPH_CALLS, collective_time_ms
from profiling.runners.comm._launcher import TorchMpLauncher
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult

#: TF32 compositions against the fp64 sequential scan (measured 4.3e-4 at H=64, W=8).
_MAX_REL_ERR = 1e-2


def profile_kda_cp_state_exchange_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """Profile a homogeneous chunk (one ``num_gpus``) with ONE rank-group spawn."""
    if not kwargs_list:
        return []
    for spec in kwargs_list:
        error = spec_error(spec)
        if error:
            return all_error(len(kwargs_list), error)
    launcher = TorchMpLauncher(int(kwargs_list[0]["num_gpus"]), backend="nccl")
    return run_comm_batch(launcher, _per_rank_batch, kwargs_list)


def compose(torch, q_prev, b_prev, q, b, *, need_q: bool, out_q=None, out_b=None):
    """The map ``x -> (x @ q_prev + b_prev) @ q + b`` as ``(q_prev @ q, b_prev @ q + b)``;
    the ``Q`` product is skipped when no later round reads it."""
    new_b = torch.baddbmm(b, b_prev, q, out=out_b) if out_b is not None else b_prev @ q + b
    if not need_q:
        return q, new_b
    new_q = torch.bmm(q_prev, q, out=out_q) if out_q is not None else q_prev @ q
    return new_q, new_b


def emulate_tree(torch, qs: list, bs: list) -> list:
    """Run the scan's rounds on host tensors: ``S_in(r)`` for ranks ``1..W-1``.

    Each round every rank sends the pair it holds before composing, exactly
    what the GPU path's peer writes carry."""
    world = len(qs)
    distances = tree_distances(world)
    q, b = list(qs), list(bs)
    for k, d in enumerate(distances):
        sent = list(zip(q, b, strict=True))
        for r in range(d, world):
            q_prev, b_prev = sent[r - d]
            q[r], b[r] = compose(torch, q_prev, b_prev, q[r], b[r], need_q=k < len(distances) - 1)
    return [b[r - 1] for r in range(1, world)]


def _rank_maps(torch, rank: int, heads: int, dim: int, device):
    """Rank ``rank``'s maps: a scaled orthogonal ``Q`` (a decaying chunk map) and a
    unit-scale ``B``."""
    generator = torch.Generator(device=device).manual_seed(1234 + rank)
    q = torch.linalg.qr(torch.randn(heads, dim, dim, device=device, generator=generator))[0]
    b = torch.randn(heads, dim, dim, device=device, generator=generator)
    return (q * 0.9).contiguous(), b


def _per_rank_batch(
    *,
    rank: int,
    world_size: int,
    specs: list[dict],
) -> list[dict] | None:
    try:
        import torch
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        from profiling.runners.comm._symm_flags import bump_kernel, signal_kernel, wait_kernel
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "torch symmetric memory and Triton are required for the KDA CP state exchange"
        ) from exc

    device = torch.device("cuda", rank)
    distances = tree_distances(world_size)
    rounds = len(distances)
    # Per call: one receive slot pair per round, plus the final B.
    slot_shape = (GRAPH_CALLS, rounds + 1, 2)
    largest = max(int(s["num_heads"]) * int(s["head_dim"]) ** 2 for s in specs)
    size = GRAPH_CALLS * (rounds + 1) * 2 * largest
    buffer = symm_mem.empty(size, dtype=torch.float32, device=device)
    handle = symm_mem.rendezvous(buffer, dist.group.WORLD.group_name)
    pad_ptrs = torch.tensor(handle.signal_pad_ptrs, dtype=torch.int64, device=device)
    flags = handle.get_signal_pad(rank, (rounds + 1,), dtype=torch.uint32)
    epoch = torch.zeros(1, dtype=torch.int32, device=device)

    def reset():
        torch.cuda.synchronize()
        dist.barrier()
        flags.zero_()
        epoch.zero_()
        torch.cuda.synchronize()
        dist.barrier()

    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    results: list[dict] = []
    try:
        for spec in specs:
            heads, dim = int(spec["num_heads"]), int(spec["head_dim"])
            shape = (*slot_shape, heads, dim, dim)
            slots = buffer[: GRAPH_CALLS * (rounds + 1) * 2 * heads * dim * dim].view(shape)
            peers = {
                peer: handle.get_buffer(peer, shape, torch.float32)
                for peer in range(world_size)
                if peer != rank
            }
            q_own, b_own = _rank_maps(torch, rank, heads, dim, device)
            running_q = [torch.empty(heads, dim, dim, device=device) for _ in distances]
            running_b = [torch.empty(heads, dim, dim, device=device) for _ in distances]
            out = torch.empty(GRAPH_CALLS, heads, dim, dim, device=device)

            def call(i: int) -> None:
                bump_kernel[(1,)](epoch)
                q, b = q_own, b_own
                for k, d in enumerate(distances):
                    if rank + d < world_size:
                        peers[rank + d][i, k, 0].copy_(q)
                        peers[rank + d][i, k, 1].copy_(b)
                        signal_kernel[(1,)](pad_ptrs, rank + d, k, epoch)
                    if rank >= d:
                        wait_kernel[(1,)](flags, k, epoch)
                        q, b = compose(
                            torch,
                            slots[i, k, 0],
                            slots[i, k, 1],
                            q,
                            b,
                            need_q=k < rounds - 1,
                            out_q=running_q[k],
                            out_b=running_b[k],
                        )
                if rank + 1 < world_size:
                    peers[rank + 1][i, rounds, 1].copy_(b)
                    signal_kernel[(1,)](pad_ptrs, rank + 1, rounds, epoch)
                if rank >= 1:
                    wait_kernel[(1,)](flags, rounds, epoch)
                    out[i].copy_(slots[i, rounds, 1])

            slot = itertools.count()

            def run_once() -> None:
                call(next(slot) % GRAPH_CALLS)

            reset()
            run_once()
            torch.cuda.synchronize()
            _check(torch, dist, rank, world_size, q_own, b_own, out[0])

            time_ms = collective_time_ms(torch, run_once)
            reset()

            moved = busiest_rank_bytes(world_size, heads, dim, DType.from_value(spec["dtype"]))
            bandwidth = moved / (time_ms / 1e3) / 1e9 if time_ms > 0 else 0.0
            results.append({"time_ms": time_ms, "algbw_gbps": bandwidth, "busbw_gbps": bandwidth})
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32

    if rank != 0:
        return None
    return results


def _check(torch, dist, rank, world_size, q_own, b_own, s_in) -> None:
    """``s_in`` (this rank's received state) against the fp64 sequential scan of
    every rank's maps; a failing rank fails the whole group."""
    qs = [torch.empty_like(q_own) for _ in range(world_size)]
    bs = [torch.empty_like(b_own) for _ in range(world_size)]
    dist.all_gather(qs, q_own)
    dist.all_gather(bs, b_own)
    error = torch.zeros(1, dtype=torch.float64, device=q_own.device)
    if rank >= 1:
        state = torch.zeros_like(bs[0], dtype=torch.float64)
        for j in range(rank):
            state = state @ qs[j].double() + bs[j].double()
        error[0] = (s_in.double() - state).norm() / state.norm()
    dist.all_reduce(error, op=dist.ReduceOp.MAX)
    if not float(error.item()) <= _MAX_REL_ERR:
        raise KernelLaunchFailed(
            f"KDA CP state exchange: relative error {float(error.item()):.3e} over "
            f"{world_size} ranks exceeds {_MAX_REL_ERR}"
        )
