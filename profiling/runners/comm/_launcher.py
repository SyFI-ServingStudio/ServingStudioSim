"""Multi-GPU launcher helpers for comm runners.

Comm runners choose their launcher inside the runner file. L1b only reserves a
GPU chunk and calls the runner through the execution backend.
"""

from __future__ import annotations

import os
import socket
import traceback
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented


class MultiGpuLauncher(ABC):
    """K GPUs -> run a per-rank function -> return rank-0 timing payload."""

    def __init__(self, num_gpus: int):
        if num_gpus < 1:
            raise ValueError("num_gpus must be >= 1")
        self.num_gpus = num_gpus

    def _reserve_port(self) -> int:
        """Pick a free rendezvous port and keep it for this launcher's lifetime.

        Ranks take seconds to start, and a port that is only looked up can go to
        another process meanwhile. A socket bound here, never listening, keeps
        the kernel from handing the port out; rank 0's TCPStore can still listen
        on it because both sockets set SO_REUSEADDR.
        """
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        weakref.finalize(self, sock.close)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", 0))
        return int(sock.getsockname()[1])

    @abstractmethod
    def run(self, per_rank_fn: Callable[..., Any], **kwargs) -> Any:
        raise NotImplementedError


class TorchMpLauncher(MultiGpuLauncher):
    """torch.multiprocessing launcher for NCCL collectives and p2p runners."""

    def __init__(
        self,
        num_gpus: int,
        *,
        backend: str = "nccl",
        master_addr: str = "127.0.0.1",
        master_port: int | None = None,
    ):
        super().__init__(num_gpus)
        self.backend = backend
        self.master_addr = master_addr
        self.master_port = master_port or self._reserve_port()

    def run(self, per_rank_fn: Callable[..., Any], **kwargs) -> Any:
        try:
            import torch.multiprocessing as mp
        except ImportError as exc:
            raise ProfilerNotImplemented("torch.multiprocessing is unavailable") from exc

        received, error = _spawn_and_collect(
            mp,
            _torch_mp_entry,
            (
                self.num_gpus,
                self.backend,
                self.master_addr,
                self.master_port,
                per_rank_fn,
                kwargs,
            ),
            self.num_gpus,
        )
        if error is not None:
            raise KernelLaunchFailed(str(error)) from error
        if not received:
            return None
        ok, payload = received[0]
        if not ok:
            raise KernelLaunchFailed(str(payload))
        return payload


class NvshmemLauncher(MultiGpuLauncher):
    """torch.multiprocessing launcher for NVSHMEM (nvshmem4py) collectives.

    NVSHMEM is bootstrapped over a torch.distributed process group (NO MPI): each
    spawned rank joins a `cpu:gloo,cuda:nccl` group, rank 0 mints the NVSHMEM
    `UniqueID` and broadcasts it via `broadcast_object_list`, then every rank
    calls `nvshmem.core.init(..., initializer_method="uid")`. `per_rank_fn` runs
    inside that initialized session; teardown finalizes NVSHMEM and tears the
    group down. Only rank 0's return value is propagated back.
    """

    def __init__(
        self,
        num_gpus: int,
        *,
        master_addr: str = "127.0.0.1",
        master_port: int | None = None,
    ):
        super().__init__(num_gpus)
        self.master_addr = master_addr
        self.master_port = master_port or self._reserve_port()

    def run(self, per_rank_fn: Callable[..., Any], **kwargs) -> Any:
        try:
            import torch.multiprocessing as mp
        except ImportError as exc:
            raise ProfilerNotImplemented("torch.multiprocessing is unavailable") from exc

        received, error = _spawn_and_collect(
            mp,
            _nvshmem_mp_entry,
            (self.num_gpus, self.master_addr, self.master_port, per_rank_fn, kwargs),
            self.num_gpus,
        )
        if error is not None:
            raise KernelLaunchFailed(str(error)) from error
        if not received:
            return None
        ok, payload = received[0]
        if not ok:
            raise KernelLaunchFailed(str(payload))
        return payload


class VllmLauncher(MultiGpuLauncher):
    """Gloo-control launcher for vLLM's direct PyNCCL communicator."""

    def __init__(
        self,
        num_gpus: int,
        *,
        master_addr: str = "127.0.0.1",
        master_port: int | None = None,
    ):
        super().__init__(num_gpus)
        self.master_addr = master_addr
        self.master_port = master_port or self._reserve_port()

    def run(self, per_rank_fn: Callable[..., Any], **kwargs) -> Any:
        return _spawn_vllm_ranks(self, _vllm_mp_entry, "vLLM rank group", per_rank_fn, kwargs)


class VllmTpGroupLauncher(MultiGpuLauncher):
    """Spawn ranks that initialize vLLM's own distributed state and TP group.

    Production callables that look up ``vllm.distributed.get_tp_group()`` (and
    use its ``GroupCoordinator`` for symmetric-memory rendezvous, barriers and
    all-reduce) need the real parallel state, not a bare torch process group.
    Each rank runs ``init_distributed_environment`` plus
    ``initialize_model_parallel(tensor_model_parallel_size=num_gpus)`` under a
    default ``VllmConfig``, then calls ``per_rank_fn(rank=, world_size=, **kwargs)``.
    Only rank 0's return value is propagated; a failing rank's typed error is
    forwarded like ``VllmLauncher``.
    """

    def __init__(
        self,
        num_gpus: int,
        *,
        master_addr: str = "127.0.0.1",
        master_port: int | None = None,
    ):
        super().__init__(num_gpus)
        self.master_addr = master_addr
        self.master_port = master_port or self._reserve_port()

    def run(self, per_rank_fn: Callable[..., Any], **kwargs) -> Any:
        return _spawn_vllm_ranks(
            self, _vllm_tp_group_entry, "vLLM TP rank group", per_rank_fn, kwargs
        )


def _spawn_vllm_ranks(
    launcher: VllmLauncher | VllmTpGroupLauncher,
    entry: Callable[..., None],
    group: str,
    per_rank_fn: Callable[..., Any],
    kwargs: dict[str, Any],
) -> Any:
    """Spawn ``entry`` on every rank and return rank 0's payload.

    A failing rank's typed error is re-raised here, also when ``mp.spawn``
    itself raised.
    """
    try:
        import torch.multiprocessing as mp
    except ImportError as exc:
        raise ProfilerNotImplemented("torch.multiprocessing is unavailable") from exc

    received, error = _spawn_and_collect(
        mp,
        entry,
        (launcher.num_gpus, launcher.master_addr, launcher.master_port, per_rank_fn, kwargs),
        launcher.num_gpus,
    )
    for ok, error_kind, payload in received:
        if not ok:
            _raise_remote_error(error_kind, payload)
    if error is not None:
        raise KernelLaunchFailed(str(error)) from error
    if not received:
        raise KernelLaunchFailed(f"{group} returned no result")
    return received[0][2]


#: How often the parent drains the result queue while its ranks run.
_RESULT_POLL_S = 0.1


def _spawn_and_collect(
    mp: Any,
    entry: Callable[..., None],
    args: tuple[Any, ...],
    nprocs: int,
) -> tuple[list[Any], BaseException | None]:
    """Spawn ``entry(rank, *args, result_queue)`` on ``nprocs`` ranks.

    Returns every item the ranks put on the queue, in arrival order, and the
    error ``join`` raised (``None`` when every rank exited cleanly).

    The queue is drained while the ranks run, never only after they are
    joined: it is an OS pipe, so a rank whose pickled result is larger than
    the pipe buffer (64 KiB on Linux) blocks in ``put`` until somebody reads,
    and a parent that joins first then waits forever on a rank that waits on
    it. A 2720-spec mega MoE chunk (about 130 KB of results) hung that way
    (``wt-dsv41-deepinfer/logs/20261115_15_hang_rootcause``).
    """
    context = mp.get_context("spawn")
    result_queue = context.SimpleQueue()
    received: list[Any] = []

    def drain() -> None:
        while not result_queue.empty():
            received.append(result_queue.get())

    try:
        processes = mp.spawn(entry, args=(*args, result_queue), nprocs=nprocs, join=False)
        while not processes.join(timeout=_RESULT_POLL_S):
            drain()
    except Exception as exc:
        drain()
        return received, exc
    drain()
    return received, None


def _drop_locals(exc: BaseException | None) -> None:
    """Free what a failed runner's frames hold before its rank leaves the group: with a
    captured graph of collectives still alive, ``destroy_process_group`` never returns."""
    while exc is not None:
        traceback.clear_frames(exc.__traceback__)
        exc = exc.__cause__ or exc.__context__


def _vllm_tp_group_entry(
    rank: int,
    world_size: int,
    master_addr: str,
    master_port: int,
    per_rank_fn: Callable[..., Any],
    fn_kwargs: dict[str, Any],
    result_queue,
) -> None:
    os.environ.update(
        {
            "MASTER_ADDR": master_addr,
            "MASTER_PORT": str(master_port),
            "RANK": str(rank),
            "WORLD_SIZE": str(world_size),
            "LOCAL_RANK": str(rank),
        }
    )
    initialized = False
    try:
        import torch

        if not torch.cuda.is_available():
            raise ProfilerNotImplemented("CUDA is required for the vLLM TP group")
        torch.cuda.set_device(rank)
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.distributed.parallel_state import (
            init_distributed_environment,
            initialize_model_parallel,
        )

        with set_current_vllm_config(VllmConfig()):
            init_distributed_environment(
                world_size=world_size,
                rank=rank,
                distributed_init_method=f"tcp://{master_addr}:{master_port}",
                local_rank=rank,
                backend="nccl",
            )
            initialized = True
            initialize_model_parallel(tensor_model_parallel_size=world_size)
            result = per_rank_fn(rank=rank, world_size=world_size, **fn_kwargs)
    except Exception as exc:
        error_kind = "OOMError" if type(exc).__name__ == "OutOfMemoryError" else type(exc).__name__
        result_queue.put((False, error_kind, str(exc)))
        _drop_locals(exc)
        raise
    finally:
        if initialized:
            try:
                from vllm.distributed.parallel_state import (
                    destroy_distributed_environment,
                    destroy_model_parallel,
                )

                destroy_model_parallel()
                destroy_distributed_environment()
            except Exception:
                pass
    if rank == 0:
        result_queue.put((True, "", result))


def _torch_mp_entry(
    rank: int,
    world_size: int,
    backend: str,
    master_addr: str,
    master_port: int,
    per_rank_fn: Callable[..., Any],
    fn_kwargs: dict[str, Any],
    result_queue,
) -> None:
    os.environ.update(
        {
            "MASTER_ADDR": master_addr,
            "MASTER_PORT": str(master_port),
            "RANK": str(rank),
            "WORLD_SIZE": str(world_size),
            "LOCAL_RANK": str(rank),
        }
    )
    try:
        import torch
        import torch.distributed as dist

        if torch.cuda.is_available():
            torch.cuda.set_device(rank)
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        try:
            result = per_rank_fn(rank=rank, world_size=world_size, **fn_kwargs)
        except Exception as exc:
            _drop_locals(exc)
            raise
        finally:
            dist.destroy_process_group()
    except Exception as exc:
        if rank == 0:
            result_queue.put((False, str(exc)))
        raise
    if rank == 0:
        result_queue.put((True, result))


def _nvshmem_mp_entry(
    rank: int,
    world_size: int,
    master_addr: str,
    master_port: int,
    per_rank_fn: Callable[..., Any],
    fn_kwargs: dict[str, Any],
    result_queue,
) -> None:
    os.environ.update(
        {
            "MASTER_ADDR": master_addr,
            "MASTER_PORT": str(master_port),
            "RANK": str(rank),
            "WORLD_SIZE": str(world_size),
            "LOCAL_RANK": str(rank),
        }
    )
    try:
        import nvshmem.core as nc
        import torch
        import torch.distributed as dist
        from cuda.core import Device

        torch.cuda.set_device(rank)
        device = Device(rank)
        device.set_current()
        # gloo carries the CPU UniqueID broadcast; nccl is the CUDA collective backend.
        dist.init_process_group(backend="cpu:gloo,cuda:nccl", rank=rank, world_size=world_size)
        try:
            uid_box = [nc.get_unique_id() if rank == 0 else None]
            dist.broadcast_object_list(uid_box, src=0)
            dist.barrier()
            nc.init(
                device=device,
                uid=uid_box[0],
                rank=rank,
                nranks=world_size,
                initializer_method="uid",
            )
            try:
                result = per_rank_fn(rank=rank, world_size=world_size, **fn_kwargs)
            except Exception as exc:
                _drop_locals(exc)
                raise
            finally:
                nc.finalize()
        finally:
            dist.destroy_process_group()
    except Exception as exc:
        if rank == 0:
            result_queue.put((False, str(exc)))
        raise
    if rank == 0:
        result_queue.put((True, result))


def _vllm_mp_entry(
    rank: int,
    world_size: int,
    master_addr: str,
    master_port: int,
    per_rank_fn: Callable[..., Any],
    fn_kwargs: dict[str, Any],
    result_queue,
) -> None:
    os.environ.update(
        {
            "MASTER_ADDR": master_addr,
            "MASTER_PORT": str(master_port),
            "RANK": str(rank),
            "WORLD_SIZE": str(world_size),
            "LOCAL_RANK": str(rank),
        }
    )
    communicator = None
    try:
        import torch
        import torch.distributed as dist
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        # PyNCCL wraps the NCCL library, which runs on any CUDA GPU.
        if not torch.cuda.is_available():
            raise ProfilerNotImplemented("CUDA is required for vLLM PyNCCL")
        torch.cuda.set_device(rank)

        dist.init_process_group("gloo", rank=rank, world_size=world_size)
        communicator = PyNcclCommunicator(dist.group.WORLD, torch.device(f"cuda:{rank}"))
        if not communicator.available or communicator.disabled:
            raise ProfilerNotImplemented("vLLM PyNcclCommunicator is unavailable")
        result = per_rank_fn(
            rank=rank,
            world_size=world_size,
            communicator=communicator,
            **fn_kwargs,
        )
        dist.barrier()
    except Exception as exc:
        error_kind = "OOMError" if type(exc).__name__ == "OutOfMemoryError" else type(exc).__name__
        result_queue.put((False, error_kind, str(exc)))
        _drop_locals(exc)
        raise
    finally:
        if communicator is not None:
            communicator.destroy()
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass
    if rank == 0:
        result_queue.put((True, "", result))


def _raise_remote_error(error_kind: str, message: str) -> None:
    from profiling.runners.exceptions import OOMError

    if error_kind == "ProfilerNotImplemented":
        raise ProfilerNotImplemented(message)
    if error_kind == "OOMError":
        raise OOMError(message)
    if error_kind == "ValueError":
        raise ValueError(message)
    raise KernelLaunchFailed(message)
