"""Runner for ``copy_engine_batch``: one ``cuMemcpyBatchAsync`` of N pieces of P bytes.

The timed call is the KV pool mover's (``pp-impl/ssengine/kvpool/mover.py``
``Driver.batch``): ``cuMemcpyBatchAsync`` fetched at its CUDA 12.8 ABI through
``cuGetProcAddress``, one ``CUmemcpyAttributes`` (``srcAccessOrder = STREAM``)
for every copy, on a non-default stream. The driver binding below is a thin
ctypes call of that public driver entry point, not copied engine code.

List-native: a chunk allocates its pools once (sized for its largest spec),
enables peer access once, and measures every spec inside. Each spec places its
pieces at random distinct page-aligned slots of the pools (as a paged KV cache
scatters them) on both sides, times what the issuer waits (host clock from the
call until the stream is synchronized; median of reps, then the median of
three passes over the chunk's specs), then checks a fresh
batch byte-exact on a sample of pieces with torch, outside timing.

Host pools mirror ``ssengine/kvpool/backends.py`` ``HostTier``: anonymous
memory bound to the GPU's NUMA node before the first touch (checked to be
there), touched, then ``cudaHostRegister`` (portable | mapped).
"""

from __future__ import annotations

import ctypes
import mmap
import time

from profiling.profilers.board import wait_for_full_clock
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import CommMetrics, RunnerResult

WARMUP = 3
MIN_REPS = 20
MAX_REPS = 200
MIN_TIMED_S = 0.1  # keep repeating past MIN_REPS until this much time was timed
PAGE = 4096
PASSES = 3  # passes over the chunk's specs; a spec's time is the median of its passes
CHECK_PIECES = 64  # pieces checked byte-exact after timing
MPOL_BIND = 2
SYS_MBIND = 237  # x86_64
NODE_RESERVE_BYTES = (
    50 * 10**9
)  # left free on the node: memguard's 50 GB headroom (backends.TOUCH_RESERVE_GB)
PEER_ROUTES = ("peer_pull", "peer_push")
ROUTES = (*PEER_ROUTES, "h2d", "d2h")


class _Driver:
    """``cuMemcpyBatchAsync`` (CUDA 12.8 ABI) via ctypes, as the mover calls it."""

    def __init__(self):
        try:
            from cuda.bindings import driver
        except ImportError as exc:  # pragma: no cover - env problem
            raise ProfilerNotImplemented("cuda-python (cuda.bindings) is required") from exc
        err, fn, _status = driver.cuGetProcAddress(
            b"cuMemcpyBatchAsync",
            12080,
            driver.CUdriverProcAddress_flags.CU_GET_PROC_ADDRESS_DEFAULT,
        )
        if err != driver.CUresult.CUDA_SUCCESS or not int(fn):
            raise ProfilerNotImplemented(f"cuMemcpyBatchAsync (CUDA 12.8 ABI) not available: {err}")
        vp, sz = ctypes.c_void_p, ctypes.c_size_t
        self._batch = ctypes.CFUNCTYPE(ctypes.c_int, vp, vp, vp, sz, vp, vp, sz, vp, vp)(int(fn))
        # CUmemcpyAttributes: srcAccessOrder STREAM (1), no location hints, no flags.
        self._attr = (ctypes.c_uint32 * 6)(1, 0, 0, 0, 0, 0)
        self._attr_idx = (ctypes.c_size_t * 1)(0)

    def batch(self, stream: int, src, dst, lens) -> None:
        """One call copying src[i] -> dst[i], lens[i] bytes (contiguous int64 numpy arrays)."""
        fail = ctypes.c_size_t(0)
        rc = self._batch(
            dst.ctypes.data,
            src.ctypes.data,
            lens.ctypes.data,
            len(lens),
            ctypes.addressof(self._attr),
            ctypes.addressof(self._attr_idx),
            1,
            ctypes.byref(fail),
            stream,
        )
        if rc:
            raise KernelLaunchFailed(
                f"cuMemcpyBatchAsync of {len(lens)} copies: CUresult {rc} at {fail.value}"
            )


def _gpu_numa_node(device: int) -> int | None:
    import torch

    props = torch.cuda.get_device_properties(device)
    bus = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    try:
        with open(f"/sys/bus/pci/devices/{bus}/numa_node") as f:
            node = int(f.read().strip())
    except (OSError, ValueError):
        return None
    return node if node >= 0 else None


def _node_reclaimable_bytes(node: int) -> int:
    """MemFree plus the clean file pages of NUMA node ``node``: what a bound fault can take there
    without touching anyone's anonymous or shared memory (``backends.node_reclaimable_gb``)."""
    kb = {}
    with open(f"/sys/devices/system/node/node{node}/meminfo") as f:
        for line in f:
            p = line.split()  # Node <n> <key>: <kB> kB
            kb[p[2].rstrip(":")] = int(p[3])
    clean = (
        kb.get("Active(file)", 0)
        + kb.get("Inactive(file)", 0)
        - kb.get("Dirty", 0)
        - kb.get("Writeback", 0)
    )
    return (kb.get("MemFree", 0) + max(clean, 0)) * 1024


def _resident_bytes(ptr: int, nbytes: int) -> dict[int, int]:
    """Bytes of the mappings starting in [ptr, ptr + nbytes) by NUMA node (``numa_maps``)."""
    out: dict[int, int] = {}
    with open("/proc/self/numa_maps") as f:
        for line in f:
            p = line.split()
            if not p or not ptr <= int(p[0], 16) < ptr + nbytes:
                continue
            kb = next((int(x.split("=")[1]) for x in p if x.startswith("kernelpagesize_kB=")), 4)
            for x in p:
                if x.startswith("N") and "=" in x and x[1 : x.index("=")].isdigit():
                    node = int(x[1 : x.index("=")])
                    out[node] = out.get(node, 0) + int(x.split("=")[1]) * kb * 1024
    return out


class _HostPool:
    """Pinned host bytes on ``device``'s NUMA node, as ``HostTier`` makes them.

    Anonymous memory, bound to the node (the ``mbind`` system call: the profiler image has no
    libnuma) after checking that the node's free and clean file pages cover it, touched, then
    ``cudaHostRegister`` (portable | mapped). The pages are checked to be on the node; a pool
    that is not fails its specs rather than measure another placement."""

    def __init__(self, nbytes: int, device: int):
        import numpy as np
        from cuda.bindings import runtime as rt

        self.nbytes = -(-nbytes // (2 << 20)) * (2 << 20)
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_long,
        ]
        libc.syscall.restype = ctypes.c_long
        self._libc = libc
        self.node = _gpu_numa_node(device)
        if self.node is not None:
            room = _node_reclaimable_bytes(self.node)
            if room < self.nbytes + NODE_RESERVE_BYTES:
                raise KernelLaunchFailed(
                    f"NUMA node {self.node} has {room / 2**30:.1f} GiB free or reclaimable, "
                    f"the pool needs {self.nbytes / 2**30:.1f} GiB + "
                    f"{NODE_RESERVE_BYTES / 1e9:.0f} GB headroom"
                )
        ptr = libc.mmap(
            None,
            self.nbytes,
            mmap.PROT_READ | mmap.PROT_WRITE,
            mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
            -1,
            0,
        )
        if ptr in (None, ctypes.c_void_p(-1).value):
            raise KernelLaunchFailed(f"mmap({self.nbytes}) failed: errno {ctypes.get_errno()}")
        self.ptr = int(ptr)
        if self.node is not None:
            words = self.node // 64 + 1
            mask = (ctypes.c_ulong * words)()
            mask[self.node // 64] = 1 << (self.node % 64)
            rc = libc.syscall(
                SYS_MBIND,
                ctypes.c_void_p(self.ptr),
                ctypes.c_ulong(self.nbytes),
                ctypes.c_int(MPOL_BIND),
                mask,
                ctypes.c_ulong(words * 64 + 1),
                ctypes.c_uint(0),
            )
            if rc != 0:
                err = ctypes.get_errno()
                self._unmap()
                raise KernelLaunchFailed(f"mbind(node {self.node}) failed: errno {err}")
        ctypes.memset(self.ptr, 0, self.nbytes)  # first touch, under the binding above
        if self.node is not None:
            where = _resident_bytes(self.ptr, self.nbytes)
            if set(where) - {self.node}:
                self._unmap()
                raise KernelLaunchFailed(
                    f"host pool pages by node {where}, not all on node {self.node}"
                )
        flags = rt.cudaHostRegisterPortable | rt.cudaHostRegisterMapped
        (err,) = rt.cudaHostRegister(self.ptr, self.nbytes, flags)
        if int(err) != 0:
            self._unmap()
            raise KernelLaunchFailed(f"cudaHostRegister({self.nbytes}) failed: {err}")
        buf = (ctypes.c_uint8 * self.nbytes).from_address(self.ptr)
        self.array = np.ctypeslib.as_array(buf)

    def tensor(self):
        import torch

        return torch.from_numpy(self.array)

    def close(self):
        from cuda.bindings import runtime as rt

        self.array = None
        rt.cudaHostUnregister(self.ptr)
        self._unmap()

    def _unmap(self):
        self._libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self._libc.munmap(self.ptr, self.nbytes)


def _slot_bytes(piece_bytes: int) -> int:
    return -(-piece_bytes // PAGE) * PAGE


def _pool_bytes(spec: dict) -> int:
    """Pool bytes per side for one spec: twice its slots, so its pieces scatter."""
    return 2 * int(spec["num_pieces"]) * _slot_bytes(int(spec["piece_bytes"]))


class _Pools:
    """The chunk's src and dst pools for one route (allocated once per chunk)."""

    def __init__(self, route: str, nbytes: int):
        import torch

        self.route = route
        self.host: _HostPool | None = None
        if route in PEER_ROUTES:
            for i, j in ((0, 1), (1, 0)):
                if not torch.cuda.can_device_access_peer(i, j):
                    raise KernelLaunchFailed(f"GPU {i} cannot access GPU {j} as a peer")
            _enable_peer(0, 1)
            _enable_peer(1, 0)
            # data moves GPU 1 -> GPU 0; pull issues on GPU 0 (receiver), push on GPU 1 (sender)
            src_dev, dst_dev = 1, 0
            self.src = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{src_dev}")
            self.dst = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{dst_dev}")
            self.issuer = dst_dev if route == "peer_pull" else src_dev
            self.src.copy_(
                torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device=f"cuda:{src_dev}")
            )
        else:
            dev = torch.empty(nbytes, dtype=torch.uint8, device="cuda:0")
            self.host = _HostPool(nbytes, 0)
            host = self.host.tensor()[:nbytes]  # the arena rounds up to 2 MiB
            if route == "h2d":
                host.copy_(
                    torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device="cuda:0").cpu()
                )
                self.src, self.dst = host, dev
            else:
                dev.copy_(torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device="cuda:0"))
                self.src, self.dst = dev, host
            self.issuer = 0
        torch.cuda.synchronize(0)
        if route in PEER_ROUTES:
            torch.cuda.synchronize(1)
        self.stream = torch.cuda.Stream(device=self.issuer)

    def close(self):
        self.src = self.dst = None
        if self.host is not None:
            self.host.close()


def _enable_peer(device: int, peer: int) -> None:
    import torch
    from cuda.bindings import runtime as rt

    torch.cuda.set_device(device)
    (err,) = rt.cudaDeviceEnablePeerAccess(peer, 0)
    if err not in (rt.cudaError_t.cudaSuccess, rt.cudaError_t.cudaErrorPeerAccessAlreadyEnabled):
        raise KernelLaunchFailed(f"cudaDeviceEnablePeerAccess({device} -> {peer}): {err}")


def _measure(
    drv: _Driver, pools: _Pools, num_pieces: int, piece_bytes: int, rng, check: bool = True
) -> float:
    """Median ms the issuer waits for one batch; then (``check``) a byte-exact check of a sample."""
    import numpy as np
    import torch

    slot = _slot_bytes(piece_bytes)
    nslots = pools.src.numel() // slot
    if nslots < num_pieces:
        raise KernelLaunchFailed(f"pool of {nslots} slots for {num_pieces} pieces")
    so = rng.choice(nslots, size=num_pieces, replace=False).astype(np.int64) * slot
    do = rng.choice(nslots, size=num_pieces, replace=False).astype(np.int64) * slot
    src = np.ascontiguousarray(so + pools.src.data_ptr(), dtype=np.int64)
    dst = np.ascontiguousarray(do + pools.dst.data_ptr(), dtype=np.int64)
    lens = np.full(num_pieces, piece_bytes, dtype=np.int64)

    torch.cuda.set_device(pools.issuer)
    stream = pools.stream
    handle = stream.cuda_stream
    wait_for_full_clock(pools.issuer)
    if pools.route in PEER_ROUTES:
        wait_for_full_clock(1 - pools.issuer)
    times: list[float] = []
    timed = 0.0
    rep = 0
    while rep < WARMUP + MIN_REPS or (timed < MIN_TIMED_S and rep < WARMUP + MAX_REPS):
        stream.synchronize()
        t0 = time.perf_counter()
        drv.batch(handle, src, dst, lens)
        stream.synchronize()
        dt = time.perf_counter() - t0
        if rep >= WARMUP:
            times.append(dt)
            timed += dt
        rep += 1

    if not check:
        return float(np.median(times)) * 1e3
    # Correctness: clear a sample of destination pieces, copy again, compare.
    pick = rng.choice(num_pieces, size=min(CHECK_PIECES, num_pieces), replace=False)
    for i in pick:
        pools.dst[int(do[i]) : int(do[i]) + piece_bytes].zero_()
    torch.cuda.synchronize(pools.issuer)
    if pools.route in PEER_ROUTES:
        torch.cuda.synchronize(1 - pools.issuer)
    drv.batch(handle, src, dst, lens)
    stream.synchronize()
    for i in pick:
        a = pools.src[int(so[i]) : int(so[i]) + piece_bytes]
        b = pools.dst[int(do[i]) : int(do[i]) + piece_bytes]
        if not torch.equal(a.to(b.device), b):
            raise KernelLaunchFailed(f"piece {int(i)} differs after the batch copy")
    return float(np.median(times)) * 1e3


def profile_copy_engine_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    """Measure a homogeneous chunk (one route) with one pool allocation."""
    if not kwargs_list:
        return []
    try:
        import numpy as np
        import torch
    except ImportError as exc:  # pragma: no cover - env problem
        raise ProfilerNotImplemented("torch and numpy are required") from exc

    results: list[RunnerResult | None] = [None] * len(kwargs_list)
    by_route: dict[str, list[int]] = {}
    for i, spec in enumerate(kwargs_list):
        route = spec["route"]
        if route not in ROUTES:
            results[i] = RunnerResult(error=f"unknown route {route!r}; one of {ROUTES}")
            continue
        if int(spec["num_pieces"]) < 1 or int(spec["piece_bytes"]) < 1:
            results[i] = RunnerResult(error="num_pieces and piece_bytes must be >= 1")
            continue
        by_route.setdefault(route, []).append(i)

    drv = _Driver() if by_route else None
    rng = np.random.default_rng(0)
    for route, idx in by_route.items():
        need = 2 if route in PEER_ROUTES else 1
        if torch.cuda.device_count() < need:
            for i in idx:
                results[i] = RunnerResult(
                    error=f"{route} needs {need} GPUs, {torch.cuda.device_count()} visible"
                )
            continue
        try:
            pools = _Pools(route, max(_pool_bytes(kwargs_list[i]) for i in idx))
        except Exception as exc:  # noqa: BLE001 - fail this route's specs, keep the rest
            for i in idx:
                results[i] = RunnerResult(error=f"{route} pools: {exc}")
            continue
        try:
            # Several passes over the specs, a spec's passes seconds apart: a
            # disturbance lasting a second on a shared node then moves one
            # pass of a spec, not its median (job 25653 had whole rows 1.8x
            # off in one pass).
            passes: dict[int, list[float]] = {i: [] for i in idx}
            failed: dict[int, str] = {}
            for k in range(PASSES):
                for i in idx:
                    if i in failed:
                        continue
                    spec = kwargs_list[i]
                    n, p = int(spec["num_pieces"]), int(spec["piece_bytes"])
                    try:
                        passes[i].append(_measure(drv, pools, n, p, rng, check=k == PASSES - 1))
                    except Exception as exc:  # noqa: BLE001 - per-spec error
                        failed[i] = str(exc)
            for i in idx:
                if i in failed:
                    results[i] = RunnerResult(error=failed[i])
                    continue
                spec = kwargs_list[i]
                n, p = int(spec["num_pieces"]), int(spec["piece_bytes"])
                ms = float(np.median(passes[i]))
                gbps = n * p / (ms * 1e-3) / 1e9
                results[i] = RunnerResult(
                    metrics=CommMetrics(time_ms=ms, algbw_gbps=gbps, busbw_gbps=gbps)
                )
        finally:
            pools.close()
            del pools
            torch.cuda.empty_cache()
    return [r if r is not None else RunnerResult(error="not measured") for r in results]
