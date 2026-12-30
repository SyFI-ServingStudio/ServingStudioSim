"""CUDA runners for ``host_row_cache_admit`` and ``host_row_cache_copy``.

The kernels are vendored in ``host_row_cache_vendor/`` (byte-identical, see its
README) and built with ``nvcc`` on first use:

- admit: ``cluster_leader<query_rows * top_k, true>``, one launch, a cluster of
  8 CTAs per request;
- copy: 16 CTAs of 512 threads. The CTAs that work are one per 700 missing rows.

One launch changes the cache state (which rows are on the GPU), and a second
launch on the same selections would miss nothing. Each timed call therefore
runs the kernel and then puts the state back with device memcpys, which the
CUPTI kernel filter leaves out.

The inputs are those of the evaluator the kernel was frozen with: every request
holds the rows of its first ``BUFFER_ROWS`` positions, its query rows share 80%
of their selections, and the missing positions are spread over the query rows.
Before timing, one launch is checked: the miss counts, and the bytes of every
missing row against host memory.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from typing import Any

from profiling.profilers.copies import Copies
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_VENDOR = Path(__file__).resolve().parent / "host_row_cache_vendor"
# The frozen build of the kernel: 64 rows per CTA are read from the host while
# the cluster is still choosing the slots they go to.
_FLAGS = ("-DPREFETCH_ROWS=64", "-DSPLIT_ARRIVE=1")
COPY_CTAS, COPY_THREADS, COPY_MODE, ROWS_PER_COPY_CTA = 16, 512, -16, 700

#: What the vendored kernels are compiled for.
TOP_K = 2048
QUERY_ROWS = (1, 8)
ROW_BYTES = (576, 656)
MAX_REQUESTS = 32

#: Cache rows and host rows per request, and the host's page of rows. The time
#: does not depend on the first two: the kernel looks rows up in a direct map.
BUFFER_ROWS = 65_536
CONTEXT_ROWS = 100_000
PAGE_ROWS = 64
#: The last positions of the context stay on the GPU (rows being decoded).
TAIL_ROWS = 2 * PAGE_ROWS
SHARED_SELECTIONS = int(0.8 * TOP_K)


class _State(ctypes.Structure):
    """``State`` of core.cu."""

    _fields_ = [(name, ctypes.c_int) for name in ("R", "B", "C", "w", "K", "tail_cap")] + [
        (name, ctypes.c_void_p)
        for name in ("top hl end bt p2s s2p hand out small winners refs wc rc src dst cnt".split())
    ]


def validate(requests: int, missing_rows: int, query_rows: int, top_k: int, row_bytes: int) -> None:
    """Refuse a shape the vendored kernels do not run."""

    if top_k != TOP_K or query_rows not in QUERY_ROWS or row_bytes not in ROW_BYTES:
        raise ProfilerNotImplemented(
            f"the host row cache kernels are built for top_k {TOP_K}, {QUERY_ROWS} query rows "
            f"and rows of {ROW_BYTES} bytes, not top_k {top_k}, {query_rows} query rows and "
            f"{row_bytes} bytes"
        )
    if not 1 <= requests <= MAX_REQUESTS:
        raise ProfilerNotImplemented(f"requests must be in 1..{MAX_REQUESTS}, got {requests}")
    if not 0 <= missing_rows <= requests * query_rows * top_k:
        raise ProfilerNotImplemented(
            f"{requests} requests select at most {requests * query_rows * top_k} rows, "
            f"{missing_rows} cannot be missing"
        )


@cache
def _library(row_bytes: int) -> Any:
    """Build the vendored sources for one row width (cached by content) and load them."""

    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    command = (
        nvcc,
        "-std=c++17",
        "-O3",
        "-arch=sm_100",
        *_FLAGS,
        f"-DHS_ROW_BYTES={row_bytes}",
        "-Xcompiler=-fPIC",
        "-shared",
        str(_VENDOR / "cluster.cu"),
        str(_VENDOR / "altfollow.cu"),
    )
    digest = hashlib.sha256(subprocess.check_output([nvcc, "--version"]))
    digest.update(repr(command[1:-2]).encode())
    for source in sorted(_VENDOR.glob("*.cu*")):
        digest.update(source.read_bytes())
    root = Path(os.getenv("TORCH_EXTENSIONS_DIR", str(Path.home() / ".cache/torch_extensions")))
    folder = root / f"host_row_cache-{digest.hexdigest()[:24]}"
    folder.mkdir(parents=True, exist_ok=True)
    library = folder / "host_row_cache.so"
    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                output = Path(tmp) / library.name
                subprocess.run([*command, "-o", str(output)], check=True)
                os.replace(output, library)
    loaded = ctypes.CDLL(str(library))
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    loaded.run.argtypes = [
        ctypes.POINTER(_State), pointer, pointer, integer, integer, integer, pointer,
    ]  # fmt: skip
    loaded.af_ex.argtypes = (
        [pointer] * 3 + [integer] * 2 + [ctypes.POINTER(pointer)] * 2 + [integer] * 5 + [pointer]
    )
    for setup in (loaded.prepare_cluster, loaded.af_init):
        if error := setup():
            raise KernelLaunchFailed(f"setting up the host row cache kernels: CUDA error {error}")
    return loaded


_pools: dict[int, Any] = {}


def _host_rows(rows: int, row_bytes: int) -> Any:
    """Pinned random rows on the GPU's NUMA node, kept for the worker's later specs."""

    import torch

    from profiling.runners.comm.copy_engine_batch import _HostPool

    size = MAX_REQUESTS * -(-CONTEXT_ROWS // PAGE_ROWS) * PAGE_ROWS * row_bytes
    if row_bytes not in _pools:
        pool = _HostPool(size, torch.cuda.current_device())
        random = torch.randint(0, 256, (size,), dtype=torch.uint8, device="cuda")
        pool.tensor()[:size].copy_(random)
        _pools[row_bytes] = pool
    return _pools[row_bytes].tensor()[: rows * row_bytes].view(rows, row_bytes)


class RowCache:
    """The cache of ``requests`` requests, and one step's selections over it."""

    def __init__(self, requests: int, missing_rows: int, query_rows: int, row_bytes: int):
        import torch

        self.torch, self.row_bytes = torch, row_bytes
        self.requests, self.query_rows = requests, query_rows
        # As even as whole rows allow.
        self.missing = [
            missing_rows // requests + (request < missing_rows % requests)
            for request in range(requests)
        ]
        self.library = _library(row_bytes)
        generator = torch.Generator().manual_seed(requests)
        self.context = CONTEXT_ROWS - TAIL_ROWS
        pages = -(-CONTEXT_ROWS // PAGE_ROWS)
        self.host = _host_rows(requests * pages * PAGE_ROWS, row_bytes)

        def ints(*shape: int, fill: int = 0) -> Any:
            return torch.full(shape, fill, dtype=torch.int32, device="cuda")

        selected = query_rows * TOP_K
        self.selections = self._selections(generator)
        resident = torch.arange(BUFFER_ROWS, dtype=torch.int32, device="cuda")
        slot_of = ints(requests, CONTEXT_ROWS, fill=-1)
        slot_of[:, :BUFFER_ROWS] = resident
        self.tensors = {
            "top": self.selections,
            "hl": ints(requests, fill=self.context),
            "end": ints(requests, fill=CONTEXT_ROWS),
            "bt": torch.randperm(requests * pages, generator=generator)
            .view(requests, pages)
            .to("cuda", torch.int32),
            "p2s": slot_of,
            "s2p": resident.repeat(requests, 1),
            "hand": ints(requests + 3),
            "out": ints(requests, selected),
            "small": ints(requests, 512 // 32),
            "winners": ints(requests, selected),
            "refs": ints(requests, selected),
            "wc": ints(requests, selected // 512),
            "rc": ints(requests, selected // 512),
            "src": ints(requests, selected),
            "dst": ints(requests, selected),
            "cnt": ints(requests),
        }
        self.changed = {name: self.tensors[name].clone() for name in ("p2s", "s2p", "hand")}
        self.rows = torch.zeros(
            (requests * BUFFER_ROWS, row_bytes), dtype=torch.uint8, device="cuda"
        )
        self.state = _State(
            requests, BUFFER_ROWS, CONTEXT_ROWS, query_rows, TOP_K, -1,
            *(tensor.data_ptr() for tensor in self.tensors.values()),
        )  # fmt: skip

    def _selections(self, generator: Any) -> Any:
        torch, rows = self.torch, []
        for missing in self.missing:
            on_gpu = torch.randperm(BUFFER_ROWS, generator=generator)
            absent = (
                BUFFER_ROWS
                + torch.randperm(self.context - BUFFER_ROWS, generator=generator)[:missing]
            )
            parts = torch.tensor_split(absent, self.query_rows)
            shared = min(SHARED_SELECTIONS, TOP_K - max(len(part) for part in parts))
            used = shared
            for part in parts:
                own = TOP_K - shared - len(part)
                picked = torch.cat([on_gpu[:shared], on_gpu[used : used + own], part])
                rows.append(picked.sort().values)
                used += own
        return torch.stack(rows).to("cuda", torch.int32).contiguous()

    def admit(self) -> None:
        error = self.library.run(
            ctypes.byref(self.state), self.host.data_ptr(), self.rows.data_ptr(), 3, 8, 2,
            self.torch.cuda.current_stream().cuda_stream,
        )  # fmt: skip
        if error:
            raise KernelLaunchFailed(f"host row cache admission: CUDA error {error}")

    def restore(self) -> None:
        for name, value in self.changed.items():
            self.tensors[name].copy_(value)

    def copy(self) -> None:
        plan = self.tensors
        error = self.library.af_ex(
            plan["src"].data_ptr(), plan["dst"].data_ptr(), plan["cnt"].data_ptr(),
            self.requests, self.query_rows * TOP_K,
            (ctypes.c_void_p * 1)(self.host.data_ptr()),
            (ctypes.c_void_p * 1)(self.rows.data_ptr()),
            1, COPY_CTAS, COPY_THREADS, COPY_MODE, ROWS_PER_COPY_CTA,
            self.torch.cuda.current_stream().cuda_stream,
        )  # fmt: skip
        if error:
            raise KernelLaunchFailed(f"host row cache copy: CUDA error {error}")

    def check(self) -> None:
        """The admission's counts and slots, and the bytes now in the missing rows' slots."""

        torch = self.torch
        if self.tensors["cnt"].tolist() != self.missing:
            raise AssertionError(f"missed {self.tensors['cnt'].tolist()}, expected {self.missing}")
        requests = torch.arange(self.requests, device="cuda").repeat_interleave(
            self.query_rows * TOP_K
        )
        position, slot = self.selections.flatten().long(), self.tensors["out"].flatten().long()
        hit = position < BUFFER_ROWS
        if not torch.equal(slot[hit], requests[hit] * BUFFER_ROWS + position[hit]):
            raise AssertionError("a selected row that was on the GPU changed its slot")
        position, slot, requests = position[~hit], slot[~hit], requests[~hit]
        page = self.tensors["bt"][requests, position // PAGE_ROWS].long()
        source = (page * PAGE_ROWS + position % PAGE_ROWS).cpu()
        if not torch.equal(self.rows[slot].cpu(), self.host[source]):
            raise AssertionError("a missing row's bytes differ from host memory")


def _profile(
    shape: tuple[int, int, int, int, int], kernel_name: str, copies: bool, nbytes: int
) -> ComputeMetrics:
    requests, missing_rows, query_rows, top_k, row_bytes = shape
    validate(requests, missing_rows, query_rows, top_k, row_bytes)
    import torch

    try:
        cache_ = RowCache(requests, missing_rows, query_rows, row_bytes)
        cache_.admit()
        if copies:
            # The plan of the admission, run on a buffer that has none of the rows.
            cache_.rows.zero_()
            cache_.copy()
        cache_.check()
        cache_.restore()

        def launch() -> None:
            if copies:
                cache_.copy()
            else:
                cache_.admit()
                cache_.restore()

        restored = None if copies else Copies(left_out="gives the admission its input back")
        time_ms = Timer.cupti(launch, warmup=5, kernel_name=kernel_name, copies=restored)
        energy_j = Energy.perf(launch, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{kernel_name} ran out of CUDA memory") from exc
    except KernelLaunchFailed:
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{kernel_name} failed: {exc}") from exc
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=nbytes / (time_ms / 1e3) / 1e9,
        energy_j=float(energy_j),
    )


def admit_bytes(
    requests: int, missing_rows: int, query_rows: int, top_k: int, row_bytes: int
) -> int:
    """Rows read from the host and written to the GPU; an int32 in and out per selection."""

    return 2 * missing_rows * row_bytes + 8 * requests * query_rows * top_k


def copy_bytes(missing_rows: int, row_bytes: int) -> int:
    """Rows read from the host and written to the GPU, and their int32 (source, slot) pairs."""

    return missing_rows * (2 * row_bytes + 8)


def profile_host_row_cache_admit(
    requests: int, missing_rows: int, query_rows: int, top_k: int, row_bytes: int
) -> ComputeMetrics:
    shape = (requests, missing_rows, query_rows, top_k, row_bytes)
    return _profile(shape, "cluster_leader", copies=False, nbytes=admit_bytes(*shape))


def profile_host_row_cache_copy(requests: int, missing_rows: int, row_bytes: int) -> ComputeMetrics:
    query_rows = max(QUERY_ROWS)
    return _profile(
        (requests, missing_rows, query_rows, TOP_K, row_bytes),
        "wide_tile" if row_bytes == 576 else "flat",
        copies=True,
        nbytes=copy_bytes(missing_rows, row_bytes),
    )
