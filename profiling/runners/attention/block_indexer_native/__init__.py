"""Prepared CUDA launches for paged compressed-key block selection."""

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

_SOURCE = Path(__file__).resolve().parent
_PTR = ctypes.c_void_p
_INT = ctypes.c_int


class _Plan(ctypes.Structure):
    _fields_ = [
        (name, _INT)
        for name in (
            "batch",
            "rows",
            "stride",
            "table_stride",
            "splits",
            "merge_threads",
            "mode",
            "active_requests",
        )
    ]


@cache
def build_library(arch: str, diagnostics: bool = False) -> Path:
    """Build once per architecture, source revision and toolkit. No GPU is needed."""
    if arch not in ("100a", "103a"):
        raise ValueError(f"unsupported architecture sm_{arch}")
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        nvcc = str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "nvcc")
    toolkit = Path(nvcc).resolve().parents[1]
    flags = [
        "-O3",
        "-std=c++17",
        "-shared",
        "-Xcompiler=-fPIC",
        "-lineinfo",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
    ]
    if diagnostics:
        flags.append("-DBLOCK_INDEXER_DIAGNOSTICS")
    digest = hashlib.sha256(subprocess.check_output([nvcc, "--version"]))
    digest.update(repr((nvcc, flags)).encode())
    for path in sorted([_SOURCE / "indexer.cu", *_SOURCE.glob("*.cuh")]):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache" / "torch_extensions"))
    folder = root / "fused_block_indexer_decode" / digest.hexdigest()[:24]
    folder.mkdir(parents=True, exist_ok=True)
    library = folder / "indexer.so"
    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                output = Path(temp) / "indexer.so"
                subprocess.run(
                    [
                        nvcc,
                        *flags,
                        str(_SOURCE / "indexer.cu"),
                        f"-L{toolkit / 'lib64' / 'stubs'}",
                        "-lcuda",
                        "-o",
                        str(output),
                    ],
                    check=True,
                )
                os.replace(output, library)
    return library


@cache
def _load(arch: str, diagnostics: bool):
    library = ctypes.CDLL(str(build_library(arch, diagnostics)))
    library.encode_map.argtypes = [_PTR, _PTR, ctypes.c_uint64, _INT]
    library.prepare_indexer.argtypes = [ctypes.POINTER(_Plan), _INT]
    library.launch_indexer.argtypes = [ctypes.POINTER(_Plan)] + [_PTR] * 9 + [_INT, _PTR, _PTR]
    return library


def _checked(status: int, operation: str) -> None:
    if status:
        raise RuntimeError(f"fused_block_indexer_decode {operation} returned CUDA error {status}")


def _tensor_map(lib, tensor, rows: int, box: int):
    # The driver requires 64-byte alignment for this 128-byte descriptor.
    storage = ctypes.create_string_buffer(128 + 63)
    address = (ctypes.addressof(storage) + 63) & -64
    _checked(lib.encode_map(address, tensor.data_ptr(), rows, box), "encode_map")
    return storage, address


class PreparedIndexer:
    """A graph-capturable invocation owning its scratch and descriptor storage.

    The input row ends are causal original-token counts, nondecreasing within
    each request and at most context_len. The page table names valid physical
    pages through each request's last live page. A prepared invocation owns
    one output and workspace. Concurrent streams can prepare separate invocations.
    """

    def __init__(
        self,
        q,
        qs,
        cache,
        table,
        ends,
        out,
        context_len: int,
        *,
        mode: str = "auto",
        diagnostics: bool = False,
    ):
        import torch

        device = q.device
        inputs = (q, qs, cache, table, ends, out)
        if device.type != "cuda" or any(
            x.device != device or not x.is_contiguous() for x in inputs
        ):
            raise ValueError("the indexer requires contiguous tensors on one CUDA device")
        if ends.ndim != 2 or table.ndim != 2 or cache.ndim != 2:
            raise ValueError("expected 2D ends, page table and page-planar cache")
        batch, rows = ends.shape
        if batch < 1 or not 1 <= rows <= 9 or not 1 <= context_len <= 1 << 20:
            raise ValueError("expected a positive batch, 1–9 rows and at most 1M context tokens")
        if (
            q.shape != (batch, rows, 16, 64)
            or qs.shape != (batch, rows, 16, 4)
            or cache.shape[1] != 4352
            or table.shape[0] != batch
            or table.shape[1] < (context_len // 4 + 63) // 64
            or out.shape != (batch, rows, 128)
        ):
            raise ValueError("invalid query, cache, page table or selection shape")
        if any(x.dtype != torch.uint8 for x in (q, qs, cache)) or any(
            x.dtype != torch.int32 for x in (table, ends, out)
        ):
            raise ValueError("expected byte-packed operands and int32 indices and lengths")
        self._torch = torch
        self._inputs = inputs
        self._device = device
        stride = (context_len + 15) // 16
        self.plan = _Plan(
            batch,
            rows,
            stride,
            table.stride(0),
            0,
            0,
            {"auto": 0, "cooperative": 1, "split": 2}[mode],
        )
        with torch.cuda.device(device):
            major, minor = torch.cuda.get_device_capability(device)
            self._lib = _load(f"{major}{minor}a", diagnostics)
            self._maps = (
                ((None, 0), (None, 0))
                if stride <= 128
                else (
                    _tensor_map(self._lib, cache, cache.shape[0] * 68, 64),
                    _tensor_map(self._lib, q, batch * rows * 16, rows * 16),
                )
            )

            _checked(self._lib.prepare_indexer(ctypes.byref(self.plan), device.index), "prepare")
            # Sixteen 32-bit masks encode the scores of 32 blocks without expanding logits.
            words = 0 if stride <= 128 else batch * rows * ((stride + 31) // 32) * 16
            self._planes = torch.empty(words, dtype=torch.uint32, device=device)
        self._args = (
            ctypes.byref(self.plan),
            self._maps[0][1],
            self._maps[1][1],
            cache.data_ptr(),
            qs.data_ptr(),
            table.data_ptr(),
            ends.data_ptr(),
            self._planes.data_ptr(),
            out.data_ptr(),
        )

    def __call__(self, stage: int = 5, score_trace=None, merge_trace=None):
        torch = self._torch
        with torch.cuda.device(self._device):
            stream = torch.cuda.current_stream(self._device).cuda_stream
            _checked(
                self._lib.launch_indexer(
                    *self._args,
                    stream,
                    stage,
                    score_trace.data_ptr() if score_trace is not None else 0,
                    merge_trace.data_ptr() if merge_trace is not None else 0,
                ),
                "launch",
            )
        return self._inputs[-1]
