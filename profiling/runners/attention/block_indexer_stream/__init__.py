"""Graph-capturable block selection for a group of causal MXFP4 queries."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path

from ..block_indexer_native import _checked

_DIRECTORY = Path(__file__).resolve().parent
_PTR = ctypes.c_void_p
_INT = ctypes.c_int


class _Shape(ctypes.Structure):
    _fields_ = [(name, _INT) for name in ("batch", "rows", "groups", "pages", "chunk", "sms")] + [
        ("trace", _PTR),
        ("merge_trace", _PTR),
    ]


@cache
def build_library(arch: str, stage=4, trace=False):
    """Build offline against the DeepInfer image's packaged DeepGEMM headers."""
    if arch not in {"100a", "103a"} or stage not in range(5):
        raise ValueError(f"unsupported stream indexer build sm_{arch}, stage {stage}")
    spec = importlib.util.find_spec("deep_gemm")
    if spec is None or spec.origin is None:
        raise RuntimeError("the persistent indexer requires the DeepInfer DeepGEMM include tree")
    include = Path(spec.origin).parent / "include"
    nvcc = Path(
        shutil.which("nvcc") or Path(os.getenv("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc"
    )
    flags = [
        "-O3",
        "-std=c++20",
        "--expt-relaxed-constexpr",
        "--extended-lambda",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        "-shared",
        "-Xcompiler=-fPIC",
        "-lineinfo",
        f"-I{include}",
        f"-DINDEXER_STAGE={stage}",
    ]
    if trace:
        flags.append("-DSTREAM_TRACE")
    digest = hashlib.sha256(subprocess.check_output([str(nvcc), "--version"]))
    digest.update(repr((flags, str(nvcc), importlib.metadata.version("deep_gemm"))).encode())
    sources = [
        *_DIRECTORY.glob("*.cu"),
        *_DIRECTORY.glob("*.cuh"),
        _DIRECTORY.parent / "block_indexer_native/mma.cuh",
    ]
    for path in sorted(sources):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    root = Path(os.getenv("TORCH_EXTENSIONS_DIR", str(Path.home() / ".cache/torch_extensions")))
    folder = root / "paged_block_indexer" / digest.hexdigest()[:24]
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "stream.so"
    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                output = Path(tmp) / dest.name
                subprocess.run(
                    [
                        str(nvcc),
                        *flags,
                        str(_DIRECTORY / "stream.cu"),
                        f"-L{nvcc.resolve().parents[1] / 'lib64/stubs'}",
                        "-lcuda",
                        "-o",
                        str(output),
                    ],
                    check=True,
                )
                os.replace(output, dest)
    return dest


@cache
def _library(arch, stage, trace):
    lib = ctypes.CDLL(str(build_library(arch, stage, trace)))
    lib.stream_maps.argtypes = [_PTR] * 4 + [_INT] * 3
    lib.stream_launch.argtypes = [ctypes.POINTER(_Shape), _INT, _INT] + [_PTR] * 6 + [_INT]
    return lib


class PreparedStreamIndexer:
    """Paged keys and their page table are shared by all rows of each request.

    Row ends count original tokens, are nondecreasing per request and at most
    context_len. The launch reads the current ends, pages, and query bytes on
    every call. Each invocation owns its output, scratch and TMA descriptors.
    """

    def __init__(
        self,
        q,
        qs,
        cache,
        table,
        ends,
        out,
        context_len,
        *,
        variant=2,
        stage=4,
        diagnostics_trace=False,
    ):
        import torch

        if ends.ndim != 2 or table.ndim != 2 or cache.ndim != 2:
            raise ValueError("expected matrices for ends, page table and page-planar cache")
        b, rows = ends.shape
        if min(b, rows, context_len) < 1 or context_len > 1 << 20:
            raise ValueError("expected at least one request and row and context in [1, 1048576]")
        self._inputs = q, qs, cache, table, ends, out
        if q.device.type != "cuda" or any(
            x.device != q.device or not x.is_contiguous() for x in self._inputs
        ):
            raise ValueError("expected contiguous tensors on one CUDA device")
        if (
            q.shape != (b, rows, 16, 64)
            or qs.shape != (b, rows, 16, 4)
            or cache.shape[0] < 1
            or cache.shape[1] != 4352
            or table.shape[0] != b
            or table.shape[1] < (context_len // 4 + 63) // 64
            or out.shape != (b, rows, 128)
        ):
            raise ValueError("invalid MXFP4 query, paged cache or block ID shape")
        if any(x.dtype != torch.uint8 for x in (q, qs, cache)) or any(
            x.dtype != torch.int32 for x in (table, ends, out)
        ):
            raise ValueError("expected uint8 values/scales and int32 page IDs, ends and output")
        if variant not in (1, 2) or stage not in range(5):
            raise ValueError("invalid persistent tile configuration")
        self._torch = torch
        self._device = q.device
        with torch.cuda.device(q.device):
            major, minor = torch.cuda.get_device_capability(q.device)
            self._lib = _library(f"{major}{minor}a", stage, diagnostics_trace)
            sms = torch.cuda.get_device_properties(q.device).multi_processor_count
            tile = 9 if rows <= 9 else 8
            # Large prefill chunks already spread work across the SMs by row.
            # Short query groups distribute their work across the context.
            row_tiles = b * ((rows + tile - 1) // tile)
            chunk = 8 if rows <= 9 or row_tiles < sms else (32 if row_tiles < 4 * sms else 128)
            if row_tiles < sms:
                splits = (context_len + 512 * (variant + 1) - 1) // (512 * (variant + 1))
                chunk = max(1, min(chunk, (splits * row_tiles + sms - 1) // sms))
                tasks = row_tiles * ((splits + chunk - 1) // chunk)
                if rows <= 9 and sms < tasks <= 2 * sms:
                    # Fit each request's context partitions into one complete wave.
                    # A partially occupied second wave repeats the pipeline drain.
                    partitions = sms // row_tiles
                    chunk = (splits + partitions - 1) // partitions
            groups = 0 if context_len <= 2048 else (context_len + 511) // 512
            self._maps = ctypes.create_string_buffer(4 * 128 + 63)
            addr = (ctypes.addressof(self._maps) + 63) & -64
            if groups:
                _checked(
                    self._lib.stream_maps(
                        addr,
                        q.data_ptr(),
                        qs.data_ptr(),
                        cache.data_ptr(),
                        b * rows,
                        cache.shape[0],
                        tile,
                    ),
                    "stream tensor maps",
                )
            sc_warps = 12 if variant == 1 else 16
            merge_warps = 8 if groups <= 512 else 16 if groups <= 1024 else 32
            self.score_trace = self.merge_trace = None
            if diagnostics_trace:
                self.score_trace = torch.zeros(
                    (sms, sc_warps, 5), dtype=torch.int64, device=q.device
                )
                self.merge_trace = torch.zeros(
                    (b * rows, merge_warps, 5), dtype=torch.int64, device=q.device
                )
            self._shape = _Shape(
                b,
                rows,
                groups,
                table.shape[1],
                chunk,
                sms,
                self.score_trace.data_ptr() if diagnostics_trace else 0,
                self.merge_trace.data_ptr() if diagnostics_trace else 0,
            )
            self._ranks = torch.empty((b, rows, groups, 16), device=q.device, dtype=torch.uint32)
            self._args = (
                ctypes.byref(self._shape),
                tile,
                variant,
                ends.data_ptr(),
                table.data_ptr(),
                self._ranks.data_ptr(),
                out.data_ptr(),
                addr,
            )
            self(-1)

    def __call__(self, phase=0):
        with self._torch.cuda.device(self._device):
            stream = self._torch.cuda.current_stream(self._device).cuda_stream
            _checked(self._lib.stream_launch(*self._args, stream, phase), "stream launch")
        return self._inputs[-1]
