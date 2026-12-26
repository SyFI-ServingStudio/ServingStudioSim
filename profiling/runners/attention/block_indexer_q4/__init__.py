"""Persistent block selection on the official MSA v2 Q4KV4 index cache.

The `persistent_tiles` scorer and selector on MiniMax's released index
format and selection contract (MiniMax-AI/MSA nv_dev 8d4b5a1,
``BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4")`` defaults):

- keys: packed E2M1 ``[pages, 32, 64]`` uint8 and E4M3 scales per 16 channels in the
  split order ``[pages, 2, 32, 4]`` uint8, 128-token (32-key) pages;
- Q: BF16 ``[rows, 16, 128]``, quantized to NVFP4 inside the call with the official
  recipe (bitwise, ``quantize_q`` in q4.cu);
- block score: FP32 max over 16 heads and 4 keys of ``q . k`` times
  ``fp32(sm_scale) * fp32(log2 e)``, ranked in FP32 (``use_fp16_score=False``), ties to
  the smaller block ID;
- forced: the first block and the last 9 visible blocks.

Output: ``[b, rows, 128]`` int32 block IDs ascending, -1 padded (the official layout).
"""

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

_DIRECTORY = Path(__file__).resolve().parent
_PTR = ctypes.c_void_p
_INT = ctypes.c_int

PAGE_TOKENS = 128
KEYS_PER_PAGE = 32
INIT_BLOCKS = 1
LOCAL_BLOCKS = 9
LOG2_E = 1.4426950408889634


def score_scale(sm_scale: float = 128**-0.5) -> float:
    """The official kernel's FP32 score multiplier: fp32(sm_scale) * fp32(log2 e) in FP32."""
    import numpy as np

    return float(np.float32(np.float32(sm_scale) * np.float32(LOG2_E)))


class _Shape(ctypes.Structure):
    _fields_ = [(name, _INT) for name in ("batch", "rows", "groups", "pages", "chunk", "sms")]


def _checked(status: int, operation: str) -> None:
    if status:
        raise RuntimeError(f"q4 block indexer {operation} returned CUDA error {status}")


@cache
def build_library(arch: str):
    """Build against the DeepInfer image's packaged DeepGEMM headers."""
    if arch not in {"100a", "103a"}:
        raise ValueError(f"unsupported q4 indexer build sm_{arch}")
    spec = importlib.util.find_spec("deep_gemm")
    if spec is None or spec.origin is None:
        raise RuntimeError("the q4 persistent indexer requires the DeepInfer DeepGEMM include tree")
    include = Path(spec.origin).parent / "include"
    nvcc = Path(shutil.which("nvcc") or Path(os.getenv("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc")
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
    ]
    digest = hashlib.sha256(subprocess.check_output([str(nvcc), "--version"]))
    digest.update(repr((flags, str(nvcc), importlib.metadata.version("deep_gemm"))).encode())
    for path in sorted([*_DIRECTORY.glob("*.cu"), *_DIRECTORY.glob("*.cuh")]):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    root = Path(os.getenv("TORCH_EXTENSIONS_DIR", str(Path.home() / ".cache/torch_extensions")))
    folder = root / "paged_block_indexer_q4" / digest.hexdigest()[:24]
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "q4.so"
    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                output = Path(tmp) / dest.name
                subprocess.run(
                    [
                        str(nvcc),
                        *flags,
                        str(_DIRECTORY / "q4.cu"),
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
def _library(arch):
    lib = ctypes.CDLL(str(build_library(arch)))
    lib.q4_maps.argtypes = [_PTR] * 5 + [_INT] * 4
    lib.q4_launch.argtypes = (
        [ctypes.POINTER(_Shape), _INT, _INT] + [_PTR] * 7 + [ctypes.c_float, _PTR, _PTR, _INT]
    )
    return lib


# Default (rows-per-tile -> variant): variant v keeps G = v + 1 math warpgroups.
DEFAULT_VARIANT = {9: 2, 8: 2}


class PreparedQ4Indexer:
    """Paged keys and their page table are shared by all rows of each request.

    Row ends count original tokens, are nondecreasing per request and at most
    context_len. Every call quantizes Q and reads the current ends, pages and key bytes.
    Each invocation owns its output, scratch and TMA descriptors.
    """

    def __init__(self, q, k_cache, k_scale, table, ends, out, context_len, *, variant=None):
        import torch

        if ends.ndim != 2 or table.ndim != 2:
            raise ValueError("expected matrices for ends and the page table")
        b, rows = ends.shape
        if min(b, rows, context_len) < 1 or context_len > 1 << 20:
            raise ValueError("expected at least one request and row and context in [1, 1048576]")
        self._inputs = q, k_cache, k_scale, table, ends, out
        if q.device.type != "cuda" or any(x.device != q.device or not x.is_contiguous() for x in self._inputs):
            raise ValueError("expected contiguous tensors on one CUDA device")
        pages = k_cache.shape[0]
        if (
            q.shape != (b * rows, 16, 128)
            or q.dtype != torch.bfloat16
            or k_cache.shape[1:] != (KEYS_PER_PAGE, 64)
            or k_scale.shape != (pages, 2, KEYS_PER_PAGE, 4)
            or table.shape[0] != b
            or table.shape[1] < -(-context_len // PAGE_TOKENS)
            or out.shape != (b, rows, 128)
        ):
            raise ValueError("invalid BF16 query, Q4KV4 paged cache or block ID shape")
        if any(x.dtype != torch.uint8 for x in (k_cache, k_scale)) or any(
            x.dtype != torch.int32 for x in (table, ends, out)
        ):
            raise ValueError("expected uint8 keys/scales and int32 page IDs, ends and output")
        self._torch = torch
        self._device = q.device
        with torch.cuda.device(q.device):
            major, minor = torch.cuda.get_device_capability(q.device)
            self._lib = _library(f"{major}{minor}a")
            sms = torch.cuda.get_device_properties(q.device).multi_processor_count
            tile = 9 if rows <= 9 else 8
            variant = DEFAULT_VARIANT[tile] if variant is None else variant
            if variant not in (1, 2):
                raise ValueError("invalid persistent tile configuration")
            # Large prefill chunks spread work across the SMs by
            # row, short query groups across the context.
            row_tiles = b * ((rows + tile - 1) // tile)
            chunk = 8 if rows <= 9 or row_tiles < sms else (32 if row_tiles < 4 * sms else 128)
            if row_tiles < sms:
                splits = (context_len + 512 * (variant + 1) - 1) // (512 * (variant + 1))
                chunk = max(1, min(chunk, (splits * row_tiles + sms - 1) // sms))
                tasks = row_tiles * ((splits + chunk - 1) // chunk)
                if rows <= 9 and sms < tasks <= 2 * sms:
                    partitions = sms // row_tiles
                    chunk = (splits + partitions - 1) // partitions
            groups = 0 if context_len <= 2048 else (context_len + 511) // 512
            n = b * rows
            self._q_codes = torch.empty((n * 16, 64), dtype=torch.uint8, device=q.device)
            self._q_scales = torch.empty((2, n * 16), dtype=torch.int32, device=q.device)
            self._ranks = torch.empty((n, max(groups, 1) * 64), dtype=torch.int16, device=q.device)
            self._maps = ctypes.create_string_buffer(4 * 128 + 63)
            addr = (ctypes.addressof(self._maps) + 63) & -64
            if groups:
                _checked(
                    self._lib.q4_maps(
                        addr,
                        self._q_codes.data_ptr(),
                        self._q_scales.data_ptr(),
                        k_cache.data_ptr(),
                        k_scale.data_ptr(),
                        n,
                        pages,
                        k_cache.stride(0),
                        tile,
                    ),
                    "tensor maps",
                )
            self._shape = _Shape(b, rows, groups, table.shape[1], chunk, sms)
            self._args = (
                ctypes.byref(self._shape),
                tile,
                variant,
                q.data_ptr(),
                self._q_codes.data_ptr(),
                self._q_scales.data_ptr(),
                ends.data_ptr(),
                table.data_ptr(),
                self._ranks.data_ptr(),
                out.data_ptr(),
                ctypes.c_float(score_scale()),
                addr,
            )
            self.tile, self.variant, self.chunk, self.groups = tile, variant, chunk, groups
            self(-1)

    def __call__(self, phase=0):
        with self._torch.cuda.device(self._device):
            stream = self._torch.cuda.current_stream(self._device).cuda_stream
            _checked(self._lib.q4_launch(*self._args, stream, phase), "launch")
        return self._inputs[-1]
