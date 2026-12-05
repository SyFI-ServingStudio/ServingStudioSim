"""One FP8-P warp-MMA attention launch per row cluster on Blackwell."""

import ctypes
from functools import lru_cache
from pathlib import Path
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cuda.bindings import driver as cuda

ROOT = Path(__file__).resolve().parent


@lru_cache(None)
def ring_source(splits, columns, slots):
    return (
        (ROOT / f"ring{splits}.ptx.in")
        .read_text()
        .replace("@TABLE_STRIDE@", str(columns))
        .replace("@SLOTS@", str(slots))
    )


@dsl_user_op
def ring_body(ptrs, smem, splits, columns, slots, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [p.toint().ir_value() for p in ptrs] + [smem.toint().ir_value()],
        ring_source(splits, columns, slots),
        "l,l,l,l,l,l,l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


class RingAttention:
    def __init__(self, rows, splits, columns, slots):
        self.rows, self.splits, self.columns, self.slots = rows, splits, columns, slots

    @cute.jit
    def __call__(self, ptrs: tuple, stream: cuda.CUstream):
        self.kernel(ptrs).launch(
            grid=(self.splits, self.rows, 1),
            cluster=(self.splits, 1, 1),
            block=(192, 1, 1),
            smem=184320 if self.splits == 1 else 157824,
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, ptrs: tuple):
        smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        ring_body(ptrs, smem, self.splits, self.columns, self.slots)


@lru_cache(None)
def compile_ring(device, rows, splits, columns, slots):
    with torch.cuda.device(device):
        ptr = make_ptr(cutlass.Uint8, 4096, cute.AddressSpace.gmem, assumed_align=4)
        return cute.compile(
            RingAttention(rows, splits, columns, slots), (ptr,) * 7, cuda.CUstream(0)
        )


def _kv_descriptor(kv):
    storage = ctypes.create_string_buffer(192)
    addr = (ctypes.addressof(storage) + 63) & ~63
    ptr, u64, u32 = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32
    rc = ctypes.CDLL("libcuda.so.1").cuTensorMapEncodeTiled(
        ptr(addr),
        0,
        4,
        ptr(kv.data_ptr()),
        (u64 * 4)(64, 8, 4, len(kv) // 8),
        (u64 * 3)(256, 64, 2048),
        (u32 * 4)(64, 8, 4, 2),
        (u32 * 4)(1, 1, 1, 1),
        0,
        int(cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B),
        2,
        0,
    )
    if rc:
        raise RuntimeError(f"cuTensorMapEncodeTiled returned {rc}")
    return torch.tensor(
        list(ctypes.string_at(addr, 128)), device=kv.device, dtype=torch.uint8
    )


def prepare_ring(args):
    q, kv, sel, table, req, pos, out = args
    splits = (
        2
        if 2 * len(q)
        <= torch.cuda.get_device_properties(q.device).multi_processor_count
        else 1
    )
    desc = _kv_descriptor(kv)
    ptrs = tuple(
        make_ptr(cutlass.Uint8, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
        for t in (q, desc, sel, table, req, pos, out)
    )
    return desc, ptrs, splits


def _ring(args):
    q, _, sel, table, _, _, out = args
    desc, ptrs, splits = prepare_ring(args)
    fn = compile_ring(q.device, len(q), splits, table.shape[1], sel.shape[1])

    def launch():
        keepalive = args, desc
        with torch.cuda.device(q.device):
            fn(ptrs, cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream))
        return out

    return launch


@lru_cache(None)
def _library(path):
    lib = ctypes.CDLL(str(path))
    lib.launch.argtypes = (
        [ctypes.POINTER(ctypes.c_void_p)] + [ctypes.c_int] * 5 + [ctypes.c_void_p] * 3
    )
    return lib


def prepare(args, page=16, *, library=None, trace=None, witness=None, tile=None):
    q, kv, sel, table, req, pos, out = args
    rows, heads, dim = q.shape
    if (
        page != 16
        or heads != 16
        or dim != 256
        or sel.ndim != 2
        or sel.shape[0] != rows
        or not 1 <= sel.shape[1] <= 128
        or out.shape != (rows, heads, 192)
    ):
        raise ValueError("Expected at most 128 selected pages, 16 heads and QK256/V192")
    if (
        rows < 1
        or kv.ndim != 2
        or kv.shape[1] != 256
        or kv.shape[0] % 16
        or req.shape != (rows,)
        or pos.shape != (rows,)
        or table.ndim != 2
    ):
        raise ValueError(
            "Expected complete KV pages and per-row request/position metadata"
        )
    if not q.is_cuda or not all(
        t.device == q.device and t.is_contiguous() for t in args
    ):
        raise ValueError("Expected contiguous tensors on one CUDA device")
    if (
        q.dtype != torch.float8_e4m3fn
        or kv.dtype != q.dtype
        or out.dtype != torch.bfloat16
        or any(t.dtype != torch.int32 for t in (sel, table, req, pos))
    ):
        raise ValueError("Expected E4M3 inputs, BF16 result and int32 metadata")
    if rows > 18 and library is None and tile is None:
        return _ring(args)
    tile = tile or (256 if rows <= 9 else 128)
    if tile not in (128, 256):
        raise ValueError("unsupported split size")
    lib = _library(library or Path(__file__).with_name("attention.so"))
    pointers = (ctypes.c_void_p * 7)(*(t.data_ptr() for t in args))
    tail = (
        trace.data_ptr() if trace is not None else 0,
        witness.data_ptr() if witness is not None else 0,
    )

    def call(prepare):
        stream = torch.cuda.current_stream(q.device).cuda_stream
        rc = lib.launch(
            pointers, rows, table.shape[1], sel.shape[1], tile, prepare, stream, *tail
        )
        if rc:
            raise RuntimeError(f"cluster attention returned CUDA error {rc}")

    with torch.cuda.device(q.device):
        call(1)

    def launch():
        keepalive = args, trace, witness
        with torch.cuda.device(q.device):
            call(0)
        return out

    return launch


def make_launch(args, page=16):
    return prepare(args, page)
