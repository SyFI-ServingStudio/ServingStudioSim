"""H128 paged verification. Build the launch closure before capturing a graph."""

import ctypes
from functools import lru_cache
from pathlib import Path

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import dsl_user_op

ROOT = Path(__file__).resolve().parent


@lru_cache(None)
def body(splits, columns, slots=128):
    source = (
        (ROOT / f"split{splits}.ptx.in")
        .read_text()
        .replace("@TABLE_STRIDE@", str(columns))
    )
    if slots < 128:
        # Padded slots may load physical page zero through TMA. Their valid
        # count is zero, so neither the numerator nor the denominator uses it.
        source = source.replace(
            "mad.lo.u32 idx,bi,128,idx;",
            f"setp.lt.u32 ok,idx,{slots}; mad.lo.u32 idx,bi,{slots},idx;",
        )
        source = source.replace(
            "ld.global.s32 lg,[gp];", "mov.s32 lg,-1; @ok ld.global.s32 lg,[gp];"
        )
    return source


@dsl_user_op
def mainloop(ptrs, smem, splits, columns, slots, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [p.toint().ir_value() for p in ptrs] + [smem.toint().ir_value()],
        body(splits, columns, slots),
        "l,l,l,l,l,l,l,l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


class PagedAttention:
    def __init__(self, rows, splits, columns, slots=128):
        self.slots = slots
        self.rows, self.splits, self.columns = rows, splits, columns

    @cute.jit
    def __call__(self, ptrs: tuple, stream: cuda.CUstream):
        self.kernel(ptrs).launch(
            grid=(self.rows * self.splits, 1, 1),
            block=(384, 1, 1),
            smem=105472,
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, ptrs: tuple):
        smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        mainloop(ptrs, smem, self.splits, self.columns, self.slots)


@lru_cache(None)
def compile_kernel(device, rows, splits, columns, slots):
    with torch.cuda.device(device):
        ptr = make_ptr(cutlass.Uint8, 4096, cute.AddressSpace.gmem, assumed_align=4)
        return cute.compile(
            PagedAttention(rows, splits, columns, slots), (ptr,) * 8, cuda.CUstream(0)
        )


@lru_cache(None)
def _reducer():
    from .. import native_library

    lib = ctypes.CDLL(str(native_library(ROOT / "merge.cu", ("-O3", "-lineinfo"))))
    lib.reduce.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    return lib.reduce


def _descriptor(kv, query=False):
    # One 4 KiB box yields [2 token groups, 4 D64 strips, 8 tokens, 64 bytes].
    # SW64 supports K-major QK and MN-major PV from the same address.
    storage = ctypes.create_string_buffer(192)
    address = (ctypes.addressof(storage) + 63) & ~63
    ptr, u64, u32 = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32
    status = ctypes.CDLL("libcuda.so.1").cuTensorMapEncodeTiled(
        ptr(address),
        0,
        4,
        ptr(kv.data_ptr()),
        (u64 * 4)(
            64, 128 if query else 8, 4, kv.shape[0] if query else kv.shape[0] // 8
        ),
        (u64 * 3)(256, 64, 32768 if query else 2048),
        (u32 * 4)(64, 128 if query else 8, 4, 1 if query else 2),
        (u32 * 4)(1, 1, 1, 1),
        0,
        int(cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B),
        2,
        0,
    )
    if status:
        raise RuntimeError(f"cuTensorMapEncodeTiled returned {status}")
    return torch.tensor(
        list(ctypes.string_at(address, 128)), device=kv.device, dtype=torch.uint8
    )


def prepare(args, page=16):
    q, kv, b, tab, req, pos, out = args
    n = len(q)
    splits = 16 if n <= 9 else 8
    if (
        q.shape != (n, 128, 256)
        or out.shape != (n, 128, 192)
        or b.ndim != 2
        or b.shape[0] != n
        or not 1 <= b.shape[1] <= 128
        or page != 16
        or n < 1
    ):
        raise ValueError("Unsupported small H128 shape")
    if not q.is_cuda or not all(
        t.device == q.device and t.is_contiguous() for t in args
    ):
        raise ValueError("Expected contiguous CUDA tensors")
    if (
        q.dtype != torch.float8_e4m3fn
        or kv.dtype != q.dtype
        or out.dtype != torch.bfloat16
        or any(t.dtype != torch.int32 for t in (b, tab, req, pos))
    ):
        raise ValueError("Expected E4M3 Q/KV, int32 metadata, BF16 output")
    if (
        kv.ndim != 2
        or kv.shape[1] != 256
        or kv.shape[0] % 16
        or req.shape != (n,)
        or pos.shape != (n,)
        or tab.ndim != 2
    ):
        raise ValueError("Invalid KV page pool or row metadata")
    partial = torch.empty(
        (n, splits, 48, 128, 4), device=q.device, dtype=torch.bfloat16
    )
    stats = torch.empty((n, splits, 128, 2), device=q.device, dtype=torch.float32)
    tensors = (_descriptor(q, True), _descriptor(kv), b, tab, req, pos, partial, stats)
    ptrs = tuple(
        make_ptr(cutlass.Uint8, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
        for t in tensors
    )
    return tensors, ptrs, splits


def make_launch(args, page=16):
    tensors, ptrs, splits = prepare(args, page)
    q, _, _, tab, _, _, out = args
    n = len(q)
    execute = compile_kernel(q.device, n, splits, tab.shape[1], args[2].shape[1])
    reduce = _reducer()
    p, s = (t.data_ptr() for t in tensors[-2:])

    def launch():
        keepalive = args, tensors
        with torch.cuda.device(q.device):
            stream = torch.cuda.current_stream(q.device).cuda_stream
            execute(ptrs, cuda.CUstream(stream))
            rc = reduce(p, s, out.data_ptr(), n, splits, stream)
            if rc:
                raise RuntimeError(f"split reduction returned CUDA error {rc}")
        return out

    return launch
