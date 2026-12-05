"""Persistent wide-head attention over one TMA stream, with optional split reduction."""

import ctypes
from functools import lru_cache

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cuda.bindings import driver as cuda
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import dsl_user_op

from .ptx import Geometry, generate


@dsl_user_op
def _mainloop(ptrs, smem, config, keep_ctas=0, reuse_tmem=False, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [p.toint().ir_value() for p in ptrs] + [smem.toint().ir_value()],
        generate(config, keep_ctas, reuse_tmem),
        "l,l,l,l,l,l,l,l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


class PagedAttention:
    def __init__(self, config):
        self.config = config

    @cute.jit
    def __call__(self, ptrs: tuple, stream: cuda.CUstream):
        self.kernel(ptrs).launch(
            grid=(self.config.grid, 1, 1),
            block=(512, 1, 1),
            smem=self.config.shared_bytes,
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, ptrs: tuple):
        smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        _mainloop(ptrs, smem, self.config)


class TailAttention(PagedAttention):
    """Keep each CTA's TMEM reservation from the full waves through the split tail."""

    def __init__(self, prefix, tail):
        super().__init__(prefix)
        self.tail = tail

    @cute.kernel
    def kernel(self, ptrs: tuple):
        smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        _mainloop(ptrs[:8], smem, self.config, self.tail.grid)
        cute.arch.barrier()
        if cute.arch.block_idx()[0] < self.tail.grid:
            _mainloop(ptrs[8:], smem, self.tail, 0, True)


def _descriptor(kv):
    # One 4 KiB box yields [2 token groups, 4 D64 strips, 8 tokens, 64 bytes].
    # SW64 supports K-major QK and MN-major PV from the same address.
    return _tiled_descriptor(
        kv,
        (64, 8, 4, kv.shape[0] // 8),
        (256, 64, 2048),
        (64, 8, 4, 2),
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B,
        2,
    )


def _output_descriptor(out):
    # Each TMA store writes 64 BF16 channels for all 128 heads of one row.
    return _tiled_descriptor(
        out,
        (384, out.numel() // 192),
        (384,),
        (128, 128),
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        0,
    )


def _tiled_descriptor(tensor, shape, strides, box, swizzle, promotion):
    storage = ctypes.create_string_buffer(192)
    address = (ctypes.addressof(storage) + 63) & ~63
    ptr, u64, u32 = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32
    rank = len(shape)
    status = ctypes.CDLL("libcuda.so.1").cuTensorMapEncodeTiled(
        ptr(address),
        0,
        rank,
        ptr(tensor.data_ptr()),
        (u64 * rank)(*shape),
        (u64 * (rank - 1))(*strides),
        (u32 * rank)(*box),
        (u32 * rank)(*[1] * rank),
        0,
        int(swizzle),
        promotion,
        0,
    )
    if status:
        raise RuntimeError(f"cuTensorMapEncodeTiled returned {status}")
    return torch.tensor(
        list(ctypes.string_at(address, 128)), device=tensor.device, dtype=torch.uint8
    )


@triton.jit
def _merge(partial, stats, out, SPLITS: tl.constexpr, HEADS: tl.constexpr):
    row = tl.program_id(1)
    h = tl.program_id(0) * HEADS + tl.arange(0, HEADS)
    s = tl.arange(0, SPLITS)
    index = (row * SPLITS + s[:, None]) * 128 + h[None, :]
    den = tl.load(stats + index * 2)
    mx = tl.load(stats + index * 2 + 1)
    scale = tl.exp2((mx - tl.max(mx, 0)[None, :]) * 0.09016844005556021)
    inv = 1.0 / tl.maximum(tl.sum(den * scale, 0), 1e-30)
    d = tl.arange(0, 256)
    acc = tl.full((HEADS, 256), 0, tl.float32)
    for i in tl.static_range(SPLITS):
        w = tl.sum(tl.where(s[:, None] == i, scale, 0.0), 0)
        p = partial + ((row * SPLITS + i) * 128 + h[:, None]) * 192 + d[None, :]
        acc += w[:, None] * tl.load(p, d[None, :] < 192, 0).to(tl.float32)
    tl.store(
        out + (row * 128 + h[:, None]) * 192 + d[None, :], acc * inv[:, None], d[None, :] < 192
    )


@triton.jit
def _merge_quartets(partial, stats, out, SPLITS: tl.constexpr):
    head_group = tl.program_id(0)
    channels = tl.program_id(1)
    row = tl.program_id(2)
    lane = tl.arange(0, 256)
    head = head_group * 8 + lane // 4 % 8
    channel = channels * 32 + lane // 32 * 4 + lane % 4
    index = (row * SPLITS * 128 + head) * 2
    mx = tl.full((256,), -float("inf"), tl.float32)
    for i in tl.static_range(SPLITS):
        mx = tl.maximum(mx, tl.load(stats + index + i * 256 + 1))
    num = tl.full((256,), 0, tl.float32)
    den = tl.full((256,), 0, tl.float32)
    for i in tl.static_range(SPLITS):
        adjusted = tl.load(stats + index + i * 256 + 1) - mx
        weight = tl.exp2(adjusted * 0.09016844005556021)
        den += tl.load(stats + index + i * 256) * weight
        pos = (((row * SPLITS + i) * 48 + channel // 4) * 128 + head) * 4 + channel % 4
        num += tl.load(partial + pos) * weight
    tl.store(out + (row * 128 + head) * 192 + channel, num / tl.maximum(den, 1e-30))


def merge_partials(partial, stats, out, splits):
    if splits >= 4:
        _merge_quartets[(16, 6, len(out))](partial, stats, out, splits, num_warps=4)
    else:
        _merge[(32, len(out))](partial, stats, out, splits, 4, num_warps=4)


def geometry(rows, pages, sms):
    # Each CTA processes at least two 128-token tiles. Add splits only while
    # the CTAs fit in one wave. Without splits each CTA keeps its TMEM across rows.
    splits = min(8, 1 << (max(1, sms // rows).bit_length() - 1))
    return Geometry(rows, pages, splits, min(rows, sms) if splits == 1 else rows * splits)


def tail_geometry(rows, pages, sms):
    last = rows % sms
    # Four or eight splits shorten a thin last wave enough to pay for its merge.
    if rows <= sms or not last or last * 4 > sms:
        return None
    splits = 8 if last * 8 <= sms else 4
    return Geometry(rows - last, pages, 1, sms), Geometry(last, pages, splits, last * splits)


@lru_cache(maxsize=128)
def _compiled(device, config, tail=None):
    with torch.cuda.device(device):
        pointer = make_ptr(cutlass.Uint8, 4096, cute.AddressSpace.gmem, assumed_align=4)
        operation = TailAttention(config, tail) if tail else PagedAttention(config)
        return cute.compile(operation, (pointer,) * (16 if tail else 8), cuda.CUstream(0))


def make_launch(args, page):
    q, kv, blocks, table, req, pos, out = args
    rows = q.shape[0]
    if page != 16 or q.shape[1:] != (128, 256) or blocks.shape != (rows, 128):
        raise ValueError("The wide-head path requires H128, QK256 and 128 selected 16-token pages")
    if kv.ndim != 2 or kv.shape[1] != 256 or kv.shape[0] % 16 or out.shape != (rows, 128, 192):
        raise ValueError("Expected complete 16-token KV pages and a 192-channel output")
    if q.dtype != torch.float8_e4m3fn or kv.dtype != q.dtype or out.dtype != torch.bfloat16:
        raise ValueError("Expected unscaled E4M3FN queries and KV, and a BF16 output")
    if any(t.dtype != torch.int32 for t in (blocks, table, req, pos)):
        raise ValueError("Page and position metadata must use int32")
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    pages = table.shape[1]
    tail = tail_geometry(rows, pages, sms)
    if tail:
        config, split_config = tail
    else:
        config = split_config = geometry(rows, pages, sms)
    splits = split_config.splits
    result = out[config.rows :] if tail else out
    partial = result
    stats = result  # Unreferenced by the unsplit specialization.
    if splits > 1:
        partial = torch.empty(
            (len(result), splits, 128, 192), dtype=torch.float32, device=out.device
        )
        stats = torch.empty((len(result), splits, 128, 2), dtype=torch.float32, device=out.device)
    desc = _descriptor(kv)
    output_map = _output_descriptor(out) if config.prefetch else out
    if tail:
        start = config.rows
        tensors = (
            q,
            desc,
            blocks,
            table,
            req,
            pos,
            out,
            output_map,
            q[start:],
            desc,
            blocks[start:],
            table,
            req[start:],
            pos[start:],
            partial,
            stats,
        )
    else:
        tensors = (
            q,
            desc,
            blocks,
            table,
            req,
            pos,
            partial,
            (output_map if config.prefetch else stats),
        )
    ptrs = tuple(
        make_ptr(cutlass.Uint8, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
        for t in tensors
    )
    kernel = _compiled(q.device, config, split_config) if tail else _compiled(q.device, config)

    def launch():
        # Raw pointers do not own tensor storage. Resolve the stream at replay preparation.
        _ = args, tensors
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        kernel(ptrs, stream)
        if splits > 1:
            merge_partials(partial, stats, result, splits)
        return out

    return launch
