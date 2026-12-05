"""Produce SM100/103 cubins without a GPU. This checks compilation, not B300 timing."""

import argparse

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language._layouts import NVMMASharedLayout

from profiling.runners.attention.sparse_shared_kv_decode import _decode
from profiling.runners.attention.sparse_shared_kv_decode_warp import _warp
from profiling.runners.attention.sparse_shared_kv_decode_ws import _ws

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--arch", nargs="+", type=int, default=[100, 103])
p.add_argument("--backend", choices=("split_decode", "cute_paged_decode"), default="split_decode")
args = p.parse_args()


def compile_stream(arch):
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr
    from triton.compiler import ASTSource

    from profiling.runners.attention.sparse_shared_kv_cute_stream import (
        Geometry,
        PagedAttention,
        TailAttention,
        _merge,
        _merge_quartets,
        tail_geometry,
    )

    pointer = make_ptr(cutlass.Uint8, 4096, cute.AddressSpace.gmem, assumed_align=4)
    for splits in (1, 2, 4, 8):
        rows = 1152 if splits == 1 else 16
        geometry = Geometry(rows, 8192, splits, 148 if splits == 1 else rows * splits)
        cute.compile(
            PagedAttention(geometry),
            (pointer,) * 8,
            cuda.CUstream(0),
            options=f"--gpu-arch=sm_{arch}a",
        )
        if splits > 1:
            kernel = _merge_quartets if splits >= 4 else _merge
            constants = {"SPLITS": splits}
            if splits == 2:
                constants["HEADS"] = 4
            signature = dict(
                zip(
                    kernel.arg_names,
                    ["*fp32", "*fp32", "*bf16", *(["constexpr"] * len(constants))],
                    strict=True,
                )
            )
            source = ASTSource(kernel, signature, constants)
            triton.compile(source, target=GPUTarget("cuda", arch, 32), options={"num_warps": 4})
        print(f"Built SM{arch}a H128 single-stream CuTe, splits={splits}")

    for rows in (159, 324, 891):
        prefix, tail = tail_geometry(rows, 8192, 148)
        cute.compile(
            TailAttention(prefix, tail),
            (pointer,) * 16,
            cuda.CUstream(0),
            options=f"--gpu-arch=sm_{arch}a",
        )
        print(f"Built SM{arch}a H128 complete waves and {tail.splits}-way final split, rows={rows}")


for arch in args.arch:
    if args.backend == "cute_paged_decode":
        compile_stream(arch)
        continue
    for k, h, bh, bn, s, bulk, swiz in [
        (_warp, 16, 16, 64, 32, False, 64),
        (_decode, 16, 16, 128, 1, True, 64),
        (_decode, 128, 64, 128, 16, True, 64),
        (_ws, 128, 64, 64, 1, True, 128),
    ]:
        shape = [16, 128 if k == _ws else 256] if bulk else [1, 256]
        desc = f"tensordesc<fp8e4nv{shape},{NVMMASharedLayout(swiz, 8)!r}>"
        const = dict(H=h, BH=bh, BN=bn, K=128, S=s)
        if k == _warp:
            const.update(W=4)
        else:
            const.update(BULK=bulk)
        if k == _ws:
            const.update(NATIVE=True, ST=3)
        sig = dict(
            zip(
                k.arg_names,
                [
                    "*fp8e4nv",
                    "*fp8e4nv" if k == _warp else desc,
                    "*i32",
                    "*i32",
                    "*i32",
                    "*i32",
                    "*bf16",
                    "*fp32",
                    "i32",
                    "i32",
                ]
                + ["constexpr"] * len(const),
                strict=True,
            )
        )
        options = dict(num_warps=4)
        options.update(dict(maxnreg=120) if k == _ws else {})
        compiled = triton.compile(
            GluonASTSource(k, sig, const), target=GPUTarget("cuda", arch, 32), options=options
        )
        print(
            f"SM{arch} {k.__name__} H={h} {len(compiled.asm['cubin'])} B cubin, "
            f"{compiled.metadata.shared} B smem"
        )
