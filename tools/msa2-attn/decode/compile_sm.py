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
args = p.parse_args()
for arch in args.arch:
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
