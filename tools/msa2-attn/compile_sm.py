"""Compile a prefill candidate for a Blackwell target without a GPU (not a runtime test)."""

import argparse

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language._layouts import NVMMASharedLayout

from profiling.runners.attention.sparse_shared_kv_pipeline import _pipeline

p = argparse.ArgumentParser()
p.add_argument("--arch", type=int, default=100)
p.add_argument("--heads", type=int, default=16)
p.add_argument("--swiz", type=int, default=64)
p.add_argument("--width", type=int, default=64)
p.add_argument("--lookup", type=int, default=0)
p.add_argument("--soft", type=int, default=0)
p.add_argument("--bn", type=int, default=128)
p.add_argument("--stages", type=int, default=3)
p.add_argument("--normal", action="store_true")
p.add_argument("--fast", action="store_true")
p.add_argument("--ping", action="store_true")
p.add_argument("--per-page", action="store_true")
opts = p.parse_args()
if opts.fast:
    from candidates.fixed_scale import _fast as _pipeline

    opts.per_page = True
if opts.ping:
    from profiling.runners.attention.sparse_shared_kv_ping import _ping as _pipeline

    opts.per_page = True
layout = NVMMASharedLayout(opts.swiz, 8)
desc = f"tensordesc<fp8e4nv{[16, opts.width] if opts.per_page else [1, 256]},{layout!r}>"
const = dict(H=opts.heads, K=128, P=16, B=opts.bn, ST=opts.stages, PP=opts.per_page, SPEC=True)
const["LOOKUP"] = opts.lookup
const["SOFT"] = opts.soft
if opts.ping:
    const = dict(
        HT=opts.heads,
        H=opts.heads,
        K=128,
        P=16,
        B=opts.bn,
        ST=opts.stages,
        EMU=False,
        NAT=False,
        NORM=opts.normal,
    )
if opts.fast:
    const = dict(HT=opts.heads, H=opts.heads, K=128, P=16, B=128, ST=3, EMU=False, FR=32)
q_sig = (
    "*fp8e4nv" if opts.ping or opts.fast else f"tensordesc<fp8e4nv{[opts.heads, 256]},{layout!r}>"
)
if not (opts.ping or opts.fast):
    const["q_row_offset"] = 0
sig = dict(
    zip(
        _pipeline.arg_names,
        [q_sig, desc]
        + ([] if opts.ping or opts.fast else ["*fp8e4nv", "*fp8e4nv"])
        + ["*i32", "*i32", "*i32", "*i32", "*bf16"]
        + (["*i32"] if opts.fast else [])
        + ["i32"]
        + ["constexpr"] * len(const),
        strict=True,
    )
)
k = triton.compile(
    GluonASTSource(_pipeline, sig, const),
    target=GPUTarget("cuda", opts.arch, 32),
    options=dict(num_warps=4, maxnreg=120),
)
print(
    f"SM{opts.arch} H{opts.heads} perpage={opts.per_page}: {len(k.asm['cubin'])} cubin bytes, "
    f"{k.metadata.shared} B shared memory, {k.metadata.tmem_size} TMEM columns"
)
