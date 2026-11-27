"""Triton flag kernels for runners that move data through torch symmetric memory.

A producer copies into a consumer's buffer through a peer view, then raises a
flag in the consumer's signal pad to the current epoch (release, system
scope); the consumer spins until its flag reaches the epoch (acquire). The
epoch is a device counter each call bumps once, so the flags only grow and a
CUDA graph of many calls needs no reset between them.

Imported only inside a worker rank (it imports Triton at module scope).
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def bump_kernel(epoch_ptr):
    tl.atomic_add(epoch_ptr, 1)


@triton.jit
def signal_kernel(pad_ptrs, consumer, flag, epoch_ptr):
    """Raise ``flag`` in rank ``consumer``'s signal pad to the current epoch."""
    pad = tl.load(pad_ptrs + consumer).to(tl.pointer_type(tl.uint32)) + flag
    epoch = tl.load(epoch_ptr, volatile=True).to(tl.uint32)
    tl.atomic_xchg(pad, epoch, sem="release", scope="sys")


@triton.jit
def wait_kernel(flags, flag, epoch_ptr):
    """Spin until this rank's ``flag`` reaches the current epoch."""
    epoch = tl.load(epoch_ptr, volatile=True).to(tl.uint32)
    while tl.atomic_add(flags + flag, 0, sem="acquire", scope="sys") < epoch:
        pass
