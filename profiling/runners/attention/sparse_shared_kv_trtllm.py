"""Comparator: price each full query token as a virtual request with its selected pages.
Includes logical-to-physical compaction, TRTLLM-gen on shared KV, and compact
BF16 V-suffix store. No block/token expansion or input conversion is free.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _remap(B, TAB, REQ, POS, MAPPED, LEN, C, K: tl.constexpr, P: tl.constexpr, N: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, N)
    b = tl.load(B + row * K + i, i < K, other=-1)
    pos = tl.load(POS + row)
    req = tl.load(REQ + row)
    whole = (b >= 0) & (b < pos // P)
    local = b == pos // P
    dst = tl.cumsum(whole.to(tl.int32), 0) - 1
    n = tl.sum(whole.to(tl.int32), 0)
    phys = tl.load(TAB + req * C + b, (whole | local), other=0)
    tl.store(MAPPED + row * K + dst, phys, whole)
    tl.store(
        MAPPED + row * K + n, tl.sum(tl.where(local, phys, 0), 0), tl.sum(local.to(tl.int32), 0) > 0
    )
    tl.store(LEN + row, n * P + tl.sum(local.to(tl.int32), 0) * (pos % P + 1))


@triton.jit
def _suffix(FULL, OUT, LENS, H: tl.constexpr, D: tl.constexpr, V: tl.constexpr):
    row = tl.program_id(0)
    k = tl.program_id(1) * 1024 + tl.arange(0, 1024)
    o = tl.load(
        FULL + row * H * D + (k // V) * D + D - V + k % V,
        (k < H * V) & (tl.load(LENS + row) > 0),
        other=0.0,
    )
    tl.store(OUT + row * H * V + k, o, k < H * V)


def make_launch(args, page):
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache

    q, kv, b, tab, req, pos, out = args
    r, h, d = q.shape
    v = out.shape[-1]
    k = b.shape[1]
    kv = kv.view(-1, 1, 1, page, d)
    workspace = torch.zeros(128 << 20, device=q.device, dtype=torch.uint8)
    mapped = torch.zeros_like(b)
    lens = torch.empty(r, device=q.device, dtype=torch.int32)
    full = torch.empty((r, h, d), device=q.device, dtype=torch.bfloat16)

    def launch():
        _remap[(r,)](
            b, tab, req, pos, mapped, lens, tab.stride(0), k, page, triton.next_power_of_2(k)
        )
        trtllm_batch_decode_with_kv_cache(
            q,
            kv,
            workspace,
            mapped,
            lens,
            k * page,
            bmm1_scale=d**-0.5,
            out=full,
            out_dtype=torch.bfloat16,
            backend="trtllm-gen",
        )
        _suffix[(r, triton.cdiv(h * v, 1024))](full, out, lens, h, d, v)
        return out

    return launch
