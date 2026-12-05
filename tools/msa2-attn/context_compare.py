"""Compare TRTLLM generation to head-as-token noncausal paged context attention.

A query row's heads share exactly the same selected pages, unlike neighbouring
query tokens. Packing only heads as the virtual sequence does not change attention.
"""

import torch
import triton

from profiling.runners.attention.sparse_shared_kv_trtllm import _remap, _suffix


def make_launch(args, page):
    from flashinfer.prefill import trtllm_batch_context_with_kv_cache

    q, kv, b, tab, req, pos, out = args
    r, h, d = q.shape
    v = out.shape[-1]
    k = b.shape[1]
    kv = kv.view(-1, 1, 1, page, d)
    q = q.reshape(r * h, 1, d)
    workspace = torch.zeros(128 << 20, device=q.device, dtype=torch.uint8)
    mapped = torch.zeros_like(b)
    lens = torch.empty(r, device=q.device, dtype=torch.int32)
    qstarts = torch.arange(r + 1, device=q.device, dtype=torch.int32) * h
    ks = torch.zeros(r + 1, device=q.device, dtype=torch.int32)
    full = torch.empty((r * h, 1, d), dtype=torch.bfloat16, device=q.device)

    def launch():
        _remap[(r,)](
            b, tab, req, pos, mapped, lens, tab.stride(0), k, page, triton.next_power_of_2(k)
        )
        torch.cumsum(lens, 0, out=ks[1:])
        trtllm_batch_context_with_kv_cache(
            q,
            kv,
            workspace,
            mapped,
            lens,
            h,
            k * page,
            d**-0.5,
            1.0,
            r,
            qstarts,
            ks,
            out=full,
            out_dtype=torch.bfloat16,
            causal=False,
        )
        _suffix[(r, triton.cdiv(h * v, 1024))](full, out, lens, h, d, v)
        return out

    return launch
