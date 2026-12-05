"""Hardware gather cost and flat envelope; compile gather_floor.cu first (see README)."""

import argparse
import ctypes as ct
import sys

import torch

from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs

p = argparse.ArgumentParser()
p.add_argument("--lib", required=True)
p.add_argument("--surface", required=True)
p.add_argument("--shape", nargs="+", required=True)
p.add_argument("--full-physical", action="store_true")
p.add_argument("--flush-mib", type=int)
opt = p.parse_args()
sys.path.insert(0, opt.surface)
from floor_lookup import floor_lookup  # noqa: E402 (optional external calibration surface)

if opt.flush_mib:
    from batched import force_displacement

    force_displacement(opt.flush_mib)
lib = ct.CDLL(opt.lib).run
lib.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 9 + [ct.c_int] * 4
for sh in opt.shape:
    r, c, h, g = map(int, sh.split(":"))
    if opt.full_physical:
        from batched import physical_inputs

        q, kv, b, tab, req, pos, o = physical_inputs(r, c, h, g)
    else:
        q, kv, b, tab, req, pos, o = make_inputs(r, c, h, 256, 192, 16, 128, g)

    def tokens(rows):
        idx = b[rows].long()
        offs = torch.arange(16, device="cuda")
        take = (idx[:, :, None] >= 0) & (idx[:, :, None] * 16 + offs <= pos[rows, None, None])
        page = tab[req[rows, None].long(), idx.clamp_min(0)].long()
        return (page[:, :, None] * 16 + offs)[take]

    # Reference uses integer sum of every selected packed word, not a sampled checksum.
    tok = tokens(slice(None))
    unique = tok.unique().numel()
    ref = int((q.view(torch.int32).long() & 0xFFFFFFFF).sum().item())
    kvi = kv.view(torch.int32)
    for chunk in tok.split(4096):
        ref += int((kvi[chunk].long() & 0xFFFFFFFF).sum().item())
    R = unique * 256 + q.numel() + 4 * (b.numel() + req.numel() + pos.numel())
    W = o.numel() * 2
    # Table accesses: each distinct (possibly reused) logical table cell once.
    tbl = req[:, None].long() * tab.shape[1] + b.long()
    R += 4 * tbl[(b >= 0) & (b * 16 <= pos[:, None])].unique().numel()
    try:
        flat = floor_lookup(R, W)
    except ValueError:
        flat = float("nan")
    print(f"BYTES,{sh},{unique},{R},{W},{flat:.3f}", flush=True)
    for stages in (1, 2, 4, 8):
        cols = (b.shape[1] + stages - 1) // stages + (h * 24 + 255) // 256
        sums = torch.empty((r, cols), device="cuda", dtype=torch.int64)
        ptrs = [
            torch.cuda.current_stream().cuda_stream,
            *[x.data_ptr() for x in (q, kv, b, tab, req, pos, o, sums)],
        ]
        for tma in (0, 1):

            def run(check=0):
                if lib(stages, tma, check, *ptrs, r, h, b.shape[1], tab.shape[1]):
                    raise RuntimeError("launch failed")

            o.view(torch.uint8).zero_()
            run(1)
            assert sums.sum().item() == ref
            assert (o.view(torch.uint8) == 255).all().item()
            us = Timer.cupti(run, warmup=2, min_duration_ms=5, min_rep=12, max_rep=80) * 1000
            print(f"FLOOR,{sh},{stages},{tma},{us:.3f}", flush=True)
