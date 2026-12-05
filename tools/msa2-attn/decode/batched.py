"""Cold-CUPTI, full independent physical KV pools, matched oracle-checked candidates."""

import argparse
import importlib.util
import math
from functools import lru_cache
from pathlib import Path

import torch

from profiling.profilers import cupti_kernel_profiler as cp
from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference


def force_displacement(mib=256):
    original = cp.default_l2_flush_bytes
    native = original(0)
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    cp.default_l2_flush_bytes = lambda device=0: max(
        mib << 20, 2 * int(torch.cuda.get_device_properties(device).L2_cache_size)
    )
    print(f"L2,{int(l2)},{int(native)},{cp.default_l2_flush_bytes(0)}", flush=True)


def physical_inputs(rows, context, heads, group):
    q, old, blocks, oldtab, oldreq, pos, out = make_inputs(
        rows, context, heads, 256, 192, 16, 128, group
    )
    del old, oldtab, oldreq
    requests = math.ceil(rows / group)
    pages = math.ceil(context / 16)
    gen = torch.Generator(device=q.device).manual_seed(3945)
    pool = requests * pages * 16 * 256
    if pool + (2 << 30) > torch.cuda.mem_get_info(q.device)[0] + torch.cuda.memory_reserved(
        q.device
    ) - torch.cuda.memory_allocated(q.device):
        raise MemoryError(f"requested {pool} B full KV pool")
    kv = (
        torch.randint(
            0, 256, (requests * pages * 16, 256), generator=gen, device=q.device, dtype=torch.uint8
        )
        .bitwise_and_(0xBF)
        .view(torch.float8_e4m3fn)
    )
    tab = torch.randperm(
        requests * pages, device=q.device, dtype=torch.int32, generator=gen
    ).reshape(requests, pages)
    req = torch.arange(rows, device=q.device, dtype=torch.int32) // group
    return q, kv, blocks, tab, req, pos, out


@lru_cache(maxsize=4)
def external_native(path):
    # Evaluation of a separately frozen artifact, never imported by a registered runner.
    spec = importlib.util.spec_from_file_location("study_sparse_native", Path(path) / "backend.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_launch


def run(b, c, h, g, repeats, backends, native_path=None):
    r = b * g
    args = physical_inputs(r, c, h, g)
    ix = sorted({0, r // 2, r - 1})
    expected = torch.stack([reference(args, 16, i) for i in ix])
    calls = []
    for name in backends:
        if name == "cute":
            from profiling.runners.attention.sparse_shared_kv_cute_decode import make_launch
        elif name == "cute_swap":
            from profiling.runners.attention.sparse_shared_kv_cute_batched import make_launch
        elif name == "split":
            from profiling.runners.attention.sparse_shared_kv_decode import make_launch
        elif name == "gluon_paged_tcgen05":
            from profiling.runners.attention.sparse_shared_kv_explorer_gluon import make_launch
        elif name == "flashmla_native":
            if not native_path:
                raise ValueError("--native-path must name the frozen native build")
            make_launch = external_native(native_path)
        elif name == "triton":
            from profiling.runners.attention.sparse_shared_kv_triton import make_launch
        else:
            raise ValueError(name)
        f = make_launch(args, 16)
        args[-1].fill_(float("nan"))
        f()
        torch.cuda.synchronize()
        check_output(args[-1][ix], expected)
        calls.append((name, f))
    for rep in range(repeats):
        for name, f in calls if rep % 2 == 0 else reversed(calls):
            u = Timer.cupti(f, warmup=2, min_duration_ms=5, min_rep=12, max_rep=60) * 1000
            print(f"BATCH,{h},{b},{g},{c},{name},{rep},{args[1].numel()},{u:.3f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-path", type=Path)
    p.add_argument("--heads", type=int, required=True)
    p.add_argument("--group", type=int, required=True)
    p.add_argument("--context", type=int, nargs="+", required=True)
    p.add_argument("--requests", nargs="+", type=int, required=True)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--backends", nargs="+", default=["split", "cute"])
    a = p.parse_args()
    force_displacement()
    for context in a.context:
        for b in a.requests:
            run(b, context, a.heads, a.group, a.repeats, a.backends, a.native_path)
