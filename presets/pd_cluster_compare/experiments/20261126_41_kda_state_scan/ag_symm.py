# All-gather alternatives for the KDA CP state (Q, B) fp32, per-rank 1 / 4 / 8 MiB on 8 B200, against NCCL:
#   nccl            dist.all_gather_into_tensor
#   multimem        torch.ops.symm_mem.multimem_all_gather_out (NVLS multimem stores, symm_mem CUDA backend)
#   low_contention  torch.ops.symm_mem._low_contention_all_gather (copy-engine pulls, input already in symm memory)
#   nvshmem_a2a     NVSHMEM backend: nvshmem_all_to_all with my chunk replicated W times (= all-gather)
#   nvshmem_bcast   NVSHMEM backend: nvshmem_broadcast from each of the W roots
# Mode by env SYMM_BACKEND=CUDA (first three) or NVSHMEM (last two; set_backend before any allocation).
# Timing: 20 back-to-back calls between CUDA events, median of 10 samples, max over ranks.
import json, os, statistics, sys, torch, torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
BK = os.environ.get("SYMM_BACKEND", "CUDA")
if BK == "NVSHMEM": symm_mem.set_backend("NVSHMEM")
dist.init_process_group("nccl"); r, W = dist.get_rank(), dist.get_world_size()
dev = torch.device("cuda", int(os.environ["LOCAL_RANK"])); torch.cuda.set_device(dev)
gn = dist.group.WORLD.group_name
def bench(fn):
    for _ in range(5): fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(10):
        dist.barrier(); torch.cuda.synchronize()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record()
        for _ in range(20): fn()
        b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3 / 20)
    t = torch.tensor([statistics.median(ts)], device=dev); dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return round(t.item(), 1)
res = {"backend": BK, "nvshmem_available": symm_mem.is_nvshmem_available()}
for mib in (1, 4, 8):
    n = mib * (1 << 20) // 4
    ref_in = torch.full((n,), float(r), device=dev)
    out_ref = torch.empty(W * n, device=dev); dist.all_gather_into_tensor(out_ref, ref_in)
    def check(o): return bool(torch.equal(o.view(-1), out_ref))
    if BK == "CUDA":
        res[f"nccl {mib}MiB"] = bench(lambda: dist.all_gather_into_tensor(out_ref, ref_in))
        try:
            inp = symm_mem.empty(n, device=dev, dtype=torch.float32); inp.copy_(ref_in); symm_mem.rendezvous(inp, gn)
            out = symm_mem.empty(W * n, device=dev, dtype=torch.float32); symm_mem.rendezvous(out, gn)
            torch.ops.symm_mem.multimem_all_gather_out(inp, gn, out); torch.cuda.synchronize()
            res[f"multimem {mib}MiB ok"] = check(out)
            res[f"multimem {mib}MiB"] = bench(lambda: torch.ops.symm_mem.multimem_all_gather_out(inp, gn, out))
        except Exception as e: res[f"multimem {mib}MiB"] = f"fail {type(e).__name__}: {str(e)[:150]}"
        try:
            o = torch.ops.symm_mem._low_contention_all_gather(inp, gn); torch.cuda.synchronize()
            res[f"low_contention {mib}MiB ok"] = check(o)
            res[f"low_contention {mib}MiB"] = bench(lambda: torch.ops.symm_mem._low_contention_all_gather(inp, gn))
        except Exception as e: res[f"low_contention {mib}MiB"] = f"fail {type(e).__name__}: {str(e)[:150]}"
    else:
        try:
            src = symm_mem.empty(W * n, device=dev, dtype=torch.float32); src.copy_(ref_in.repeat(W)); symm_mem.rendezvous(src, gn)
            dst = symm_mem.empty(W * n, device=dev, dtype=torch.float32); symm_mem.rendezvous(dst, gn)
            torch.ops.symm_mem.nvshmem_all_to_all(src, dst, gn); torch.cuda.synchronize()
            res[f"nvshmem_a2a {mib}MiB ok"] = check(dst)
            res[f"nvshmem_a2a {mib}MiB"] = bench(lambda: torch.ops.symm_mem.nvshmem_all_to_all(src, dst, gn))
        except Exception as e: res[f"nvshmem_a2a {mib}MiB"] = f"fail {type(e).__name__}: {str(e)[:150]}"
        try:
            bufs = symm_mem.empty(W * n, device=dev, dtype=torch.float32); symm_mem.rendezvous(bufs, gn)
            bufs.view(W, n)[r].copy_(ref_in); torch.cuda.synchronize(); dist.barrier()
            def bc():
                for root in range(W): torch.ops.symm_mem.nvshmem_broadcast(bufs.view(W, n)[root], root, gn)
            bc(); torch.cuda.synchronize(); res[f"nvshmem_bcast {mib}MiB ok"] = check(bufs)
            res[f"nvshmem_bcast {mib}MiB"] = bench(bc)
        except Exception as e: res[f"nvshmem_bcast {mib}MiB"] = f"fail {type(e).__name__}: {str(e)[:150]}"
    if r == 0: print(json.dumps({k: v for k, v in res.items() if f"{mib}MiB" in k}), flush=True)
if r == 0: json.dump(res, open(sys.argv[1], "w"), indent=1)
dist.barrier(); dist.destroy_process_group()
