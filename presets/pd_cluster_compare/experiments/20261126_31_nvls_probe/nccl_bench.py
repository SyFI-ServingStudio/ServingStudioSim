# Layer 2+3: torch symmetric memory multicast + NCCL collectives, NVLS per env NCCL_NVLS_ENABLE.
import os, time, torch, torch.distributed as dist
rank = int(os.environ["RANK"]); ws = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
tag = f"NVLS={os.environ.get('NCCL_NVLS_ENABLE','unset')} ALGO={os.environ.get('NCCL_ALGO','auto')} {os.environ.get('TAG','')}"
if os.environ.get("SYMM") == "1":
    try:
        import torch.distributed._symmetric_memory as symm
        t = symm.empty(1 << 20, dtype=torch.bfloat16, device="cuda")
        h = symm.rendezvous(t, dist.group.WORLD.group_name)
        mp = getattr(h, "multicast_ptr", None)
        if rank == 0: print(f"[symm] multicast_ptr={mp}", flush=True)
        t.fill_(1.0); torch.ops.symm_mem.multimem_all_reduce_(t, "sum", dist.group.WORLD.group_name); torch.cuda.synchronize()
        if rank == 0: print(f"[symm] multimem_all_reduce ok, value {t[0].item()} (expect {ws})", flush=True)
    except Exception as e:
        if rank == 0: print(f"[symm] FAIL {type(e).__name__}: {str(e)[:400]}", flush=True)
def bench(name, fn, nbytes, it=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); dist.barrier()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(it): fn()
    e.record(); torch.cuda.synchronize()
    ms = s.elapsed_time(e) / it
    if rank == 0: print(f"[{tag}] {name} {nbytes/2**20:.0f} MiB: {ms*1e3:.1f} us  {nbytes/ms/1e6:.0f} GB/s (bytes/time)", flush=True)
for mb in [int(v) for v in os.environ.get("SIZES_MB","8,64,256").split(",")]:
    nb = mb << 20
    x = torch.ones(nb // 2, dtype=torch.bfloat16, device="cuda")
    bench("all_reduce", lambda: dist.all_reduce(x), nb)
    part = torch.ones(nb // 2 // ws, dtype=torch.bfloat16, device="cuda"); out = torch.empty(nb // 2, dtype=torch.bfloat16, device="cuda")
    bench("all_gather(out size)", lambda: dist.all_gather_into_tensor(out, part), nb)
    bench("broadcast from 0", lambda: dist.broadcast(x, 0), nb)
dist.destroy_process_group()
