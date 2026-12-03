# NCCL all_gather_into_tensor on 8 B200, equal split of C rows, bf16, widths: hidden 4096 (in_proj input) and
# in_proj output 3*8192 + 64 + 2*gate_rank (~24832; glm53_kda_attn_local.rs in_proj_width). 20 back-to-back calls
# between events, median of 10 samples, per call.
import json, os, statistics, sys, torch, torch.distributed as dist
dist.init_process_group("nccl"); r, W = dist.get_rank(), dist.get_world_size()
dev = torch.device("cuda", int(os.environ["LOCAL_RANK"])); torch.cuda.set_device(dev)
res = {}
for width in (4096, 24832):
    for C in [int(x) for x in os.environ.get("AG_CS", "512,1024,2048,4096,8192,16384,32768").split(",")]:
        s = torch.randn(C // W, width, device=dev, dtype=torch.bfloat16); o = torch.empty(C, width, device=dev, dtype=torch.bfloat16)
        for _ in range(5): dist.all_gather_into_tensor(o, s)
        ts = []
        for _ in range(10):
            dist.barrier(); torch.cuda.synchronize()
            a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record()
            for _ in range(20): dist.all_gather_into_tensor(o, s)
            b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3 / 20)
        t = torch.tensor([statistics.median(ts)], device=dev); dist.all_reduce(t, op=dist.ReduceOp.MAX)
        res[f"{width}|{C}"] = round(t.item(), 1)
        if r == 0: print(width, C, res[f"{width}|{C}"], "us", round(C * width * 2 / t.item() / 1e3, 1), "GB/s recv-total", flush=True)
        del s, o
if r == 0: json.dump(res, open(sys.argv[1], "w"), indent=1)
dist.destroy_process_group()
