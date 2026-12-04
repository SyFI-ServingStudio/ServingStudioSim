# Fused KDA CP state exchange + scan (MegaMoE-style: no separate all-gather).
# Each rank writes its (Q_r, B_r) fp32 [2, H, D, D] into a symmetric-memory buffer and raises a release flag
# (system scope) in its own signal pad. Rank r runs ONE Triton kernel: for j = 0..r-1 it spins (acquire) on peer j's
# flag, then reads Q_j and its rows of B_j straight from peer j's memory over NVLink and applies S = S @ Q_j + B_j.
# Rows of S are independent under right-multiplication, so the grid is heads x row blocks; S stays in registers.
# Data from rank j is consumed as soon as it lands, so transfer and compute overlap inside the kernel.
# Baseline in the same harness: NCCL all_gather_into_tensor + torch.baddbmm scan (the current CP path).
# Timed per rank from "my (Q, B) is ready" to "S_in ready"; reports per-rank medians and the max-rank.
# usage: torchrun --nproc-per-node N scan_fused.py out.json
import json, os, statistics, sys, torch, triton, triton.language as tl
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem


@triton.jit
def signal_kernel(flag_ptr, ep_ptr):
    # one launch per iteration: bump my local epoch and publish it (release, system scope) to my signal pad
    e = tl.atomic_add(ep_ptr, 1) + 1
    tl.atomic_xchg(flag_ptr, e.to(tl.uint32), sem="release", scope="sys")


@triton.jit
def fused_scan_kernel(buf_ptrs, flag_ptrs, Out, ep_ptr, slot_off, r, H: tl.constexpr, D: tl.constexpr,
                      BM: tl.constexpr, PREC: tl.constexpr):
    h = tl.program_id(0); mb = tl.program_id(1)
    epoch = tl.load(ep_ptr, volatile=True).to(tl.uint32)
    rows = mb * BM + tl.arange(0, BM); cols = tl.arange(0, D)
    S = tl.zeros((BM, D), dtype=tl.float32)
    for j in range(0, r):
        fp = tl.load(flag_ptrs + j).to(tl.pointer_type(tl.uint32))
        while tl.atomic_add(fp, 0, sem="acquire", scope="sys") < epoch:
            pass
        base = tl.load(buf_ptrs + j).to(tl.pointer_type(tl.float32)) + slot_off
        q = tl.load(base + h * D * D + cols[:, None] * D + cols[None, :], cache_modifier=".cv")
        b = tl.load(base + (H + h) * D * D + rows[:, None] * D + cols[None, :], cache_modifier=".cv")
        S = tl.dot(S, q, input_precision=PREC) + b
    tl.store(Out + h * D * D + rows[:, None] * D + cols[None, :], S)


def main():
    dist.init_process_group("nccl")
    r, W = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"])); torch.cuda.set_device(dev)
    H, D, N, REP = 64, 128, 20, 20          # N iterations back to back inside one CUDA graph; REP graph replays
    HDD = H * D * D
    g = torch.Generator(device=dev).manual_seed(1234 + r)
    # Q near-orthogonal x decay (like a real chunk map), B unit-scale.
    Q = torch.linalg.qr(torch.randn(H, D, D, device=dev, generator=g))[0] * 0.9
    B = torch.randn(H, D, D, device=dev, generator=g)
    grp = dist.group.WORLD
    buf = symm_mem.empty(N * 2 * HDD, dtype=torch.float32, device=dev)     # one slot per iteration (no reuse race)
    hdl = symm_mem.rendezvous(buf, grp.group_name)
    buf_ptrs = torch.tensor(hdl.buffer_ptrs, dtype=torch.int64, device=dev)
    flag_ptrs = torch.tensor(hdl.signal_pad_ptrs, dtype=torch.int64, device=dev)
    my_flag = hdl.get_signal_pad(r, (1,), dtype=torch.uint32)
    ep = torch.zeros(1, dtype=torch.int32, device=dev)
    slots = buf.view(N, 2, H, D, D)
    out = torch.empty(N, H, D, D, device=dev)
    send = torch.empty(N, 2, H, D, D, device=dev); recv = torch.empty(N, W, 2, H, D, D, device=dev)
    S_ref = torch.empty(N, H, D, D, device=dev)
    ev = lambda: torch.cuda.Event(enable_timing=True)

    def reset():
        torch.cuda.synchronize(); dist.barrier()
        my_flag.zero_(); ep.zero_(); torch.cuda.synchronize(); dist.barrier()

    def body_fused(BM, PREC):
        def f():
            for i in range(N):
                slots[i, 0].copy_(Q); slots[i, 1].copy_(B)           # producer epilogue writes
                signal_kernel[(1,)](my_flag, ep)
                fused_scan_kernel[(H, D // BM)](buf_ptrs, flag_ptrs, out[i], ep, i * 2 * HDD, r, H=H, D=D, BM=BM,
                                                PREC=PREC, num_warps=8 if BM >= 64 else 4)
        return f

    def body_nccl():
        for i in range(N):
            send[i, 0].copy_(Q); send[i, 1].copy_(B)
            dist.all_gather_into_tensor(recv[i].view(-1), send[i].view(-1))
            S_ref[i].zero_()
            for j in range(r):
                S_ref[i] = torch.baddbmm(recv[i, j, 1], S_ref[i], recv[i, j, 0])

    def graph_us(body):
        # eager warm-up (JIT compile, NCCL init), then capture N iterations, replay REP times.
        reset(); body(); torch.cuda.synchronize()
        reset()
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s), torch.cuda.graph(gr, stream=s):
            body()
        torch.cuda.synchronize()
        ts = []
        for _ in range(REP):
            reset()
            a, b = ev(), ev(); a.record(); gr.replay(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3 / N)
        return statistics.median(ts)

    res = {"nccl_ag+baddbmm": graph_us(body_nccl)}
    ref = S_ref[N - 1].double()
    for BM in (128, 64, 32):
        for PREC in ("tf32x3", "tf32"):
            k = f"fused BM{BM} {PREC}"
            try:
                res[k] = graph_us(body_fused(BM, PREC))
                res[k + " err"] = ((out[N - 1].double() - ref).norm() / ref.norm()).item() if r else 0.0
            except Exception as e:  # noqa: BLE001
                res[k] = f"fail {type(e).__name__}: {str(e)[:160]}"
            dist.barrier()
    # floor references on this GPU: local copy + signal only, and scan math alone on local data (no remote reads)
    allr = [None] * W
    dist.all_gather_object(allr, res)
    if r == 0:
        summ = {}
        for k in res:
            if k.endswith(" err"):
                summ[k] = max(x[k] for x in allr)
            elif isinstance(res[k], float):
                summ[k] = {"max_rank_us": round(max(x[k] for x in allr), 1),
                           "per_rank_us": [round(x[k], 1) for x in allr]}
            else:
                summ[k] = res[k]
        print(json.dumps(summ), flush=True)
        json.dump({"W": W, "H": H, "N": N, "per_rank": allr, "summary": summ}, open(sys.argv[1], "w"), indent=1)
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
