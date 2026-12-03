# Push variant of scan_fused.py. Producer j writes its (Q_j, B_j) straight into every later rank's LOCAL receive slot
# (stores over NVLink through the symmetric-memory peer view: posted writes, unlike the remote pulls of scan_fused.py),
# then raises flag[j] in that consumer's signal pad (release, system scope). Consumer r runs one Triton kernel: for
# j = 0..r-1 wait flag[j] (acquire), read Q_j / B_j from local HBM, S = S @ Q_j + B_j. Same CUDA-graph timing.
import json, os, statistics, sys, torch, triton, triton.language as tl
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem


@triton.jit
def wait_kernel(Flags, j, ep_ptr):
    e = tl.load(ep_ptr, volatile=True).to(tl.uint32)
    while tl.atomic_add(Flags + j, 0, sem="acquire", scope="sys") < e:
        pass


@triton.jit
def bump_kernel(ep_ptr):
    tl.atomic_add(ep_ptr, 1)


@triton.jit
def signal_kernel(pad_ptrs, c, j, ep_ptr):
    # raise flag[j] in consumer c's signal pad to the current epoch (release, system scope)
    fp = tl.load(pad_ptrs + c).to(tl.pointer_type(tl.uint32)) + j
    e = tl.load(ep_ptr, volatile=True).to(tl.uint32)
    tl.atomic_xchg(fp, e, sem="release", scope="sys")


@triton.jit
def fused_scan_kernel(Recv, Flags, Out, ep_ptr, r, H: tl.constexpr, D: tl.constexpr,
                      BM: tl.constexpr, PREC: tl.constexpr):
    h = tl.program_id(0); mb = tl.program_id(1)
    epoch = tl.load(ep_ptr, volatile=True).to(tl.uint32)
    rows = mb * BM + tl.arange(0, BM); cols = tl.arange(0, D)
    S = tl.zeros((BM, D), dtype=tl.float32)
    for j in range(0, r):
        while tl.atomic_add(Flags + j, 0, sem="acquire", scope="sys") < epoch:
            pass
        base = Recv + j * 2 * H * D * D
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
    buf = symm_mem.empty(N * W * 2 * HDD, dtype=torch.float32, device=dev)  # [iter][src rank] receive slots
    hdl = symm_mem.rendezvous(buf, grp.group_name)
    buf_ptrs = torch.tensor(hdl.buffer_ptrs, dtype=torch.int64, device=dev)
    flag_ptrs = torch.tensor(hdl.signal_pad_ptrs, dtype=torch.int64, device=dev)
    my_flag = hdl.get_signal_pad(r, (W,), dtype=torch.uint32)
    peer = {c: hdl.get_buffer(c, (N, W, 2, H, D, D), torch.float32) for c in range(r + 1, W)}
    local = torch.empty(2, H, D, D, device=dev)
    ep = torch.zeros(1, dtype=torch.int32, device=dev)
    slots = buf.view(N, W, 2, H, D, D)
    out = torch.empty(N, H, D, D, device=dev)
    send = torch.empty(N, 2, H, D, D, device=dev); recv = torch.empty(N, W, 2, H, D, D, device=dev)
    S_ref = torch.empty(N, H, D, D, device=dev)
    ev = lambda: torch.cuda.Event(enable_timing=True)

    def reset():
        torch.cuda.synchronize(); dist.barrier()
        my_flag.zero_(); ep.zero_()
        if "tflag" in globals_: globals_["tflag"].zero_()
        torch.cuda.synchronize(); dist.barrier()
    globals_ = {}

    def body_fused(BM, PREC):
        def f():
            for i in range(N):
                bump_kernel[(1,)](ep)
                local[0].copy_(Q); local[1].copy_(B)                   # producer epilogue writes
                for c in range(r + 1, W):                              # nearest consumer first
                    peer[c][i, r].copy_(local)
                    signal_kernel[(1,)](flag_ptrs, c, r, ep)
                fused_scan_kernel[(H, D // BM)](slots[i], my_flag, out[i], ep, r, H=H, D=D, BM=BM,
                                                PREC=PREC, num_warps=8 if BM >= 64 else 4)
        return f

    def body_nccl():
        for i in range(N):
            send[i, 0].copy_(Q); send[i, 1].copy_(B)
            dist.all_gather_into_tensor(recv[i].view(-1), send[i].view(-1))
            S_ref[i].zero_()
            for j in range(r):
                S_ref[i] = torch.baddbmm(recv[i, j, 1], S_ref[i], recv[i, j, 0])

    # Baseline 2: NCCL all-gather + FlashInfer cake split_scan (kernel_flashkda_split_scan_bf16_m128, <= 32 heads/call).
    # Rank r scans P = r + 1 parts: B_0..B_r fp32, Q_1..Q_r bf16 -> carry[r-1] = S_in(r).
    from flashinfer.kda_prefill import _get_cake_kda_affine_module_bundle
    cake = _get_cake_kda_affine_module_bundle("sm100a").scan
    P = r + 1; HS = 32
    cB = [torch.empty(P, HS, D, D, device=dev) for _ in range(H // HS)]
    cQ = [torch.empty(max(P - 1, 1), HS, D, D, device=dev, dtype=torch.bfloat16) for _ in range(H // HS)]
    cC = [torch.empty(max(P - 1, 1), HS, D, D, device=dev) for _ in range(H // HS)]
    def body_nccl_cake():
        for i in range(N):
            send[i, 0].copy_(Q); send[i, 1].copy_(B)
            dist.all_gather_into_tensor(recv[i].view(-1), send[i].view(-1))
            if r == 0: continue
            st = torch.cuda.current_stream().cuda_stream
            for k in range(H // HS):
                cB[k].copy_(recv[i, :P, 1, k * HS:(k + 1) * HS]); cQ[k].copy_(recv[i, 1:P, 0, k * HS:(k + 1) * HS])
                cake.run(cB[k], cQ[k], cC[k], HS, P, 32 * HS, 1, 1, st)

    # Existing fast scan (scan2.py "pingpong"): first state is B_0, then baddbmm into the other buffer; cuBLAS with
    # TF32 allowed (56.7 us for 7 steps H64 in a graph on one GPU, err 4.3e-4) or fp32.
    pp = [torch.empty(N, H, D, D, device=dev) for _ in range(2)]
    def scan_pp(i, src, wait=None):
        for j in range(r):
            if wait: wait(j)
            if j == 0: pp[0][i].copy_(src(0, 1))
            else: torch.baddbmm(src(j, 1), pp[(j - 1) % 2][i], src(j, 0), out=pp[j % 2][i])
        return pp[(r - 1) % 2][i]
    def body_nccl_pp():
        for i in range(N):
            send[i, 0].copy_(Q); send[i, 1].copy_(B)
            dist.all_gather_into_tensor(recv[i].view(-1), send[i].view(-1))
            scan_pp(i, lambda j, k: recv[i, j, k])
    def body_push_pp():
        for i in range(N):
            bump_kernel[(1,)](ep)
            local[0].copy_(Q); local[1].copy_(B)
            for c in range(r + 1, W):
                peer[c][i, r].copy_(local)
                signal_kernel[(1,)](flag_ptrs, c, r, ep)
            scan_pp(i, lambda j, k: slots[i, j, k], wait=lambda j: wait_kernel[(1,)](my_flag, j, ep))

    # Tree (Kogge-Stone) prefix over ranks of the affine maps m_r(x) = x @ Q_r + B_r. Round d = 1, 2, 4: rank r sends its
    # running composite (Q, B) (8 MiB) to rank r + d, and if r - d >= 0 composes M <- M_{r-d} then M:
    # Q = Q_p @ Q, B = B_p @ Q + B (Q product skipped in the last round). Then the inclusive B goes to r + 1 (4 MiB),
    # which is S_in(r + 1). Egress per rank <= 3 x 8 + 4 MiB instead of (W - 1 - r) x 8 MiB.
    DS = [d for d in (1, 2, 4, 8, 16) if d < W]
    tbuf = symm_mem.empty(N * (len(DS) + 1) * 2 * HDD, dtype=torch.float32, device=dev)
    th = symm_mem.rendezvous(tbuf, grp.group_name)
    tslots = tbuf.view(N, len(DS) + 1, 2, H, D, D)
    tpeer = {c: th.get_buffer(c, (N, len(DS) + 1, 2, H, D, D), torch.float32) for c in range(W)}
    tflag_ptrs = torch.tensor(th.signal_pad_ptrs, dtype=torch.int64, device=dev)
    tflag = th.get_signal_pad(r, (len(DS) + 1,), dtype=torch.uint32)
    curQ = [torch.empty(H, D, D, device=dev) for _ in range(len(DS) + 1)]
    curB = [torch.empty(H, D, D, device=dev) for _ in range(len(DS) + 1)]
    tout = torch.empty(N, H, D, D, device=dev)
    globals_["tflag"] = tflag
    def body_tree():
        for i in range(N):
            bump_kernel[(1,)](ep)
            q, b = Q, B
            for k, d in enumerate(DS):
                if r + d < W:
                    tpeer[r + d][i, k, 0].copy_(q); tpeer[r + d][i, k, 1].copy_(b)
                    signal_kernel[(1,)](tflag_ptrs, r + d, k, ep)
                if r - d >= 0:
                    wait_kernel[(1,)](tflag, k, ep)
                    qp, bp = tslots[i, k, 0], tslots[i, k, 1]
                    nb = torch.baddbmm(b, bp, q, out=curB[k])
                    if k < len(DS) - 1: q = torch.bmm(qp, q, out=curQ[k])
                    b = nb
            K = len(DS)
            if r + 1 < W:
                tpeer[r + 1][i, K, 1].copy_(b)
                signal_kernel[(1,)](tflag_ptrs, r + 1, K, ep)
            if r >= 1:
                wait_kernel[(1,)](tflag, K, ep)
                tout[i].copy_(tslots[i, K, 1])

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
    for tf in (True, False):
        torch.backends.cuda.matmul.allow_tf32 = tf
        nm = "tf32" if tf else "fp32"
        res[f"tree {nm}"] = graph_us(body_tree)
        if r: res[f"tree {nm} err"] = ((tout[N - 1].double() - ref).norm() / ref.norm()).item()
    torch.backends.cuda.matmul.allow_tf32 = False
    if os.environ.get("TREE_ONLY"):
        allr = [None] * W; dist.all_gather_object(allr, res)
        if r == 0:
            print(json.dumps({k: (round(max(x[k] for x in allr), 1) if "err" not in k else max(x.get(k, 0) for x in allr))
                              for k in allr[-1]}), flush=True)
            json.dump({"per_rank": allr}, open(sys.argv[1], "w"), indent=1)
        dist.barrier(); dist.destroy_process_group(); return
    res["nccl_ag+cake_split_scan"] = graph_us(body_nccl_cake)
    for tf in (True, False):
        torch.backends.cuda.matmul.allow_tf32 = tf
        nm = "tf32" if tf else "fp32"
        res[f"nccl_ag+pingpong {nm}"] = graph_us(body_nccl_pp)
        if r: res[f"nccl_ag+pingpong {nm} err"] = ((pp[(r - 1) % 2][N - 1].double() - ref).norm() / ref.norm()).item()
        res[f"push+wait+pingpong {nm}"] = graph_us(body_push_pp)
        if r: res[f"push+wait+pingpong {nm} err"] = ((pp[(r - 1) % 2][N - 1].double() - ref).norm() / ref.norm()).item()
    torch.backends.cuda.matmul.allow_tf32 = False
    if r:
        cs = torch.cat([c[r - 1] for c in cC], dim=0).double()
        res["nccl_ag+cake_split_scan err"] = ((cs - ref).norm() / ref.norm()).item()
    for BM in (128, 64, 32):
        for PREC in ("tf32x3", "tf32"):
            if BM == 32: continue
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
