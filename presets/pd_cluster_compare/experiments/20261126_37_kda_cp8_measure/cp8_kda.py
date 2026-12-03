"""KDA prefill under sequence CP8, every phase measured on 8 B200 (torchrun, NCCL).

One prefill chunk of L tokens, H=64 heads, is split into 8 contiguous segments, one per rank.
The KDA recurrence is affine in the state: running a segment from initial state X ends at
X @ Q_r + B_r (state stored [H, V, K]; the transition acts on K, so it right-multiplies).
Per rank, all with the FlashInfer persistent KDA kernel called as SSEngine calls it (fwd with a
host-built plan, no per-call cu_seqlens read-back; dense q/k/v planes):

  main        real v, initial 0         -> partial output o0, final state B_r
  map         v = 0,  initial I         -> final state Q_r (output discarded)
  all-gather  (Q_r, B_r) fp32, 2 x 4 MiB per rank, NCCL all_gather_into_tensor
  scan        S_in(r) = S_in(r-1) @ Q_{r-1} + B_{r-1}  (local, r-1 batched matmuls)
  correction  v = 0,  initial S_in      -> o1;  output = o0 + o1

Correctness: rank 0 also runs the whole chunk on one GPU; the CP8 output must match it.
Timing: CUDA events per phase, median over REP iterations; "wall" is barrier-to-barrier
for the whole CP8 KDA call (max over ranks). Baselines on the same GPU: whole chunk L
(DP, one GPU) and one segment L/8 (ideal).
"""
import json, os, statistics, sys
import torch
import torch.distributed as dist
from flashinfer.kda_kernels.persistent.forward import fwd, make_plan

H, D, LB = 64, 128, -5.0
WARM, REP = 3, 15
BACKEND = "cute-dsl-persistent"


def operands(L, dev):
    g = torch.Generator(device=dev).manual_seed(42)
    n = lambda *s: torch.randn(*s, generator=g, dtype=torch.float32, device=dev)
    P = H * D
    planes = n(3, L, P).to(torch.bfloat16)  # dense q/k/v planes, as the planar short conv writes them
    raw_g = n(1, L, H, D).to(torch.bfloat16)
    beta = n(1, L, H).to(torch.bfloat16)
    a_log = torch.empty(H, dtype=torch.float32, device=dev).uniform_(1.0, 16.0, generator=g).log()
    dt_bias = n(P) * 0.1
    return planes, raw_g, beta, a_log, dt_bias


def kda(ops, s, e, state, out, plan, zero_v=None):
    # The persistent kernel as SSEngine calls it (pp_patch.kda_prefill_forward): work plan built once on the host
    # per step, so no cu_seqlens read-back per call. In-kernel q/k l2norm, gate and beta sigmoid; state in place.
    planes, raw_g, beta, a_log, dt_bias = ops
    T = e - s
    q = planes[0, s:e].view(1, T, H, D)
    k = planes[1, s:e].view(1, T, H, D)
    v = zero_v if zero_v is not None else planes[2, s:e].view(1, T, H, D)
    fwd(q, k, v, raw_g[:, s:e], beta[:, s:e], D ** -0.5, out, a_log, dt_bias, LB,
        initial_state=state, final_state=state, cu_seqlens=plan[0], plan=plan)


def main():
    dist.init_process_group("nccl")
    r, W = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    eye = torch.eye(D, device=dev).expand(1, H, D, D).contiguous()
    res = []
    for L in [int(x) for x in sys.argv[2].split(",")]:
        seg = L // W
        s, e = r * seg, (r + 1) * seg
        ops = operands(L, dev)
        # One plan per concurrent call: a plan owns its inter-CTA handoff buffers.
        p_main, p_map, p_corr = (make_plan([0, seg], H, dev) for _ in range(3))
        p_full = make_plan([0, L], H, dev)
        zv = torch.zeros(1, seg, H, D, dtype=torch.bfloat16, device=dev)
        o0 = torch.empty(1, seg, H, D, dtype=torch.bfloat16, device=dev)
        o1 = torch.empty_like(o0)
        junk = torch.empty_like(o0)
        B = torch.empty(1, H, D, D, device=dev)
        Q = torch.empty_like(B)
        S_in = torch.empty_like(B)
        send = torch.empty(2, H, D, D, device=dev)
        recv = torch.empty(W, 2, H, D, D, device=dev)
        ev = {k: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for k in ("main", "map", "allgather", "scan", "correction", "wall")}

        def step(times):
            def t(name, fn):
                a, b = ev[name]; a.record(); fn(); b.record()
            dist.barrier(); torch.cuda.synchronize()
            ev["wall"][0].record()
            t("main", lambda: (B.zero_(), kda(ops, s, e, B, o0, p_main)))
            t("map", lambda: (Q.copy_(eye), kda(ops, s, e, Q, junk, p_map, zero_v=zv)))
            def ag():
                send[0].copy_(Q[0]); send[1].copy_(B[0])
                dist.all_gather_into_tensor(recv.view(-1), send.view(-1))
            t("allgather", ag)
            def scan():
                S_in.zero_()
                for j in range(r):
                    S_in[0] = torch.baddbmm(recv[j, 1], S_in[0], recv[j, 0])
            t("scan", scan)
            t("correction", lambda: kda(ops, s, e, S_in, o1, p_corr, zero_v=zv))
            o0.add_(o1)
            ev["wall"][1].record()
            torch.cuda.synchronize()
            if times is not None:
                for k, (a, b) in ev.items():
                    times[k].append(a.elapsed_time(b) * 1e3)

        for _ in range(WARM):
            step(None)
        times = {k: [] for k in ev}
        for _ in range(REP):
            step(times)
        med = {k: statistics.median(v) for k, v in times.items()}

        # Variant: main and map are independent, so launch them on two streams; wall only.
        sA, sB = torch.cuda.Stream(), torch.cuda.Stream()
        def step_overlap():
            cur = torch.cuda.current_stream()
            dist.barrier(); torch.cuda.synchronize()
            ev["wall"][0].record()
            sA.wait_stream(cur); sB.wait_stream(cur)
            with torch.cuda.stream(sA):
                B.zero_(); kda(ops, s, e, B, o0, p_main)
            with torch.cuda.stream(sB):
                Q.copy_(eye); kda(ops, s, e, Q, junk, p_map, zero_v=zv)
            cur.wait_stream(sA); cur.wait_stream(sB)
            send[0].copy_(Q[0]); send[1].copy_(B[0])
            dist.all_gather_into_tensor(recv.view(-1), send.view(-1))
            S_in.zero_()
            for j in range(r):
                S_in[0] = torch.baddbmm(recv[j, 1], S_in[0], recv[j, 0])
            kda(ops, s, e, S_in, o1, p_corr, zero_v=zv)
            o0.add_(o1)
            ev["wall"][1].record()
            torch.cuda.synchronize()
            return ev["wall"][0].elapsed_time(ev["wall"][1]) * 1e3
        for _ in range(WARM):
            step_overlap()
        med["wall_overlap_main_map"] = statistics.median([step_overlap() for _ in range(REP)])

        # Variant: all-gather + scan alone (inputs already in send), serial vs pipelined by head chunk. Heads are
        # independent through the scan, so chunk k's scan runs while chunk k+1 is still being gathered.
        def ag_scan(K):
            hc = H // K
            sk = send.view(2, K, hc, D, D).transpose(0, 1).contiguous()          # [K, 2, hc, D, D]
            rk = torch.empty(K, W, 2, hc, D, D, device=dev)
            Sk = torch.empty(K, hc, D, D, device=dev)
            def run():
                dist.barrier(); torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                works = [dist.all_gather_into_tensor(rk[k].view(-1), sk[k].view(-1), async_op=True) for k in range(K)]
                for k in range(K):
                    works[k].wait()
                    Sk[k].zero_()
                    for j in range(r):
                        Sk[k] = torch.baddbmm(rk[k, j, 1], Sk[k], rk[k, j, 0])
                b.record(); torch.cuda.synchronize()
                return a.elapsed_time(b) * 1e3
            for _ in range(WARM): run()
            return statistics.median([run() for _ in range(REP)])
        for K in (1, 2, 4, 8):
            med[f"ag_scan_k{K}"] = ag_scan(K)
        # wall = slowest rank
        wall = torch.tensor([med["wall"]], device=dev); dist.all_reduce(wall, op=dist.ReduceOp.MAX)

        # correctness vs whole-chunk single GPU on rank 0
        full_out = torch.empty(1, L, H, D, dtype=torch.bfloat16, device=dev) if r == 0 else None
        gathered = [torch.empty_like(o0) for _ in range(W)] if r == 0 else None
        dist.gather(o0, gathered, dst=0)
        rec = {"L": L, "seg": seg, "rank": r, "phase_us": med}
        per_rank = [None] * W
        dist.all_gather_object(per_rank, med)
        if r == 0:
            st = torch.zeros(1, H, D, D, device=dev)
            kda(ops, 0, L, st, full_out, p_full)
            cp = torch.cat(gathered, dim=1).float(); ref = full_out.float()
            err = ((cp - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
            # baselines on this GPU: whole chunk (DP) and one segment (ideal)
            def bench(fn):
                for _ in range(WARM): fn()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ts = []
                for _ in range(REP):
                    torch.cuda.synchronize(); a.record(); fn(); b.record(); torch.cuda.synchronize()
                    ts.append(a.elapsed_time(b) * 1e3)
                return statistics.median(ts)
            full_us = bench(lambda: (st.zero_(), kda(ops, 0, L, st, full_out, p_full)))
            seg_us = bench(lambda: (B.zero_(), kda(ops, 0, seg, B, o0, p_main)))
            rec = {"L": L, "seg": seg, "rmse_ratio_vs_single": err, "wall_us_max_rank": wall.item(),
                   "single_gpu_full_us": full_us, "single_gpu_segment_us": seg_us,
                   "per_rank_phase_us": per_rank}
            print(json.dumps({k: rec[k] for k in ("L", "seg", "rmse_ratio_vs_single", "wall_us_max_rank",
                                                  "single_gpu_full_us", "single_gpu_segment_us")}),
                  json.dumps({k: round(v, 1) for k, v in per_rank[W - 1].items()}), flush=True)
            res.append(rec)
        del ops; torch.cuda.empty_cache()
    if r == 0:
        json.dump(res, open(sys.argv[1], "w"), indent=1)
    dist.destroy_process_group()


main()
