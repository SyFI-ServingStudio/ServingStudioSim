# FlashInfer GDN prefill (flashinfer.gdn_prefill.chunk_gated_delta_rule) on the same shapes, inputs and call as
# FlashQLA's benchmark/bench_gated_delta_rule.py bench_fwd (prepare_tensors copied verbatim: l2norm q/k, logsigmoid/16
# gate with 25% of heads gate 0, h0 random, output_final_state=True). FlashQLA's image is CUDA 12.8 and FI's Blackwell
# GDN needs CUDA 13, so this runs in the FlashInfer KDA profiler image (torch 2.11 cu130). Timing: CUDA graph of 1 call,
# replayed (warm-up 10, then REP replays per sample, median of samples), matching do_bench backend="cudagraph" in spirit.
import json, math, statistics, sys, torch
import torch.nn.functional as F
from flashinfer.gdn_prefill import chunk_gated_delta_rule as fi_fwd
import flashinfer
D = 128
def l2norm(x): return F.normalize(x.float(), dim=-1).to(x.dtype)
def prep(seqlens, H):
    dev = "cuda"; T = sum(seqlens); off = [0]
    for s in seqlens: off.append(off[-1] + s)
    cu = torch.tensor(off, dtype=torch.int32, device=dev)
    q = l2norm(torch.randn(1, T, H, D, device=dev, dtype=torch.bfloat16))
    k = l2norm(torch.randn(1, T, H, D, device=dev, dtype=torch.bfloat16))
    v = torch.randn(1, T, H, D, device=dev, dtype=torch.bfloat16)
    g = F.logsigmoid(torch.randn(1, T, H, device=dev)) / 16
    beta = torch.randn(1, T, H, device=dev).sigmoid()
    h0 = torch.randn(len(seqlens), H, D, D, device=dev)
    m = torch.zeros(H, dtype=torch.bool, device=dev); m[: math.ceil(0.75 * H)] = True
    m = m[torch.randperm(H, device=dev)]; g[:, :, ~m] = 0.0
    return q, k, v, g, beta, h0, cu
def graph_ms(fn, rep=50, samples=5):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(10): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr): fn()
    out = []
    for _ in range(samples):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        torch.cuda.synchronize(); a.record()
        for _ in range(rep): gr.replay()
        b.record(); torch.cuda.synchronize(); out.append(a.elapsed_time(b) / rep)
    return statistics.median(out)
SHAPES = [[1024], [4096], [16384], [65536], [131072], [1024] * 32, [4096] * 8]
res = []
print("flashinfer", flashinfer.__version__, "torch", torch.__version__, flush=True)
for H in (8, 16, 32, 64):
    for sl in SHAPES:
        q, k, v, g, beta, h0, cu = prep(sl, H)
        call = lambda: fi_fwd(q=q.view(-1, H, D), k=k.view(-1, H, D), v=v.view(-1, H, D), g=g.view(-1, H),
                              beta=beta.view(-1, H), scale=D ** -0.5, initial_state=h0, cu_seqlens=cu,
                              output_final_state=True)
        try:
            us = graph_ms(call) * 1e3
        except Exception as e:  # noqa: BLE001
            us = float("nan"); print("fail", H, sl[:1], len(sl), type(e).__name__, str(e)[:200], flush=True)
        rec = {"heads": H, "seqlens": f"{len(sl)}x{sl[0]}", "fi_us": round(us, 1)}
        print(json.dumps(rec), flush=True); res.append(rec)
        del q, k, v, g, beta, h0; torch.cuda.empty_cache()
json.dump(res, open(sys.argv[1], "w"), indent=1)
