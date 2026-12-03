# KDA CP state scan, better implementations (one B200). S_in(7) = 7 steps of S = S @ Q_j + B_j, 64 heads x 128 x 128.
# Inputs are realistic: Q from an actual KDA segment map (contractive, ~decay), here approximated by random
# orthogonal * 0.9 so products neither blow up nor vanish; B random. Error vs a float64 reference.
import json, statistics, torch
dev = torch.device("cuda"); H, D, R = 64, 128, 7
g = torch.Generator(device=dev).manual_seed(0)
Q = torch.linalg.qr(torch.randn(R, H, D, D, device=dev, dtype=torch.float64, generator=g))[0] * 0.9
B = torch.randn(R, H, D, D, device=dev, dtype=torch.float64, generator=g)
ref = torch.zeros(H, D, D, device=dev, dtype=torch.float64)
for j in range(R): ref = ref @ Q[j] + B[j]
Q32, B32 = Q.float().contiguous(), B.float().contiguous()
Qbf = Q32.to(torch.bfloat16)
def t(fn, n=50):
    for _ in range(5): fn()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True); ts = []
    for _ in range(n):
        torch.cuda.synchronize(); a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn()
    torch.cuda.current_stream().wait_stream(s)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr): fn()
    return gr.replay
buf = [torch.zeros(H, D, D, device=dev), torch.zeros(H, D, D, device=dev)]
def pingpong():  # first step is just B_0 (S_in starts at 0), then baddbmm into the other buffer: 6 GEMM launches, no copies
    buf[0].copy_(B32[0])
    for j in range(1, R): torch.baddbmm(B32[j], buf[(j - 1) % 2], Q32[j], out=buf[j % 2])
    return buf[(R - 1) % 2]
def naive():  # what cp8_kda.py / scan.py did
    S = buf[0]; S.zero_()
    for j in range(R): S.copy_(torch.baddbmm(B32[j], S, Q32[j]))
    return S
def bf16():  # S kept fp32, cast to bf16 for the GEMM, fp32 accumulate via addmm on bf16 inputs -> output bf16, then add in fp32
    S = B32[0].clone()
    for j in range(1, R): S = torch.bmm(S.to(torch.bfloat16), Qbf[j]).float() + B32[j]
    return S
res = {}
for name, fn, tf32 in [("naive fp32", naive, False), ("pingpong fp32", pingpong, False), ("pingpong tf32", pingpong, True), ("bf16 gemm", bf16, False)]:
    torch.backends.cuda.matmul.allow_tf32 = tf32
    out = fn().double(); err = ((out - ref).norm() / ref.norm()).item()
    res[name] = {"eager_us": round(t(fn), 1), "graph_us": round(t(graph(fn)), 1), "rel_err": err}
    print(name, res[name], flush=True)
json.dump(res, open("scan2.json", "w"), indent=1)
