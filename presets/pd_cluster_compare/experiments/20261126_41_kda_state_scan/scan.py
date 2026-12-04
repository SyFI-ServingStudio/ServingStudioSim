# KDA CP state scan on one B200: S = S @ Q_j + B_j for j < r (64 heads x 128 x 128 fp32), as cp8_kda.py does it.
# Times r = 1..7 steps (CUDA events, median of 50), eager baddbmm and the same under a CUDA graph.
import json, statistics, torch
dev = torch.device("cuda"); H, D = 64, 128
recv = torch.randn(8, 2, H, D, D, device=dev); S = torch.empty(H, D, D, device=dev)
def scan(r):
    S.zero_()
    for j in range(r): torch.baddbmm(recv[j, 1], S, recv[j, 0], out=S) if False else S.copy_(torch.baddbmm(recv[j, 1], S, recv[j, 0]))
def t(fn, n=50):
    for _ in range(5): fn()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True); ts = []
    for _ in range(n):
        torch.cuda.synchronize(); a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)
out = {}
for tf32 in (False, True):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    for r in range(1, 8):
        eager = t(lambda: scan(r))
        g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s): scan(r)
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g): scan(r)
        out[f"tf32={tf32} r={r}"] = {"eager_us": round(eager, 1), "graph_us": round(t(g.replay), 1)}
        print(f"tf32={tf32} r={r}", out[f"tf32={tf32} r={r}"], flush=True)
json.dump(out, open("scan.json", "w"), indent=1)
