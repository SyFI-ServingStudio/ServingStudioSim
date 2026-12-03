# Fused KDA CP state scan (Triton, one B200). S_in(r) = (((B_0) Q_1 + B_1) Q_2 + ... ) for r = 7, 64 heads x 128 x 128.
# Right-multiplication keeps rows of S independent through every step, so the grid is heads x row blocks; each program
# holds its BM x 128 block of S in registers for all steps and reads only Q_j (and its rows of B_j) per step. One launch.
# Precision: tl.dot with input_precision "ieee" (fp32) or "tf32" / "tf32x3". Error vs a float64 reference.
import json, statistics, torch, triton, triton.language as tl
@triton.jit
def scan_kernel(B, Q, Out, R: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
    h = tl.program_id(0); mb = tl.program_id(1)
    rows = mb * BM + tl.arange(0, BM); cols = tl.arange(0, D)
    hs = D * D
    S = tl.load(B + h * hs + rows[:, None] * D + cols[None, :])            # step 0: S = B_0 (initial state is 0)
    for j in range(1, R):
        acc = tl.load(B + (j * tl.num_programs(0) + h) * hs + rows[:, None] * D + cols[None, :])
        acc += tl.dot(S, tl.load(Q + (j * tl.num_programs(0) + h) * hs + cols[:, None] * D + cols[None, :]), input_precision=PREC)
        S = acc
    tl.store(Out + h * hs + rows[:, None] * D + cols[None, :], S)
dev = torch.device("cuda"); H, D, R = 64, 128, 8   # R = 8 parts -> 7 steps for the last rank (Q_0 unused)
g = torch.Generator(device=dev).manual_seed(0)
Q = torch.linalg.qr(torch.randn(R, H, D, D, device=dev, dtype=torch.float64, generator=g))[0] * 0.9
B = torch.randn(R, H, D, D, device=dev, dtype=torch.float64, generator=g)
ref = B[0].clone()
for j in range(1, R - 1 + 1 - 1 + 1 - 1 + 0 + 1 - 1 + 1 - 1 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0): ref = ref @ Q[j] + B[j]
