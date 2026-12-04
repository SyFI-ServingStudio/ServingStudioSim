# The ready-made FlashInfer cake affine scan kernel (kernel_flashkda_split_scan_bf16_m128, the "scan" role of the
# cake affine split) used as the CP state scan: inputs main_final = B_r [P, H, 128, 128] fp32, map_state = Q_r for
# parts 1..P-1 [P-1, H, 128, 128] bf16; output carry = initial state of parts 1..P-1 [P-1, H, 128, 128] fp32.
# Called exactly as kda_prefill._run_cake_kda_affine_route does. Checked against a float64 reference.
import json, statistics, torch
from flashinfer.kda_prefill import _get_cake_kda_affine_module_bundle
dev = torch.device("cuda"); D = 128
scan = _get_cake_kda_affine_module_bundle("sm100a").scan
def t(fn, n=50):
    for _ in range(5): fn()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True); ts = []
    for _ in range(n):
        torch.cuda.synchronize(); a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)
res = {}
for P in (4, 8):
    for H in (8, 16, 32, 64):
        g = torch.Generator(device=dev).manual_seed(0)
        Q = (torch.linalg.qr(torch.randn(P - 1, H, D, D, device=dev, generator=g))[0] * 0.9).to(torch.bfloat16).contiguous()
        B = torch.randn(P, H, D, D, device=dev, generator=g).contiguous()
        carry = torch.empty(P - 1, H, D, D, device=dev)
        s = torch.cuda.current_stream().cuda_stream
        hs = 32 if H > 32 else H  # the kernel takes at most 32 heads per call; heads are independent
        parts = [(B[:, h:h + hs].contiguous(), Q[:, h:h + hs].contiguous(), torch.empty(P - 1, hs, D, D, device=dev)) for h in range(0, H, hs)]
        def run():
            for b, q, c in parts: scan.run(b, q, c, hs, P, 32 * hs, 1, 1, s)
        run(); torch.cuda.synchronize()
        carry = torch.cat([c for _, _, c in parts], dim=1)
        # carry[i] = initial state of part i+1; map_state[i] = Q of part i+1 (tail parts). Try transition conventions.
        errs = {}
        for conv in ("S@Q", "S@Qt", "Q@S"):
            S = B[0].double(); ref = [S]
            for i in range(1, P - 1):
                q = Q[i - 1].double()
                S = (S @ q if conv == "S@Q" else S @ q.transpose(-1, -2) if conv == "S@Qt" else q @ S) + B[i].double()
                ref.append(S)
            ref = torch.stack(ref)
            errs[conv] = ((carry.double() - ref).norm() / ref.norm()).item()
        res[f"P={P} H={H}"] = {"us": round(t(run), 1), "calls": len(parts), "rel_err_by_convention": errs}
        print(f"P={P} H={H}", res[f"P={P} H={H}"], flush=True)
json.dump(res, open("scan3.json", "w"), indent=1)
