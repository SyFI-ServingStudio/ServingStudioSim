# FlashQLA GDN forward on one B200 at GLM-5.3-Flash KDA-like shapes (K = V = 128, q/k heads = v heads = 8/16/32/64,
# i.e. KDA TP8..TP1), vs FlashInfer GDN prefill and FLA chunk_gated_delta_rule (FlashQLA's own baselines), using
# FlashQLA's benchmark harness (benchmark/bench_gated_delta_rule.py: prepare_tensors + bench_fwd, CUDA graph timing).
# Gate: the harness default (75% of heads decaying, g = logsigmoid(randn)/16; 25% g = 0, no decay).
# Per shape: FlashQLA with intra-card CP (auto) and without, FI, FLA; plus the CP-vs-no-CP output error.
import json, sys
sys.path.insert(0, "/opt/flashqla/benchmark")
import torch
import bench_gated_delta_rule as B
from flash_qla import chunk_gated_delta_rule_fwd as qla_fwd
from flash_qla.ops.gated_delta_rule.chunk import build_cp_context
SHAPES = [[1024], [4096], [16384], [65536], [131072], [1024] * 32, [4096] * 8]
res = []
for H in (8, 16, 32, 64):
    for sl in SHAPES:
        cp_ms, fi_ms, fla_ms = B.bench_fwd(sl, H, H, warmup=10, repeats=50, auto_cp=True, backend="cudagraph")
        nocp_ms, _, _ = B.bench_fwd(sl, H, H, warmup=10, repeats=50, auto_cp=False, backend="cudagraph")
        # accuracy of intra-card CP: same inputs, CP on vs off
        d = B.prepare_tensors(sl, H, H)
        outs = []
        for cp in (True, False):
            ctx = build_cp_context(d["cu_seqlens"], enable_inter=False, enable_intra=cp, num_v_heads=H, is_train=False)
            r = qla_fwd(d["q"], d["k"], d["v"], d["g"], d["beta"], scale=d["scale"], initial_state=d["h0"],
                        output_final_state=True, output_h=False, cu_seqlens=d["cu_seqlens"], cp_context=ctx)
            outs.append((r[2].float(), r[4].float()))
        err_o = ((outs[0][0] - outs[1][0]).norm() / outs[1][0].norm()).item()
        err_s = ((outs[0][1] - outs[1][1]).norm() / outs[1][1].norm()).item()
        rec = {"heads": H, "seqlens": f"{len(sl)}x{sl[0]}", "tokens": sum(sl), "qla_cp_us": cp_ms * 1e3, "qla_nocp_us": nocp_ms * 1e3,
               "fi_us": fi_ms * 1e3, "fla_us": fla_ms * 1e3, "cp_rel_err_out": err_o, "cp_rel_err_state": err_s}
        print(json.dumps({k: (round(v, 1) if isinstance(v, float) and k.endswith("us") else v) for k, v in rec.items()}), flush=True)
        res.append(rec); del d, outs; B.cleanup_cuda()
        json.dump(res, open(sys.argv[1], "w"), indent=1)
