"""Thin `simulator kernel-query` client (launcher PyO3 env), batching eval points per kernel config."""
import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from launcher.exec import _build_subprocess_env  # noqa: E402

SIM = str(Path(__file__).resolve().parents[2] / "target/release/simulator")

def kq(req):
    p = subprocess.run([SIM, "kernel-query"], input=json.dumps(req), capture_output=True, text=True,
                       env=_build_subprocess_env())
    if p.returncode:
        raise RuntimeError(p.stderr[-3000:])
    return json.loads(p.stdout)

def eval_points(kind, config, points):
    """Best-of-backends interpolated time (ms) and coverage bits at each point."""
    if not points:
        return []
    r = kq({"op": "eval", "kind": kind, "config": config, "query_points": points})
    return [(x["time_ms"], x["coverage"]) for x in r["results"]]

if __name__ == "__main__":
    cfg = dict(backends=["split_decode", "triton"], gpu_name="NVIDIA B200", num_q_heads=16, qk_dim=256, rope_dim=64,
               v_dim=192, block_size=16, top_k_blocks=128, rows_per_request=9, q_dtype="fp8_e4m3", kv_dtype="fp8_e4m3")
    print(eval_points("sparse_shared_kv_mqa_attention", cfg,
                      [{"num_rows": 9 * b, "context_len": c} for b in (4, 20, 64) for c in (65536, 131072, 262144)]))
