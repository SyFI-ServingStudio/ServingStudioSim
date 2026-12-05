"""Generate a kernel-profile fill work file from the simulator's actual grid."""

import argparse
import itertools
import json
import subprocess
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--gpu", default="NVIDIA B300")
    p.add_argument("--sim", default="target/release/simulator")
    p.add_argument(
        "--backend",
        default="triton",
        choices=[
            "triton",
            "tilelang",
            "trtllm_selected_pages",
            "sm100_paged_umma",
            "fa4_paged_prefill",
        ],
    )
    p.add_argument("--group", type=int, nargs="+", default=[0, 1, 9])
    p.add_argument("--heads", type=int, nargs="+", default=[16, 128])
    p.add_argument("--smoke", action="store_true", help="Only 3 representative rows per geometry.")
    opts = p.parse_args()
    kind = "sparse_shared_kv_mqa_attention"
    specs = []
    for h, g in itertools.product(opts.heads, opts.group):
        fields = dict(
            num_q_heads=h,
            qk_dim=256,
            rope_dim=64,
            v_dim=192,
            block_size=16,
            top_k_blocks=128,
            rows_per_request=g,
            q_dtype="fp8_e4m3",
            kv_dtype="fp8_e4m3",
        )
        cfg = dict(**fields, backends=[opts.backend], gpu_name=opts.gpu)
        response = subprocess.run(
            [opts.sim, "kernel-query"],
            input=json.dumps(dict(op="grid", kind=kind, config=cfg)),
            text=True,
            capture_output=True,
        )
        if response.returncode:
            raise RuntimeError(response.stderr)
        axes = json.loads(response.stdout)["grid_axes"]
        coords = (
            itertools.product(*axes) if not opts.smoke else ((1, 2048), (9, 32768), (1024, 262144))
        )
        for r, k in coords:
            specs.append(dict(**fields, num_rows=int(r), context_len=int(k + (r if g == 0 else 0))))
    unit = dict(kernel_kind=kind, backend=opts.backend, gpu_name=opts.gpu, specs=specs)
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    opts.out.write_text(json.dumps(dict(schema_version=1, units=[unit])) + "\n")
    print(f"{len(specs)} {opts.gpu} {opts.backend} specs: {opts.out}")
