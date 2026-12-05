"""Emit the simulator's actual decode/verify grid; no model- or workload-specific points."""

import argparse
import json
import subprocess
from itertools import product
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("out", type=Path)
p.add_argument("--sim", default="target/release/simulator")
p.add_argument("--gpu", default="NVIDIA B300")
p.add_argument("--smoke", action="store_true")
p.add_argument(
    "--backend",
    default="split_decode",
    choices=("triton", "split_decode", "cute_paged_decode", "gluon_paged_tcgen05"),
)
p.add_argument("--heads", type=int, nargs="+", default=None)
p.add_argument("--group", type=int, nargs="+", choices=range(1, 10), default=range(1, 10))
args = p.parse_args()
heads = args.heads or ([128] if args.backend == "gluon_paged_tcgen05" else [16, 128])
if args.backend == "gluon_paged_tcgen05" and any(h != 128 for h in heads):
    p.error("gluon_paged_tcgen05 supports H128 only")
specs = []
for h, g in product(heads, args.group):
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
    kind = "sparse_shared_kv_mqa_attention"
    backend = args.backend
    cfg = dict(**fields, gpu_name=args.gpu, backends=[backend])
    query = dict(op="grid", kind=kind, config=cfg)
    axes = json.loads(
        subprocess.run(
            [args.sim, "kernel-query"],
            input=json.dumps(query),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )["grid_axes"]
    points = [(1, 2048), (9, 32768), (256, 262144)] if args.smoke else product(*axes)
    specs.extend(dict(**fields, num_rows=int(r), context_len=int(c)) for r, c in points)
work = dict(
    schema_version=1,
    units=[dict(kernel_kind=kind, backend=backend, gpu_name=args.gpu, specs=specs)],
)
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(work, separators=(",", ":")) + "\n")
print(f"{len(specs)} specs: {args.out}")
