"""Write the profiling work list of the compressed-block indexer + shared-K/V glue kinds.

The configs below are what `CompressedBlockIndexerOp::resolve` and
`shared_kv_norm_rope_write_config` produce for the MiniMax-M4 geometry
(16 index heads x 128, rope 64, 4:1 compression, 16-token blocks, top-128,
index page 64 keys, verify width 1 and 9; main branch 256-d shared KV, rope 64,
page 16, 16 or 128 query heads per rank) over a generic deployment range
(1M context, 32768 tokens per rank per step). Each config's grid comes from the
Rust `KernelSpec` through `simulator kernel-query rows`. Fused work also includes
exact workload points for checking the cache between its grid points.

    uv run python tools/m4-indexer/work.py --gpu-name "NVIDIA B300" --out work_b300.json
    uv run python -m profiling fill --work work_b300.json --db <profile_db dir> --output-dir <dir>

`profiling fill` measures only the specs the DB is missing.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

MAX_MODEL_LEN = 1 << 20
MAX_TOKENS = 32768
NEXT_NS = (1, 9)
# Exact off-grid measurements accompany the interpolation grid. The simulator
# still prices arbitrary requests from the generic Rust axes.
DECODE_TARGETS = (
    (1, 50000),
    (1, 96000),
    (1, 100000),
    (1, 104000),
    (1, 160000),
    (1, 185000),
    (1, 186000),
    (1, 302000),
    (2, 50000),
    (2, 56000),
    (2, 104000),
    (2, 106000),
    (2, 160000),
    (2, 162000),
    (2, 168000),
    (2, 185000),
    (2, 302000),
    (5, 104000),
    (5, 112000),
    (5, 160000),
    (5, 163000),
    (5, 185000),
    (9, 117000),
    (10, 104000),
    (10, 154000),
    (10, 160000),
    (10, 185000),
    (100, 120000),
    (128, 131072),
    (200, 150000),
    (270, 160000),
)

STREAM_DECODE_TARGETS = (
    (4, 160000), (10, 154000), (16, 131072), (31, 150000), (64, 131072),
    (100, 120000), (128, 131072), (200, 150000), (270, 160000),
    (512, 131072), (1024, 131072), (2000, 131072),
)
STREAM_PREFILL_TARGETS = tuple(
    (rows, context)
    for rows in (2048, 8192)
    for context in (64000, 94000, 166000, 262144, 448000)
)


def configs(gpu: str) -> list[tuple[str, dict]]:
    """(kind, KernelConfig JSON) of every leaf the op and the glue build."""
    fused = dict(
        backends=["tilelang"], gpu_name=gpu, head_dim=128, rope_dim=64, norm=True,
        cast_format="mxfp4", dtype="bf16", max_tokens_per_rank=MAX_TOKENS,
    )
    out: list[tuple[str, dict]] = [
        ("fused_norm_rope_cast", {**fused, "num_heads": 16, "output": "quantized", "block_size": 0}),
        ("fused_norm_rope_cast", {**fused, "num_heads": 1, "output": "cache", "block_size": 64}),
        ("compress_state_prefill", dict(
            backends=["tilelang"], gpu_name=gpu, head_dim=128, compress_ratio=2,
            state_size=12, max_tokens_per_rank=MAX_TOKENS,
        )),
        ("elementwise", dict(
            backends=["triton"], gpu_name=gpu, input_bytes_per_token=1024,
            output_bytes_per_token=1024,
        )),
        ("mqa_logits_prefill_chunk", dict(
            backends=["deepgemm_sm100"], gpu_name=gpu, compress_ratio=4, num_heads=16,
            head_dim=128, dtype="mxfp4_e2m1", max_context_len=MAX_MODEL_LEN,
        )),
        ("candidate_block_max", dict(
            backends=["tilelang"], gpu_name=gpu, compress_ratio=4, block_size=4,
            dtype="bf16", max_context_len=MAX_MODEL_LEN,
        )),
        ("deep_select_topk", dict(
            backends=["deep_select"], gpu_name=gpu, top_k=128, dtype="bf16",
            max_row_len=MAX_MODEL_LEN // 16,
        )),
    ]
    out.append(("fused_block_indexer_prefill", dict(
        backends=["persistent_tiles"], gpu_name=gpu, num_heads=16, head_dim=128, compress_ratio=4,
        block_size=16, page_size=64, top_k=128, dtype="mxfp4_e2m1", max_context_len=MAX_MODEL_LEN,
    )))
    for next_n in NEXT_NS:
        for backend in ("split_context", "cooperative_grid", "persistent_tiles"):
            out.append(("fused_block_indexer_decode", dict(
                backends=[backend], gpu_name=gpu, next_n=next_n, num_heads=16, head_dim=128,
                compress_ratio=4, block_size=16, page_size=64, top_k=128, dtype="mxfp4_e2m1",
                max_context_len=MAX_MODEL_LEN,
                max_batch_size=2048 if backend=="persistent_tiles" else 512,
            )))
        out.append(("paged_mqa_logits_metadata", dict(
            backends=["deepgemm_sm100"], gpu_name=gpu, next_n=next_n, block_size=64,
        )))
        out.append(("dsa_paged_mqa_logits_decode", dict(
            backends=["deepgemm_fp4"], gpu_name=gpu, next_n=next_n,
            max_model_len=MAX_MODEL_LEN // 4, num_heads=16, head_dim=128, block_size=64,
            q_dtype="mxfp4_e2m1", cache_dtype="mxfp4_e2m1", scale_dtype="mxfp4_e2m1",
            weight_dtype="bf16", output_dtype="bf16", context_mode="uniform",
            page_mapping="unique_scattered", cache_format="page_planar_fp4_ue8m0_scale",
            clean_logits=False,
        )))
    for q_heads in (16, 128):
        out.append(("qk_norm_rope_fp8_kv_write", dict(
            backends=["triton_shared_kv"], gpu_name=gpu, num_qo_heads=q_heads, num_kv_heads=1,
            head_dim=256, page_size=16, input_dtype="bf16", kv_dtype="fp8_e4m3",
            rope_dim=64, shared_kv=True,
        )))
    return out


def rows(binary: Path, kind: str, config: dict) -> tuple[str, list[dict]]:
    request = json.dumps({"op": "rows", "kind": kind, "config": config})
    done = subprocess.run(
        [str(binary), "kernel-query"], input=request, capture_output=True, text=True, check=True
    )
    reply = json.loads(done.stdout)
    specs = []
    for row in reply["rows"]:
        if not row["feasible"]:
            continue
        args = dict(row["args"])
        args.pop("backend")
        specs.append(args)
    return reply["backend"], specs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gpu-name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fused-only", action="store_true")
    parser.add_argument("--stream-only", action="store_true", help="Only the persistent decode and prefill implementation")
    parser.add_argument("--binary", type=Path, default=Path("target/debug/simulator"))
    args = parser.parse_args()
    units: dict[tuple[str, str], list[dict]] = {}
    for kind, config in configs(args.gpu_name):
        if args.stream_only and config["backends"] != ["persistent_tiles"]:
            continue
        if args.fused_only and kind != "fused_block_indexer_decode":
            continue
        backend, specs = rows(args.binary, kind, config)
        if kind == "fused_block_indexer_decode" and config["next_n"] == 9:
            targets = DECODE_TARGETS + (STREAM_DECODE_TARGETS if backend == "persistent_tiles" else ())
            have = {(row["batch_size"], row["context_len"]) for row in specs}
            specs.extend({**specs[0], "batch_size": b, "context_len": c}
                         for b, c in dict.fromkeys(targets) if (b, c) not in have)
        if kind == "fused_block_indexer_prefill":
            have = {(row["num_queries"], row["context_len"]) for row in specs}
            specs.extend({**specs[0], "num_queries": r, "context_len": c}
                         for r,c in STREAM_PREFILL_TARGETS if (r,c) not in have)
        bucket = units.setdefault((kind, backend), [])
        bucket.extend(s for s in specs if s not in bucket)
    document = {
        "schema_version": 1,
        "units": [
            {"kernel_kind": kind, "backend": backend, "gpu_name": args.gpu_name, "specs": specs}
            for (kind, backend), specs in units.items()
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=1) + "\n")
    for (kind, backend), specs in units.items():
        print(f"{kind:32s} {backend:18s} {len(specs):5d}")
    print(f"total {sum(len(s) for s in units.values())} specs -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
