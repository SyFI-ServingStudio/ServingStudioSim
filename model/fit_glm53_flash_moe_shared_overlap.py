"""Fit the GLM-5.3-Flash DP-attention / EP MoE aux-stream shared-expert overlap.

The two DFlash2 kernel sets (`VLLM_FORK_KERNELS` in
`simulator/src/arch/glm53_flash_vllm_nvfp4_dflash2.rs`, `DESIGN_KERNELS` in
`simulator/src/arch/glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2.rs`)
each state one `moe_shared_overlap`: the `Parallel{overlap}` of the aux-stream
shared expert S beside the routed chain R (gate, top-k select, dispatch quant,
dispatch, routed experts, combine). The simulator prices the pair as
`max(R, S) / overlap`, so the time the shared expert adds to the MoE block is

    added(rows) = max(R, S) / overlap - R.

The measured added time is one MoE block's CUDA-graph replay time with the
aux-stream shared expert minus without it, max over the 8 ranks, on 8x B200
(attention DP8, MoE EP8), at 8 / 32 / 128 / 256 rows per rank (the probe
`Glm5NextMoE` block, corpus-fold routing from balanced_c32 k7):

- production: the vLLM fork's routed call and NCCL all-gather / reduce-scatter
  exchange, shared expert uncapped; mean of 3 alternating passes, Slurm 21674.
- fused_cap64_trig: the fused routed-MoE kernel behind the fixed-pattern
  MNNVL exchange with the dispatch trigger and a PDL-launched router,
  shared-expert GEMMs capped at 64 SMs; the capped + triggered block (21728,
  mean of 2 passes) minus the uncapped untriggered block without the shared
  expert (21710, mean of 2 passes), so it folds the trigger's ~1 us launch
  saving into the term.

This script runs timing-predict (host, no GPU) for each kernel set's selector
at those rows, reads R and S of the first MoE layer's pair from the cost log
(the slots under the pair's `Parallel` node, summed / maxed as the manifest
says), and chooses the overlap minimising the squared residual of `added`
over the four points. With S < R at every point that is a one-parameter
linear least squares in `beta = 1 / overlap - 1`: `beta = sum(R * d) /
sum(R * R)`.

Run from the ServingStudioSim checkout root:

    uv run python model/fit_glm53_flash_moe_shared_overlap.py OUT_DIR

It writes the predict configs and log dirs under OUT_DIR (a directory under
`logs/`) and prints, per kernel set, R, S, the measured and fitted added time
and the residual at each point, and the fitted overlap.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROWS = (8, 32, 128, 256)
# us per MoE layer, max over 8 ranks (module doc).
MEASURED_ADDED_US = {
    "production": (8.3, 8.1, 9.6, 17.3),
    "fused_cap64_trig": (4.52, 6.54, 5.26, 6.12),
}
DRAFT_TOKENS = 7
VERIFY_WIDTH = DRAFT_TOKENS + 1
KV_LEN = 4096
EP = 8
CAPTURE_SIZES = [1, 2, 4, 8, 16, 24, 32] + list(range(40, 257, 8))
CORPUS = (
    "hf://datasets/UW-SyFI/servingstudio-workload@c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/"
    "glm53_flash_fp8/vllm/balanced_c32/capture/20260924/manifest.json"
)
COMMON = {
    "model_config": "model/config/glm53_flash_nvfp4.json",
    "fp8": False,
    "ep_size": EP,
    "kda_tp_gpus": 1,
    "max_model_len": 1048576,
    "draft_tokens": DRAFT_TOKENS,
    "cudagraph_capture_sizes": CAPTURE_SIZES,
    "routing": "corpus",
    "token_corpus_file": CORPUS,
}
# Kernel set -> (selector type, measured column).
SETS = {
    "vllm_fork": ("glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2", "production"),
    "design": ("glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2", "fused_cap64_trig"),
}


def write_config(out: Path, name: str, arch_type: str) -> Path:
    cases = [
        {
            "groups": [
                {"decode_requests": [[KV_LEN, VERIFY_WIDTH]] * (rows // VERIFY_WIDTH)}
                for _ in range(EP)
            ]
        }
        for rows in ROWS
    ]
    (out / f"{name}_cases.json").write_text(json.dumps(cases))
    config = {
        "arch": {"speculative_iter": {"type": arch_type, **COMMON}},
        "gpu": "NVIDIA B200",
        "log_dir": str(out / name),
        "cases_file": f"{name}_cases.json",
    }
    path = out / f"{name}.json"
    path.write_text(json.dumps(config, indent=1))
    return path


def node_times(nodes: list[dict], slot_ms: list[float]) -> list[float]:
    """Each flat node's time, as `CostTree::aggregate` computes it."""
    t = [0.0] * len(nodes)
    for i in range(len(nodes) - 1, -1, -1):
        ((kind, body),) = nodes[i].items()
        if kind == "Leaf":
            t[i] = slot_ms[body]
            continue
        kids = [t[c] for c in range(body["children"]["start"], body["children"]["end"])]
        if kind == "Sum":
            t[i] = sum(kids)
        elif kind == "Scale":
            t[i] = sum(kids) * body["n"]
        else:  # Max / Parallel
            t[i] = max(kids, default=0.0) / body["overlap"]
    return t


def pair_times(log_dir: Path) -> list[tuple[float, float]]:
    """(R, S) in us of the first MoE layer's aux-stream pair, per case."""
    manifest_path = log_dir / "raw" / "cost_manifest" / "worker_predict_0.json"
    (section,) = json.loads(manifest_path.read_text())["sections"]
    nodes, labels = section["nodes"], section["node_labels"]
    pair = next(
        i
        for i, label in enumerate(labels)
        if label and "beside the aux-stream shared expert" in label
    )
    ((kind, body),) = nodes[pair].items()
    assert kind == "Parallel", kind
    routed, shared = range(body["children"]["start"], body["children"]["end"])
    (parquet,) = (log_dir / "raw" / "cost_log").glob("*.parquet")
    table = pq.read_table(parquet, columns=["section", "slot_time_ms"]).to_pylist()
    out = []
    for row in table:
        assert row["section"] == section["section"], row["section"]
        t = node_times(nodes, row["slot_time_ms"])
        out.append((t[routed] * 1e3, t[shared] * 1e3))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path, help="a fresh directory under logs/")
    parser.add_argument("--reuse", action="store_true", help="read existing predict dirs")
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, (arch_type, column) in SETS.items():
        config = write_config(out, name, arch_type)
        if not args.reuse:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "launcher",
                    "timing-predict",
                    str(config),
                    "--no-gpu",
                    "--no-analyze",
                ],
                check=True,
            )
        pairs = pair_times(out / name)
        assert len(pairs) == len(ROWS), pairs
        measured = MEASURED_ADDED_US[column]
        assert all(s < r for r, s in pairs), f"{name}: S >= R somewhere: {pairs}"
        beta = sum(r * d for (r, _), d in zip(pairs, measured)) / sum(r * r for r, _ in pairs)
        overlap = 1.0 / (1.0 + beta)
        rows = []
        print(f"\n{name} ({arch_type}, column {column}): overlap = {overlap:.4f}")
        print(f"{'rows':>5} {'R us':>8} {'S us':>7} {'meas':>6} {'fit':>6} {'resid':>6}")
        for m, (r, s), d in zip(ROWS, pairs, measured):
            fit = max(r, s) / overlap - r
            rows.append(
                {
                    "rows": m,
                    "routed_us": r,
                    "shared_us": s,
                    "measured_us": d,
                    "fitted_us": fit,
                    "residual_us": fit - d,
                }
            )
            print(f"{m:>5} {r:>8.2f} {s:>7.2f} {d:>6.2f} {fit:>6.2f} {fit - d:>+6.2f}")
        result[name] = {"selector": arch_type, "column": column, "overlap": overlap, "points": rows}
    (out / "fit.json").write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
