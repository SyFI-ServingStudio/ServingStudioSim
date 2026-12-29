"""Fit the simulator's stream contention (`cost_tree::StreamContention`): an auxiliary CUDA stream
beside the default one.

While both streams run, the async stream takes `async_slowdown` times as long and the default
stream `main_slowdown` times; the one left runs at its original speed. The async slowdown is a
table over the default stream's time alone, which grows with the rows: the larger the routed
kernels, the less an aux kernel gets done beside them.

`windows.json` holds what `measure.py` measured: per stream, job and row count, the wall time (us,
10% trimmed mean) of one CUDA graph that replays the default stream's chain `p` times and the aux
chain `q` times side by side, as "p,q". "1,0" and "0,1" are the chains alone, "1,1" is what a model
layer runs. One B200, vLLM image kernels, shapes and expert loads of profile.db rows. Knots are
fitted at KNOT_ROWS on every (1, q), "1,1" weighing three times; the other row counts check them.

With `--dp-ep8 OUT_DIR` it also fits the main slowdown of the GLM-5.3-Flash DP8 / EP8 kernel sets
to ADDED_US, the time the shared expert adds to the whole MoE block on 8 GPUs, exchange included.
The chains' own times come from timing-predict.

    uv run python model/stream_contention/fit.py [--dp-ep8 logs/OUT_DIR]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq

KNOT_ROWS = (1, 4, 16, 64, 256)
ASYNC_SLOWDOWNS = [n / 20 for n in range(20, 201)]
MAIN_SLOWDOWNS = [1 + n / 200 for n in range(1, 41)]

EP = 8
VERIFY_WIDTH = 8
ADDED_ROWS = (8, 32, 128, 256)
CORPUS = (
    "hf://datasets/UW-SyFI/servingstudio-workload@c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/"
    "glm53_flash_fp8/vllm/balanced_c32/capture/20260924/manifest.json"
)
# Kernel set: (selector type, added us at ADDED_ROWS; one MoE block with the aux-stream shared
# expert minus without, max over 8 ranks, 8x B200). They came from a program that ran vLLM's own
# MoE block on 8 GPUs and is not in this repository, so they cannot be measured again from here.
ADDED_US = {
    # NCCL exchange, shared expert uncapped: Slurm 21674, mean of 3 passes.
    "SHARED_EXPERTS_CONTENTION_DP_EP8": (
        "glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2",
        (8.3, 8.1, 9.6, 17.3),
    ),
    # Fused kernel behind the triggered exchange, shared-expert GEMMs capped at 64 SMs: Slurm 21728
    # minus 21710 (without the shared expert, untriggered), so about 1 us of launch saving is
    # folded in.
    "SHARED_EXPERTS_CONTENTION_DP_EP8_CAPPED": (
        "glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2",
        (4.52, 6.54, 5.26, 6.12),
    ),
}


def window_us(
    async_us: float, main_us: float, async_slowdown: float, main_slowdown: float
) -> float:
    """`StreamContention::window`."""
    if async_us * async_slowdown > main_us * main_slowdown:
        return async_us + main_us * main_slowdown * (1 - 1 / async_slowdown)
    return main_us + async_us * async_slowdown * (1 - 1 / main_slowdown)


def interpolate(knots: list[tuple[float, float]], main_us: float) -> float:
    above = bisect_right(knots, (main_us, float("inf")))
    if above in (0, len(knots)):
        return knots[min(above, len(knots) - 1)][1]
    (low, start), (high, end) = knots[above - 1 : above + 1]
    return start + (end - start) * (main_us - low) / (high - low)


def points(measured: list[dict]) -> dict[int, list[dict]]:
    """rows -> its (1, q) windows with the two chains' times alone."""
    by_rows = defaultdict(list)
    for run in measured:
        us = run["us"]
        for key, wall in us.items():
            main, aside = key.split(",")
            if main == "1" and aside != "0":
                by_rows[run["rows"]].append(
                    {"a": us[f"0,{aside}"], "m": us["1,0"], "wall": wall, "layer": aside == "1"}
                )
    return dict(sorted(by_rows.items()))


def error(point: dict, async_slowdown: float, main_slowdown: float) -> float:
    return window_us(point["a"], point["m"], async_slowdown, main_slowdown) / point["wall"] - 1


def fit_stream(by_rows: dict[int, list[dict]]) -> tuple[float, list[tuple[float, float]]]:
    def cost(rows: int, aside: float, main: float) -> float:
        return sum((3 if p["layer"] else 1) * abs(error(p, aside, main)) for p in by_rows[rows])

    def knots(main: float) -> list[tuple[float, float]]:
        return [
            min((cost(rows, aside, main), aside) for aside in ASYNC_SLOWDOWNS) for rows in KNOT_ROWS
        ]

    main = min(MAIN_SLOWDOWNS, key=lambda main: sum(cost for cost, _ in knots(main)))
    times = [mean(p["m"] for p in by_rows[rows]) for rows in KNOT_ROWS]
    return main, [(us, aside) for us, (_, aside) in zip(times, knots(main), strict=True)]


def summary(points: list[dict], knots: list, main: float) -> str:
    errors = [100 * error(p, interpolate(knots, p["m"]), main) for p in points]
    return f"mean {mean(map(abs, errors)):.1f}% worst {max(errors, key=abs):+.1f}%"


def chain_times(out: Path, name: str, arch_type: str) -> list[tuple[float, float]]:
    """(async, main) us of the first MoE layer's window at ADDED_ROWS, from the simulator."""
    cases = [
        {
            "groups": [
                {"decode_requests": [[4096, VERIFY_WIDTH]] * (rows // VERIFY_WIDTH)}
                for _ in range(EP)
            ]
        }
        for rows in ADDED_ROWS
    ]
    arch = {
        "type": arch_type,
        "model_config": "model/config/glm53_flash_nvfp4.json",
        "fp8": False,
        "ep_size": EP,
        "kda_tp_gpus": 1,
        "max_model_len": 1048576,
        "draft_tokens": VERIFY_WIDTH - 1,
        "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, *range(32, 257, 8)],
        "routing": "corpus",
        "token_corpus_file": CORPUS,
    }
    (out / f"{name}_cases.json").write_text(json.dumps(cases))
    config = {
        "arch": {"speculative_iter": arch},
        "gpu": "NVIDIA B200",
        "log_dir": str(out / name),
        "cases_file": f"{name}_cases.json",
    }
    (out / f"{name}.json").write_text(json.dumps(config, indent=1))
    command = [
        "-m",
        "launcher",
        "timing-predict",
        str(out / f"{name}.json"),
        "--build-type",
        "release",
        "--no-gpu",
    ]
    subprocess.run([sys.executable, *command], check=True)
    (section,) = json.loads((out / name / "raw/cost_manifest/worker_predict_0.json").read_text())[
        "sections"
    ]
    nodes = [next(iter(node.items())) for node in section["nodes"]]
    window = next(body for kind, body in nodes if kind == "Parallel" and "contention" in body)
    (log,) = (out / name / "raw/cost_log").glob("*.parquet")

    def time_us(index: int, slots: list[float]) -> float:
        kind, body = nodes[index]
        if kind == "Leaf":
            return slots[body] * 1e3
        parts = [
            time_us(child, slots)
            for child in range(body["children"]["start"], body["children"]["end"])
        ]
        return (
            max(parts, default=0.0)
            if kind in ("Max", "Parallel")
            else sum(parts) * body.get("n", 1)
        )

    children = range(window["children"]["start"], window["children"]["end"])
    rows = pq.read_table(log, columns=["slot_time_ms"])["slot_time_ms"].to_pylist()
    return [tuple(time_us(child, slots) for child in children) for slots in rows]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dp-ep8", type=Path, metavar="OUT_DIR")
    out = parser.parse_args().dp_ep8
    fitted = {}
    for stream, measured in json.loads(
        (Path(__file__).parent / "windows.json").read_text()
    ).items():
        by_rows = points(measured)
        main_slowdown, knots = fitted[stream] = fit_stream(by_rows)
        table = [(round(us / 1e3, 4), slowdown) for us, slowdown in knots]
        print(f"{stream}\n  main_slowdown {main_slowdown}  async_slowdowns {table}")
        checked = [p for rows, ps in by_rows.items() if rows not in KNOT_ROWS for p in ps]
        knot = [p for rows in KNOT_ROWS for p in by_rows[rows]]
        for name, group in (("at the knots", knot), ("held-out rows", checked)):
            layer, longer = [p for p in group if p["layer"]], [p for p in group if p["a"] > p["m"]]
            both = [summary(group, knots, main_slowdown) for group in (layer, longer)]
            print(f"  {name}: (1,1) {both[0]}; async longer {both[1]}")
    if out is None:
        return
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    _, knots = fitted["glm53_flash_dp_ep8_nvfp4"]
    for name, (arch_type, added) in ADDED_US.items():
        chains = chain_times(out, name.lower(), arch_type)

        def residuals(main_slowdown: float) -> list[float]:
            return [
                window_us(a, m, interpolate(knots, m), main_slowdown) - m - measured
                for (a, m), measured in zip(chains, added, strict=True)
            ]

        best = min(
            MAIN_SLOWDOWNS, key=lambda main_slowdown: sum(r * r for r in residuals(main_slowdown))
        )
        print(f"{name}: main_slowdown {best}")
        for rows, (a, m), measured, residual in zip(
            ADDED_ROWS, chains, added, residuals(best), strict=True
        ):
            times = f"async {a:.1f} main {m:.1f} added {measured}"
            print(
                f"  {rows:>3} rows: {times} fitted {measured + residual:.2f} ({residual:+.2f}) us"
            )


if __name__ == "__main__":
    main()
