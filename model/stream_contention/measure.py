"""Measure the windows `fit.py` fits: two CUDA streams side by side, each with a chain of kernels.

A chain is what one model layer launches on one stream: the routed chain (router, quantization,
fused MoE) on the default stream, the shared or sink experts on an aux stream. Shapes and expert
loads are those of profile.db rows, and every kernel is the callable its profiling runner times.
The two chains are captured into one CUDA graph as vLLM does it, the default one `p` times and the
aux one `q` times. Each repeat has its own weights, and L2 is displaced before every replay.

Needs one GPU and vLLM's profiler image (`profiling/container/README.md`). In a Slurm job:

    uv run python model/stream_contention/measure.py OUT.json [--rows 1 16 64] [--streams NAME ...]

OUT.json has the form of `windows.json`; `job` is the Slurm job. A FlashInfer tactic missing from
the image's cache is searched for first, which takes minutes.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES, WINDOWS, WORKER = "cases.json", "windows.json", "--in-image"

GPU = "NVIDIA B200"
HIDDEN = 4096
ROWS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
# (times the default stream's chain runs, times the aux chain runs)
REPEATS = [(1, 0), (3, 0), (0, 1), (0, 2), (0, 4), (0, 8), (0, 16)]
REPEATS += [(1, 1), (1, 2), (1, 4), (1, 8), (1, 16), (3, 1), (3, 4)]
PASSES, REPLAYS = 3, 40

Call = tuple[str, str, dict]


# ── Chains (host) ──

FUSED_MOE_FIELDS = (
    "num_tokens hidden_size intermediate_size num_experts num_local_experts top_k input_dtype "
    "weight_format group_size routing_method n_group topk_group routed_scaling_numerator "
    "routed_scaling_denominator per_expert_batches gated_activation"
).split()


def fused_moe(
    tokens: int, backend: str, experts: int, local: int, weights: str, routing: str
) -> Call:
    """The profile.db row whose first rank is the busiest: that rank decides the window."""
    path = HERE.parents[1] / "profiling/profile_db/nvfp4_fused_moe.db"
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        rows = db.execute(
            f"SELECT {', '.join(FUSED_MOE_FIELDS)} FROM nvfp4_fused_moe WHERE gpu_name = ? "
            "AND backend = ? AND num_tokens = ? AND hidden_size = ? AND intermediate_size = 2048 "
            "AND num_experts = ? AND num_local_experts = ? AND weight_format = ? "
            "AND routing_method = ? ORDER BY id",
            (GPU, backend, tokens, HIDDEN, experts, local, weights, routing),
        ).fetchall()
    if not rows:
        raise SystemExit(
            f"profile.db has no {backend} row at {tokens} tokens, {local} of {experts} experts"
        )
    specs = [dict(zip(FUSED_MOE_FIELDS, row, strict=True)) for row in rows]
    for spec in specs:
        spec["per_expert_batches"] = json.loads(spec["per_expert_batches"])
    spec = max(specs, key=lambda spec: sum(spec["per_expert_batches"][:local]))
    return (
        "nvfp4_fused_moe",
        backend,
        {name: value for name, value in spec.items() if value is not None},
    )


def gemm(backend: str, m: int, n: int, k: int, dtype: str) -> Call:
    return "single_gemm", backend, {"m": m, "n": n, "k": k, "dtype": dtype}


def quantize(kind: str, rows: int, width: int, group: int, scale: str) -> Call:
    spec = {
        "num_tokens": rows,
        "hidden_size": width,
        "group_size": group,
        "input_dtype": "bf16",
        "scale_format": scale,
    }
    return kind, "vllm_cuda", spec


def activation(rows: int, width: int) -> Call:
    return (
        "clamped_swiglu",
        "vllm_inductor",
        {"num_rows": rows, "hidden_dim": width, "dtype": "bf16"},
    )


def router(rows: int, experts: int) -> Call:
    return (
        "gemm_fp32_output",
        "vllm_gate_linear",
        {"m": rows, "n": experts, "k": HIDDEN, "input_dtype": "bf16"},
    )


def fp8(rows: int, width: int, scale: str) -> Call:
    return quantize("fp8_per_token_group_quant", rows, width, 128, scale)


def nvfp4(rows: int, width: int, scale: str) -> Call:
    return quantize("nvfp4_quant", rows, width, 16, scale)


def glm53_flash_tp_fp8(rows: int) -> tuple[list[Call], list[Call]]:
    """TP4 / EP4, one rank: a quarter of the shared expert and 72 of 288 experts."""
    experts = fused_moe(
        rows, "flashinfer_trtllm_fp8_block_sm100", 288, 72, "fp8_e4m3", "deepseek_v3"
    )
    aux = [
        fp8(rows, HIDDEN, "ue8m0_packed_int32"),
        gemm("deepgemm", rows, 1024, HIDDEN, "fp8_e4m3"),
        activation(rows, 512),
        fp8(rows, 512, "ue8m0_packed_int32"),
        gemm("deepgemm", rows, HIDDEN, 512, "fp8_e4m3"),
    ]
    return [router(rows, 288), fp8(rows, HIDDEN, "ue8m0_row_major"), experts], aux


def glm53_flash_dp_ep8_nvfp4(rows: int) -> tuple[list[Call], list[Call]]:
    """DP8 / EP8, one rank: its own rows through the shared expert, all ranks' through 36."""
    experts = fused_moe(
        8 * rows, "flashinfer_trtllm_routed_sm100", 288, 36, "nvfp4_e2m1", "deepseek_v3"
    )
    aux = [
        nvfp4(rows, HIDDEN, "swizzled_e4m3"),
        gemm("flashinfer_cutedsl", rows, 4096, HIDDEN, "nvfp4_e2m1"),
        activation(rows, 2048),
        nvfp4(rows, 2048, "swizzled_e4m3"),
        gemm("flashinfer_cutedsl", rows, HIDDEN, 2048, "nvfp4_e2m1"),
    ]
    return [router(rows, 288), nvfp4(rows, HIDDEN, "linear_e4m3"), experts], aux


def inkling_small_tp4_ep4(rows: int) -> tuple[list[Call], list[Call]]:
    """TP4 / EP4, one rank: a quarter of the sink experts and 64 of 256 experts."""
    experts = fused_moe(
        rows, "flashinfer_trtllm_routed_sm100_fork", 256, 64, "nvfp4_e2m1", "minimax2"
    )
    aux = [
        gemm("torch_linear_vllm", rows, 2048, HIDDEN, "bf16"),
        activation(rows, 1024),
        gemm("torch_linear_vllm", rows, HIDDEN, 1024, "bf16"),
    ]
    return [nvfp4(rows, HIDDEN, "linear_e4m3"), experts], aux


STREAMS = {
    chains.__name__: chains
    for chains in (glm53_flash_tp_fp8, glm53_flash_dp_ep8_nvfp4, inkling_small_tp4_ep4)
}


def run_in_image(streams: list[str], rows: list[int], out: Path) -> None:
    from profiling.exec.env import resolve_profile_env
    from profiling.exec.local import _container_worker_command

    cases = [
        {"stream": stream, "rows": count, "main": main, "aux": aux}
        for stream in streams
        for count in rows
        for main, aux in [STREAMS[stream](count)]
    ]
    with tempfile.TemporaryDirectory() as exchange:
        exchange = Path(exchange)
        (exchange / CASES).write_text(json.dumps(cases))
        command, environment = _container_worker_command(
            resolve_profile_env("vllm_env"),
            [0],
            exchange,
            ((HERE, Path("/measure")),),
            worker_env={"VIBESIM_AUTOTUNE": "allow", "PYTHONPATH": "/opt/vibesim"},
            worker_arguments=(f"/measure/{Path(__file__).name}", WORKER),
        )
        subprocess.run(command, env=environment, check=True)
        windows = json.loads((exchange / WINDOWS).read_text())
    job = os.environ.get("SLURM_JOB_ID")
    for measured in windows.values():
        for run in measured:
            run["job"] = job and int(job)
    out.write_text(json.dumps(windows, indent=1) + "\n")


# ── Measurement (in the image) ──


class ReachedTimer(BaseException):
    def __init__(self, launch):
        self.launch = launch


def trimmed_mean(values: list[float]) -> float:
    cut = len(values) // 10
    kept = sorted(values)[cut : len(values) - cut]
    return sum(kept) / len(kept)


def measure(exchange: Path) -> None:
    import torch

    from reference_engines import autotune_guard

    autotune_guard.install()
    from profiling.db.batch import args_to_spec, coerce_args
    from profiling.db.registry import find_kernel_profiler_spec
    from profiling.profilers.cupti_kernel_profiler import CuptiKernelProfiler
    from profiling.profilers.energy import set_energy_enabled
    from profiling.profilers.timer import Timer
    from profiling.runners import autotune_cache

    set_energy_enabled(False)
    # Several shapes stay alive at once here; a runner alone drops the tactics of the one before.
    autotune_cache._forget_live_tactics = lambda autotune: None

    def reached(launch, **_):
        raise ReachedTimer(launch)

    Timer.cupti = Timer.do_bench = Timer.cuda_event = staticmethod(reached)
    weights: dict = {}

    def launch_of(call: Call, repeat: int):
        """What the call's runner hands to its timer. Repeats do not share prepared weights."""
        kind, backend, spec = call
        profiler = find_kernel_profiler_spec(kind, backend)
        module = importlib.import_module(profiler.runner_ref.module_name)
        if hasattr(module, "_PREPARED_WEIGHT_CACHE"):
            module._PREPARED_WEIGHT_CACHE = weights.setdefault((module.__name__, repeat), {})
        try:
            getattr(module, profiler.runner_ref.function_name)(
                **args_to_spec(coerce_args(profiler.args_schema, spec))
            )
        except ReachedTimer as timer:
            for _ in range(3):
                timer.launch()
            torch.cuda.synchronize()
            return timer.launch
        raise RuntimeError(f"{kind}:{backend} never reached the timer")

    aux_stream = torch.cuda.Stream()

    def capture(main: list[list], aux: list[list]):
        """The graph, and the outputs it writes, which have to outlive it."""
        graph, outputs = torch.cuda.CUDAGraph(), []
        with torch.cuda.graph(graph):
            default_stream = torch.cuda.current_stream()
            side_by_side = main and aux
            if side_by_side:
                aux_stream.wait_stream(default_stream)
            with torch.cuda.stream(aux_stream if side_by_side else default_stream):
                outputs += [launch() for chain in aux for launch in chain]
            outputs += [launch() for chain in main for launch in chain]
            if side_by_side:
                default_stream.wait_stream(aux_stream)
        return graph, outputs

    l2_displacer = CuptiKernelProfiler()._clear_buffer

    def wall_us(graph, replays: int) -> list[float]:
        events = []
        for _ in range(replays):
            for _ in range(4):
                l2_displacer.sum()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graph.replay()
            end.record()
            events.append((start, end))
        torch.cuda.synchronize()
        return [start.elapsed_time(end) * 1e3 for start, end in events]

    windows = defaultdict(list)
    for case in json.loads((exchange / CASES).read_text()):
        main, aux = (
            [[launch_of(call, repeat) for call in case[side]] for repeat in range(count)]
            for side, count in (("main", 3), ("aux", 16))
        )
        graphs = {f"{p},{q}": capture(main[:p], aux[:q]) for p, q in REPEATS}
        walls = defaultdict(list)
        for graph, _ in graphs.values():
            wall_us(graph, 3)
        for _ in range(PASSES):
            for key, (graph, _) in graphs.items():
                walls[key] += wall_us(graph, REPLAYS)
        run = {
            "rows": case["rows"],
            "us": {key: round(trimmed_mean(values), 2) for key, values in walls.items()},
        }
        windows[case["stream"]].append(run)
        print(case["stream"], run, flush=True)
        (exchange / WINDOWS).write_text(json.dumps(windows))
        del graphs, main, aux
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    if sys.argv[1:] == [WORKER]:
        measure(Path("/io"))
        return
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", default=ROWS)
    parser.add_argument("--streams", nargs="+", choices=STREAMS, default=list(STREAMS))
    arguments = parser.parse_args()
    run_in_image(arguments.streams, arguments.rows, arguments.out)


if __name__ == "__main__":
    main()
