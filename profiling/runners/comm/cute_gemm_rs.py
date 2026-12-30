"""Multi-GPU runner for vLLM's CuTe DSL fused GEMM + reduce-scatter (`Sm100GemmRsAr`).

``_graph`` times the call.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from types import SimpleNamespace
from typing import Any

from profiling.db.args import DType
from profiling.runners.comm._batch import all_error, run_comm_batch
from profiling.runners.comm._graph import GRAPH_CALLS, collective_time_ms
from profiling.runners.comm._launcher import VllmTpGroupLauncher
from profiling.runners.comm._multinode import MultiNodeVllmTpGroupLauncher, spans_nodes
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult

SUPPORTED_TP_SIZES = frozenset({2, 4, 8, 16})
_SEED = 1234


def spec_error(spec: dict[str, Any]) -> str | None:
    """Return a validation error string if ``spec`` cannot run on ``Sm100GemmRsAr``."""
    num_gpus = int(spec["num_gpus"])
    if num_gpus not in SUPPORTED_TP_SIZES:
        return (
            f"cute_gemm_rs requires num_gpus in {sorted(SUPPORTED_TP_SIZES)} "
            f"(1 < TP <= 16 and 128 % TP == 0), got {num_gpus}"
        )
    fabric = str(spec["fabric"])
    if fabric != "nvlink":
        return f"cute_gemm_rs requires NVLink multicast (fabric='nvlink'), got {fabric!r}"
    dtype = DType.from_value(spec["dtype"])
    if dtype is not DType.BF16:
        return f"cute_gemm_rs vllm_cutedsl runner supports dtype=bf16, got {dtype.value}"
    m = int(spec["m"])
    n = int(spec["n"])
    k = int(spec["k"])
    if m < 1:
        return f"cute_gemm_rs requires m >= 1, got {m}"
    if n < 128 or n % 128 != 0:
        return f"cute_gemm_rs requires n >= 128 and n % 128 == 0, got {n}"
    if k < 64 or k % 64 != 0:
        return f"cute_gemm_rs requires k >= 64 and k % 64 == 0 for bf16, got {k}"
    return None


def reference_gemm_rs(
    torch_mod: Any,
    x_per_rank: list[Any],
    w_per_rank: list[Any],
) -> list[Any]:
    """Independent FP32 PyTorch reference for row-parallel GEMM + reduce-scatter.

    Each rank ``r`` holds ``x_r: [m, k]`` and ``w_r: [n, k]``. The partial
    products ``x_r @ w_r.T`` are summed across ranks in FP32, zero-padded to a
    multiple of ``world_size`` along ``m``, and scattered into equal slices of
    ``local_m = ceil(m / world_size)`` rows per rank.
    """
    world_size = len(x_per_rank)
    if world_size == 0 or len(w_per_rank) != world_size:
        raise ValueError("x_per_rank and w_per_rank must have equal non-zero length")
    m = x_per_rank[0].shape[0]
    n = w_per_rank[0].shape[0]
    padded_m = ((m + world_size - 1) // world_size) * world_size
    local_m = padded_m // world_size

    total = torch_mod.zeros((padded_m, n), dtype=torch_mod.float32, device=x_per_rank[0].device)
    for x_r, w_r in zip(x_per_rank, w_per_rank, strict=True):
        total[:m] += torch_mod.matmul(x_r.float(), w_r.float().t())
    return [total[r * local_m : (r + 1) * local_m].clone() for r in range(world_size)]


def profile_cute_gemm_rs_batch(kwargs_list: list[dict[str, Any]]) -> list[RunnerResult]:
    if not kwargs_list:
        return []
    results: list[RunnerResult | None] = [None] * len(kwargs_list)
    runnable: list[int] = []
    for idx, spec in enumerate(kwargs_list):
        error = spec_error(spec)
        if error is None:
            runnable.append(idx)
        else:
            results[idx] = RunnerResult(error=error)

    if runnable:
        num_gpus = int(kwargs_list[runnable[0]]["num_gpus"])
        fabric = str(kwargs_list[runnable[0]]["fabric"])
        if any(
            int(kwargs_list[i]["num_gpus"]) != num_gpus or str(kwargs_list[i]["fabric"]) != fabric
            for i in runnable
        ):
            return all_error(
                len(kwargs_list), "all cute_gemm_rs specs in a chunk must share num_gpus and fabric"
            )
        launcher = (
            MultiNodeVllmTpGroupLauncher(num_gpus)
            if spans_nodes(num_gpus, fabric)
            else VllmTpGroupLauncher(num_gpus)
        )
        measured = run_comm_batch(
            launcher,
            _per_rank_batch,
            [kwargs_list[i] for i in runnable],
        )
        for idx, res in zip(runnable, measured, strict=True):
            results[idx] = res

    return [res for res in results if res is not None]


def _imports():
    try:
        import torch
        import torch.distributed as dist
        from vllm.distributed import get_tp_group
        from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import GemmRsAr
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "the alignment vLLM environment (vllm_env) with CuTe DSL GemmRsAr is required"
        ) from exc
    return torch, dist, get_tp_group, GemmRsAr, UnquantizedLinearMethod


def _per_rank_batch(
    *, rank: int, world_size: int, specs: list[dict[str, Any]]
) -> list[dict[str, float]] | None:
    torch, dist, get_tp_group, GemmRsAr, UnquantizedLinearMethod = _imports()
    group = get_tp_group()
    if group.world_size != world_size or group.rank_in_group != rank:
        raise KernelLaunchFailed("vLLM TP group does not match the spawned ranks")
    device = torch.device("cuda", torch.cuda.current_device())

    # Group by output width N so one multicast workspace serves all M/K shapes of that N.
    by_n: dict[int, list[int]] = defaultdict(list)
    for idx, spec in enumerate(specs):
        by_n[int(spec["n"])].append(idx)

    ordered: list[dict[str, float] | None] = [None] * len(specs)

    for n, indices in by_n.items():
        max_m = max(128, max(int(specs[i]["m"]) for i in indices))
        gemm_rs = GemmRsAr(max_M=max_m, N=n, all_reduce=False)
        try:
            for idx in indices:
                spec = specs[idx]
                m = int(spec["m"])
                k = int(spec["k"])
                gen = torch.Generator(device=device).manual_seed(_SEED + rank)
                x = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
                w = (
                    torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen)
                    / math.sqrt(k)
                ).to(torch.bfloat16)
                # Every call of the timed graph has its own copy: a layer's weight is not in
                # L2 when the layer runs.
                linears = [
                    SimpleNamespace(
                        weight=w.clone(),
                        quant_method=UnquantizedLinearMethod(),
                        weight_scale=None,
                    )
                    for _ in range(GRAPH_CALLS)
                ]
                turn = itertools.cycle(linears)
                if not gemm_rs.can_run(linears[0]):
                    raise KernelLaunchFailed(
                        f"GemmRsAr.can_run rejected weight shape ({n}, {k}) dtype=bf16"
                    )

                def launch(x=x, turn=turn, gemm_rs=gemm_rs):
                    return gemm_rs.apply(x, next(turn))

                # Correctness check against FP32 PyTorch matmul + reduce-scatter.
                actual = launch()
                torch.cuda.synchronize(device)
                _check_correctness(
                    torch_mod=torch,
                    dist_mod=dist,
                    x=x,
                    w=w,
                    actual=actual,
                    rank=rank,
                    world_size=world_size,
                )

                time_ms = collective_time_ms(torch, launch, group=group.device_group)
                if rank == 0:
                    padded_m = ((m + world_size - 1) // world_size) * world_size
                    rs_bytes = padded_m * n * x.element_size()
                    wire_bytes = rs_bytes * (world_size - 1) / world_size
                    elapsed_s = time_ms / 1000.0
                    ordered[idx] = {
                        "time_ms": time_ms,
                        "algbw_gbps": (rs_bytes / elapsed_s) / 1e9 if elapsed_s > 0 else 0.0,
                        "busbw_gbps": (wire_bytes / elapsed_s) / 1e9 if elapsed_s > 0 else 0.0,
                        "energy_j": 0.0,
                    }
        finally:
            torch.cuda.synchronize(device)
            group.barrier()
            del gemm_rs
            torch.cuda.empty_cache()

    if rank != 0:
        return None
    if any(item is None for item in ordered):
        raise KernelLaunchFailed("missing rank-0 cute_gemm_rs result")
    return ordered  # type: ignore[return-value]


def _check_correctness(
    *,
    torch_mod: Any,
    dist_mod: Any,
    x: Any,
    w: Any,
    actual: Any,
    rank: int,
    world_size: int,
) -> None:
    m = x.shape[0]
    n = w.shape[0]
    padded_m = ((m + world_size - 1) // world_size) * world_size
    local_m = padded_m // world_size

    partial = torch_mod.zeros((padded_m, n), dtype=torch_mod.float32, device=x.device)
    partial[:m] = torch_mod.matmul(x.float(), w.float().t())
    dist_mod.all_reduce(partial, op=dist_mod.ReduceOp.SUM)
    expected = partial[rank * local_m : (rank + 1) * local_m]

    # Eight-rank BF16 GEMM + reduce-scatter accumulates BF16 rounding across
    # K and all ranks; 5e-2 relative + 5e-2 absolute catches any real mismatch
    # while absorbing tail BF16 ULP drift across large (M, N) outputs.
    tolerance = 5e-2 * expected.abs() + 5e-2
    excess = ((actual.float() - expected).abs() - tolerance).max().reshape(1)
    dist_mod.all_reduce(excess, op=dist_mod.ReduceOp.MAX)
    if float(excess.item()) > 0.0:
        raise KernelLaunchFailed(
            f"cute_gemm_rs differs from FP32 PyTorch reference by {float(excess.item()):.4g} "
            "beyond tolerance"
        )
