"""Multi-GPU runner for torch's fused all-gather + GEMM over symmetric memory.

The call is `fused_all_gather_matmul(..., return_A=False)`: no copy of the gathered
input is kept. vLLM v0.36.0's own `sp_all_gather_matmul` leaves `return_A` on, which
adds one copy, so the runner calls torch and not that helper.
"""

from __future__ import annotations

import math
from typing import Any

from profiling.db.args import DType
from profiling.runners.comm._batch import all_error, run_comm_batch
from profiling.runners.comm._launcher import VllmTpGroupLauncher
from profiling.runners.comm._multinode import MultiNodeVllmTpGroupLauncher, spans_nodes
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult

_WARMUP = 20
_ITERS = 50
_SEED = 2345
_SLEEP_CYCLES = 10_000_000
# `_should_use_multimem_all_gather_matmul` in torch/distributed/_symmetric_memory.
_MULTIMEM_MAX_ROWS = 2048


def _records_after_sync_barrier(records: list[Any]) -> list[Any]:
    """Strip the GPU sleep and 1-element NCCL sync all-reduce preceding the timed op."""
    barrier_end_ns = -1
    for rec in records:
        if "nccl" in rec.name.lower():
            barrier_end_ns = max(barrier_end_ns, int(rec.end_ns))
    if barrier_end_ns >= 0:
        return [
            rec
            for rec in records
            if int(rec.start_ns) >= barrier_end_ns and "sleep" not in rec.name.lower()
        ]
    return [rec for rec in records if "sleep" not in rec.name.lower()]


def _try_capture_graph(torch_mod: Any, dist_mod: Any, device: Any, fn: Any) -> tuple[Any, Any]:
    """Capture ``fn`` in a CUDA graph if all ranks succeed, else return ``(None, None)``."""
    graph: Any = None
    captured_out: Any = None
    capture_stream = torch_mod.cuda.Stream(device=device)
    try:
        capture_stream.wait_stream(torch_mod.cuda.current_stream(device))
        with torch_mod.cuda.stream(capture_stream):
            fn()
        torch_mod.cuda.synchronize(device)
        dist_mod.barrier()
        with torch_mod.cuda.stream(capture_stream):
            g = torch_mod.cuda.CUDAGraph()
            with torch_mod.cuda.graph(g, stream=capture_stream):
                captured_out = fn()
        torch_mod.cuda.current_stream(device).wait_stream(capture_stream)
        torch_mod.cuda.synchronize(device)
        graph = g
    except Exception:
        torch_mod.cuda.synchronize(device)
        graph = None
        captured_out = None
    ok = torch_mod.tensor([1 if graph is not None else 0], device=device, dtype=torch_mod.int32)
    dist_mod.all_reduce(ok, op=dist_mod.ReduceOp.MIN)
    if int(ok.item()) == 0:
        return None, None
    return graph, captured_out


def spec_error(spec: dict[str, Any]) -> str | None:
    """Return a validation error string if ``spec`` cannot run on ``fused_all_gather_matmul``."""
    num_gpus = int(spec["num_gpus"])
    if num_gpus < 2:
        return f"fused_ag_gemm requires num_gpus >= 2, got {num_gpus}"
    fabric = str(spec["fabric"])
    if fabric != "nvlink":
        return f"fused_ag_gemm requires NVLink symmetric memory (fabric='nvlink'), got {fabric!r}"
    dtype = DType.from_value(spec["dtype"])
    if dtype is not DType.BF16:
        return f"fused_ag_gemm vllm_symm_mem runner supports dtype=bf16, got {dtype.value}"
    m = int(spec["m"])
    n = int(spec["n"])
    k = int(spec["k"])
    if m < num_gpus or m % num_gpus != 0:
        return f"fused_ag_gemm requires m >= num_gpus and m % num_gpus == 0, got m={m}, num_gpus={num_gpus}"
    if n < 1 or k < 1:
        return f"fused_ag_gemm requires positive n and k, got n={n}, k={k}"
    return None


def reference_ag_gemm(
    torch_mod: Any,
    x_per_rank: list[Any],
    w_per_rank: list[Any],
) -> list[Any]:
    """Independent FP32 PyTorch reference for all-gather + column-parallel GEMM.

    Each rank ``r`` holds activation shard ``x_r: [m / num_gpus, k]`` and local
    weight ``w_r: [n, k]``. The shards are concatenated in rank order into
    ``X: [m, k]``, and each rank computes ``X @ w_r.T`` of shape ``[m, n]``.
    """
    world_size = len(x_per_rank)
    if world_size == 0 or len(w_per_rank) != world_size:
        raise ValueError("x_per_rank and w_per_rank must have equal non-zero length")
    gathered = torch_mod.cat([x_r.float() for x_r in x_per_rank], dim=0)
    return [torch_mod.matmul(gathered, w_r.float().t()) for w_r in w_per_rank]


def profile_fused_ag_gemm_batch(kwargs_list: list[dict[str, Any]]) -> list[RunnerResult]:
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
                len(kwargs_list),
                "all fused_ag_gemm specs in a chunk must share num_gpus and fabric",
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
        import torch.distributed._symmetric_memory as symm_mem
        from vllm.distributed import get_tp_group
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "the alignment vLLM environment (vllm_env) with torch symmetric memory is required"
        ) from exc
    return torch, dist, get_tp_group, symm_mem


def _per_rank_batch(
    *, rank: int, world_size: int, specs: list[dict[str, Any]], warmup: int, rep: int
) -> list[dict[str, float]] | None:
    from profiling.profilers.cupti_kernel_profiler import (
        CuptiKernelProfiler,
        interval_union_duration_ns,
    )

    torch, dist, get_tp_group, symm_mem = _imports()
    group = get_tp_group()
    if group.world_size != world_size or group.rank_in_group != rank:
        raise KernelLaunchFailed("vLLM TP group does not match the spawned ranks")
    if not hasattr(torch.ops.symm_mem, "fused_all_gather_matmul"):
        raise ProfilerNotImplemented("torch.ops.symm_mem.fused_all_gather_matmul is unavailable")
    device = torch.device("cuda", torch.cuda.current_device())

    # The workspace cannot grow inside a CUDA graph capture. Up to _MULTIMEM_MAX_ROWS rows
    # torch gathers all of them into it; above, each rank only stages its own shard.
    group_name = group.device_group.group_name

    def workspace_rows(m: int) -> int:
        return max(m // world_size, min(m, _MULTIMEM_MAX_ROWS))

    symm_mem.get_symm_mem_workspace(
        group_name,
        min_size=max(workspace_rows(int(s["m"])) * int(s["k"]) * 2 for s in specs),  # bf16
    )

    # include_memcpy=True captures copy-engine transfers overlapped with chunked GEMMs;
    # interval_union_duration_ns merges concurrent compute+copy streams without double-counting.
    profiler = CuptiKernelProfiler(device=device, include_memcpy=True)
    num_warmup = max(int(warmup), _WARMUP) if warmup else _WARMUP
    num_iters = min(max(int(rep), _ITERS), _ITERS) if rep else _ITERS

    ordered: list[dict[str, float] | None] = [None] * len(specs)
    for idx, spec in enumerate(specs):
        m = int(spec["m"])
        n = int(spec["n"])
        k = int(spec["k"])
        m_per_rank = m // world_size

        gen_x = torch.Generator(device=device).manual_seed(_SEED + rank)
        gen_w = torch.Generator(device=device).manual_seed(_SEED + 1000 + rank)
        x = torch.randn((m_per_rank, k), dtype=torch.bfloat16, device=device, generator=gen_x)
        w = (
            torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen_w)
            / math.sqrt(k)
        ).to(torch.bfloat16)

        def launch(x=x, w=w):
            _, outputs = torch.ops.symm_mem.fused_all_gather_matmul(
                x, [w.t()], gather_dim=0, group_name=group_name, return_A=False
            )
            return outputs[0]

        # Correctness check against FP32 PyTorch all-gather + matmul.
        actual = launch()
        torch.cuda.synchronize(device)
        _check_correctness(
            torch_mod=torch,
            dist_mod=dist,
            x=x,
            w=w,
            actual=actual,
            world_size=world_size,
        )

        for _ in range(num_warmup):
            launch()
        torch.cuda.synchronize(device)
        dist.barrier()

        # Capture in a CUDA graph (matching vLLM FULL_AND_PIECEWISE execution so
        # multi-kernel m > 2048 schedules replay back-to-back without eager Python
        # launch gaps) and align all ranks on-GPU via sleep + 1-element all_reduce.
        graph, _captured_out = _try_capture_graph(torch, dist, device, launch)
        exec_fn = graph.replay if graph is not None else launch
        sync_token = torch.zeros((1,), device=device, dtype=torch.float32)

        def timed_launch(
            exec_fn=exec_fn, sync_token=sync_token, torch=torch, dist=dist
        ) -> None:
            torch.cuda._sleep(_SLEEP_CYCLES)
            dist.all_reduce(sync_token)
            exec_fn()

        # Warm up the synchronized replay path once before CUPTI capture.
        timed_launch()
        torch.cuda.synchronize(device)
        dist.barrier()

        # Time the entire fused call (barriers + chunked GEMMs + splitKreduce + copies)
        # as one synchronized CUPTI unit, keeping slowest rank median across launches.
        per_launch_ms: list[float] = []
        for _ in range(num_iters):
            records = profiler.capture_once(timed_launch, clear_l2_before_run=True)
            op_records = _records_after_sync_barrier(records)
            if not op_records:
                raise KernelLaunchFailed("no CUPTI kernel records captured for fused_ag_gemm")
            per_launch_ms.append(interval_union_duration_ns(op_records) / 1e6)

        local = torch.tensor(per_launch_ms, device=device, dtype=torch.float64)
        ranks = [torch.empty_like(local) for _ in range(world_size)]
        dist.all_gather(ranks, local)
        table = torch.stack(ranks)  # [rank, launch]
        time_ms = float(table.max(dim=0).values.median().item())

        if rank == 0:
            ag_bytes = m * k * x.element_size()
            wire_bytes = ag_bytes * (world_size - 1) / world_size
            elapsed_s = time_ms / 1000.0
            ordered[idx] = {
                "time_ms": time_ms,
                "algbw_gbps": (ag_bytes / elapsed_s) / 1e9 if elapsed_s > 0 else 0.0,
                "busbw_gbps": (wire_bytes / elapsed_s) / 1e9 if elapsed_s > 0 else 0.0,
                "energy_j": 0.0,
            }

    torch.cuda.synchronize(device)
    group.barrier()
    if rank != 0:
        return None
    if any(item is None for item in ordered):
        raise KernelLaunchFailed("missing rank-0 fused_ag_gemm result")
    return ordered  # type: ignore[return-value]


def _check_correctness(
    *,
    torch_mod: Any,
    dist_mod: Any,
    x: Any,
    w: Any,
    actual: Any,
    world_size: int,
) -> None:
    gathered_parts = [torch_mod.empty_like(x) for _ in range(world_size)]
    dist_mod.all_gather(gathered_parts, x.contiguous())
    gathered_x = torch_mod.cat(gathered_parts, dim=0)
    expected = torch_mod.matmul(gathered_x.float(), w.float().t())

    tolerance = 2e-2 * expected.abs() + 3e-2
    excess = ((actual.float() - expected).abs() - tolerance).max().reshape(1)
    dist_mod.all_reduce(excess, op=dist_mod.ReduceOp.MAX)
    if float(excess.item()) > 0.0:
        raise KernelLaunchFailed(
            f"fused_ag_gemm differs from FP32 PyTorch reference by {float(excess.item()):.4g} "
            "beyond tolerance"
        )
