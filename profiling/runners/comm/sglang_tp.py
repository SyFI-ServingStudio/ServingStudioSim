"""SGLang tensor-parallel collectives, as SGLang's TP group runs them.

Backend ``sglang_tp`` (kinds ``all_reduce`` and ``row_all_gather``), run in
SGLang's environment (the Ergo image's custom all-reduce, NCCL and Torch).

All-reduce. ``GroupCoordinator.all_reduce`` sends a message to SGLang's
custom all-reduce v2 (``device_communicators/custom_all_reduce_v2.py``) when
``should_custom_ar`` accepts it (one-shot/two-shot push or pull, by the tuned
size thresholds; at most ``SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB``) and to
NCCL otherwise. The runner builds the same ``CustomAllReduceV2`` over a gloo
group and makes the same choice per size, so one row is whatever SGLang runs
for that message. Calls are captured in a CUDA graph (SGLang's decode and
target-verify graphs; the custom all-reduce's graph thresholds) and replayed
back to back; the time is rank 0's CUDA-event time per call.

The runner bypasses two SGLang checks that read its global parallel state:
the NVLink peer-access probe (the group is one NVLink node) and the same-node
check. Neither changes the kernel.

All-gather. ``GroupCoordinator.all_gather`` of the LM-head logits and the
DSpark draft logits is one NCCL AllGather (``all_gather_into_tensor``) of
equal shards; the runner times that call the same way.
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.runners.comm._batch import all_error, run_comm_batch
from profiling.runners.comm._launcher import TorchMpLauncher
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult

_GRAPH_CALLS = 20
_REPLAYS = 5


def profile_all_reduce_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    if not kwargs_list:
        return []
    num_gpus = int(kwargs_list[0]["num_gpus"])
    if num_gpus < 2:
        return all_error(len(kwargs_list), "all-reduce needs at least 2 GPUs")
    return run_comm_batch(
        TorchMpLauncher(num_gpus, backend="nccl"), _all_reduce_per_rank, kwargs_list
    )


def profile_row_all_gather_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    if not kwargs_list:
        return []
    num_gpus = int(kwargs_list[0]["num_gpus"])
    if num_gpus < 2:
        return all_error(len(kwargs_list), "all-gather needs at least 2 GPUs")
    return run_comm_batch(
        TorchMpLauncher(num_gpus, backend="nccl"), _all_gather_per_rank, kwargs_list
    )


def _custom_all_reduce(torch, dist, rank: int):
    try:
        import sglang.srt.distributed.device_communicators.custom_all_reduce_utils as cau
        import sglang.srt.distributed.device_communicators.custom_all_reduce_v2 as cav2
    except ImportError as exc:
        raise ProfilerNotImplemented("the SGLang environment is required") from exc
    cau.gpu_p2p_access_check = lambda a, b: True
    cav2.in_the_same_node_as = lambda group, source_rank=0: [True] * dist.get_world_size(group)
    cpu = dist.new_group(backend="gloo")
    ca = cav2.CustomAllReduceV2(group=cpu, device=torch.device("cuda", rank))
    return None if ca.disabled else ca


def _time_graph(torch, dist, call, capture_ctx) -> float:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with capture_ctx():
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(_GRAPH_CALLS):
                call()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(_REPLAYS):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    del graph
    return start.elapsed_time(end) / (_REPLAYS * _GRAPH_CALLS)


def _all_reduce_per_rank(*, rank, world_size, specs, warmup, rep):
    import contextlib

    import torch
    import torch.distributed as dist

    ca = _custom_all_reduce(torch, dist, rank)
    results = []
    try:
        sizes = [0] + [int(s["message_size_bytes"]) for s in specs]  # 0: throwaway warm-up
        for i, nbytes in enumerate(sizes):
            spec = specs[i - 1] if i else specs[0]
            torch_dtype = DType.from_value(spec["dtype"]).torch()
            element = torch.tensor([], dtype=torch_dtype).element_size()
            numel = max(16 // element, (max(nbytes, 16384) // element) // 16 * 16)
            x = torch.randn(numel, dtype=torch_dtype, device="cuda")
            use_ca = ca is not None and ca.should_custom_ar(x)
            if use_ca:
                time_ms = _time_graph(torch, dist, lambda: ca.custom_all_reduce(x), ca.capture)
            else:
                time_ms = _time_graph(
                    torch, dist, lambda: dist.all_reduce(x), contextlib.nullcontext
                )
            del x
            if i == 0:
                continue
            actual = numel * element
            algbw = actual / (time_ms * 1e-3) / 1e9
            results.append(
                {
                    "time_ms": time_ms,
                    "algbw_gbps": algbw,
                    "busbw_gbps": algbw * 2 * (world_size - 1) / world_size,
                    "path": "custom" if use_ca else "nccl",
                }
            )
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc
    finally:
        if ca is not None:
            with contextlib.suppress(Exception):
                ca.close()
    return results if rank == 0 else None


def _all_gather_per_rank(*, rank, world_size, specs, warmup, rep):
    import contextlib

    import torch
    import torch.distributed as dist

    results = []
    try:
        for spec in specs:
            # SGLang gathers equal shards: ragged rows pad to the largest.
            rows = max(int(r) for r in spec["per_rank_tokens"])
            hidden = int(spec["hidden_size"])
            torch_dtype = DType.from_value(spec["dtype"]).torch()
            x = torch.randn(rows, hidden, dtype=torch_dtype, device="cuda")
            out = torch.empty(rows * world_size, hidden, dtype=torch_dtype, device="cuda")
            time_ms = _time_graph(
                torch,
                dist,
                lambda: dist.all_gather_into_tensor(out, x),
                contextlib.nullcontext,
            )
            received = (world_size - 1) * x.numel() * x.element_size()
            bw = received / (time_ms * 1e-3) / 1e9
            results.append({"time_ms": time_ms, "algbw_gbps": bw, "busbw_gbps": bw})
            del x, out
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc
    return results if rank == 0 else None
