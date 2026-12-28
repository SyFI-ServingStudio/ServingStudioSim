"""FlashInfer MNNVL all-reduce runners: standalone and fused with residual + RMSNorm.

The standalone call mirrors vLLM's ``FlashInferAllReduce.all_reduce`` on B200
when ``VLLM_FLASHINFER_ALLREDUCE_BACKEND=auto`` resolves to ``mnnvl``
(``vllm/distributed/device_communicators/flashinfer_all_reduce.py``
``_resolve_fi_ar_backend`` and ``all_reduce``):

- the workspace is ``create_allreduce_fusion_workspace(backend="mnnvl", ...)``
  over the TP group's gloo CPU group, sized by vLLM's per-world-size byte budget;
- the call is ``allreduce_fusion(pattern=kAllReduce, launch_with_pdl=True,
  trigger_completion_at_end=num_tokens > 16)`` with no ``use_oneshot``, so
  FlashInfer's AUTO rule picks one-shot iff
  ``num_tokens * hidden_dim * num_gpus * elem_size <= 1 MiB``
  (``flashinfer/comm/trtllm_mnnvl_ar.py`` ``MNNVL_ONE_SHOT_THRESHOLD``).

The fused call mirrors vLLM's ``allreduce_rms`` compilation pass
(``vllm/compilation/passes/fusion/allreduce_rms_fusion.py``
``call_trtllm_fused_allreduce_norm``) over the same workspace: pattern
``kARResidualRMSNorm`` with ``use_oneshot=None`` (vLLM leaves the MNNVL
strategy to FlashInfer), ``fp32_acc`` and the spec's PDL arguments.

The timed boundary is the same CUDA-graph replay throughput as the TRT-LLM
backend, reduced to the slowest rank. Before timing, the output is checked against an
fp32 reference: the rank sum (standalone), or the rank sum plus residual and its
RMSNorm (fused).

``flashinfer_mnnvl_unbudgeted_twoshot`` is the standalone call outside vLLM's
dispatch: the workspace is sized to the chunk's largest request instead of the
byte budget and the call forces two-shot, so a tensor vLLM would send to another
all-reduce still runs on the MNNVL kernel.
"""

from __future__ import annotations

from collections import defaultdict
from functools import partial

from profiling.db.args import DType
from profiling.runners.comm._batch import run_comm_batch
from profiling.runners.comm._launcher import TorchMpLauncher
from profiling.runners.comm._multinode import MultiNodeTorchLauncher, spans_nodes
from profiling.runners.comm.flashinfer_trtllm import _comm_payload, _time_cuda_graph
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult

# vLLM's standalone FlashInfer all-reduce byte budget on SM100, keyed by TP size
# (``FI_ALLREDUCE_FUSION_MAX_SIZE_MB[100]`` in
# ``vllm/compilation/passes/fusion/allreduce_rms_fusion.py``). SM100 has no
# ``FI_MNNVL_ALLREDUCE_MAX_SIZE_MB`` override, so this budget both sizes the
# workspace and bounds the tensors vLLM dispatches to FlashInfer; larger
# tensors fall through to another all-reduce backend. The one statement of the
# budget on the Python side: the kernel DOC and the backend's ``sm_100a`` gate
# refer to it rather than repeat it. vLLM's TP16 row is multi-node MNNVL (four
# GB200 trays), which the runner spreads over a multi-node job. A Rust test
# (simulator/engine/src/timing/kernels/all_reduce_fusion.rs) checks these rows against
# the simulator's copy of vLLM's table.
SM100_MAX_SIZE_MB: dict[int, float] = {2: 64, 4: 32, 8: 1, 16: 64}
# The same table's SM103 (B300) row, ``FI_ALLREDUCE_FUSION_MAX_SIZE_MB[103]``.
SM103_MAX_SIZE_MB: dict[int, float] = {2: 64, 4: 64, 8: 4, 16: 64}
#: vLLM keys the budget by the exact compute capability.
MAX_SIZE_MB_BY_CAPABILITY: dict[tuple[int, int], dict[int, float]] = {
    (10, 0): SM100_MAX_SIZE_MB,
    (10, 3): SM103_MAX_SIZE_MB,
}
MIB = 1024 * 1024
# vLLM ``PDL_ADVANCE_LAUNCH_TOKENS``; FlashInfer ignores it on MNNVL but the
# call keeps production's arguments.
PDL_ADVANCE_LAUNCH_TOKENS = 16
# The fused runner's RMSNorm epsilon, as the trtllm fused runner uses.
RMS_EPS = 1e-6
# FlashInfer ``MNNVL_ONE_SHOT_THRESHOLD`` (bytes of num_tokens*hidden*tp*elem).
ONE_SHOT_THRESHOLD_BYTES = 64 * 1024 * 8 * 2
# Graph replay amortizes host launch cost over several back-to-back collectives.
OPERATIONS_PER_GRAPH = 10
# The family default (100 timed ops, about 1 ms at small T) leaves microsecond
# rows at +-30% run to run; time at least this many ops per shape instead.
MIN_TIMED_OPERATIONS = 1000

_ELEM_SIZE = {DType.BF16: 2, DType.FP16: 2, DType.FP32: 4}


def _device_capability() -> tuple[int, int]:
    """The measuring device's capability; SM100 where no GPU is visible (CPU tests)."""
    try:
        import torch

        if torch.cuda.is_available():
            return tuple(torch.cuda.get_device_capability())
    except ImportError:
        pass
    return (10, 0)


def budget_table(capability: tuple[int, int] | None = None) -> dict[int, float]:
    capability = _device_capability() if capability is None else capability
    if capability not in MAX_SIZE_MB_BY_CAPABILITY:
        raise ProfilerNotImplemented(
            f"no vLLM FlashInfer all-reduce budget for compute capability {capability}"
        )
    return MAX_SIZE_MB_BY_CAPABILITY[capability]


def max_workspace_bytes(num_gpus: int, capability: tuple[int, int] | None = None) -> int:
    return int(budget_table(capability)[num_gpus] * MIB)


def uses_oneshot(num_gpus: int, num_tokens: int, hidden_dim: int, dtype: DType) -> bool:
    """FlashInfer MNNVL AUTO strategy (documentation and tests for the Rust side)."""
    return num_tokens * hidden_dim * num_gpus * _ELEM_SIZE[dtype] <= ONE_SHOT_THRESHOLD_BYTES


def spec_error(spec: dict) -> str | None:
    """Reason vLLM would not route ``spec`` to the MNNVL all-reduce, else None."""
    num_gpus = int(spec["num_gpus"])
    if num_gpus not in SM100_MAX_SIZE_MB:
        # Every capability's table has the same TP keys (a Rust test checks both).
        sizes = "/".join(str(size) for size in sorted(SM100_MAX_SIZE_MB))
        return (
            f"the FlashInfer MNNVL all-reduce runner measures TP {sizes}, got {num_gpus}"
        )
    if spec["fabric"] != "nvlink":
        return f"FlashInfer MNNVL all-reduce needs NVLink multicast, got fabric={spec['fabric']!r}"
    dtype = DType.from_value(spec["dtype"])
    if dtype not in _ELEM_SIZE:
        return f"FlashInfer all-reduce does not support dtype {dtype.value}"
    num_tokens = int(spec["num_tokens"])
    hidden_dim = int(spec["hidden_dim"])
    if num_tokens < 1 or hidden_dim < 1:
        return f"num_tokens and hidden_dim must be positive, got {num_tokens}, {hidden_dim}"
    nbytes = num_tokens * hidden_dim * _ELEM_SIZE[dtype]
    budget = max_workspace_bytes(num_gpus)
    if nbytes > budget:
        return (
            f"{nbytes} bytes exceeds vLLM's TP{num_gpus} FlashInfer all-reduce "
            f"budget of {budget} bytes; production dispatches another backend"
        )
    return None


def unbudgeted_spec_error(spec: dict) -> str | None:
    """``spec_error`` without vLLM's byte budget: the workspace is sized to the request."""
    error = spec_error(spec)
    if error is not None and "budget" in error:
        return None
    return error


def fused_spec_error(spec: dict) -> str | None:
    """``spec_error`` plus the fused call's strategy: vLLM never forces it on MNNVL."""
    if spec["strategy"] != "auto":
        return (
            "vLLM leaves the MNNVL one-shot/two-shot choice to FlashInfer "
            f"(strategy auto), got strategy={spec['strategy']!r}"
        )
    return spec_error(spec)


def profile_all_reduce_fusion_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    return _profile_batch(kwargs_list, spec_error, _all_reduce_per_rank_batch)


def profile_all_reduce_residual_rms_norm_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    return _profile_batch(kwargs_list, fused_spec_error, _fused_per_rank_batch)


def profile_all_reduce_fusion_unbudgeted_twoshot_batch(
    kwargs_list: list[dict],
) -> list[RunnerResult]:
    return _profile_batch(
        kwargs_list,
        unbudgeted_spec_error,
        partial(_all_reduce_per_rank_batch, sized=True, use_oneshot=False),
    )


def _profile_batch(kwargs_list: list[dict], error_fn, per_rank_fn) -> list[RunnerResult]:
    if not kwargs_list:
        return []
    results: list[RunnerResult | None] = [None] * len(kwargs_list)
    runnable: list[int] = []
    for index, spec in enumerate(kwargs_list):
        error = error_fn(spec)
        if error is None:
            runnable.append(index)
        else:
            results[index] = RunnerResult(error=error)
    if runnable:
        num_gpus = int(kwargs_list[runnable[0]]["num_gpus"])
        fabric = str(kwargs_list[runnable[0]].get("fabric", "nvlink"))
        # A TP group larger than one NVL72 tray spans the job's trays over MNNVL.
        launcher = (
            MultiNodeTorchLauncher(num_gpus, backend="cpu:gloo,cuda:nccl")
            if spans_nodes(num_gpus, fabric)
            else TorchMpLauncher(num_gpus, backend="cpu:gloo,cuda:nccl")
        )
        measured = run_comm_batch(
            launcher,
            per_rank_fn,
            [kwargs_list[index] for index in runnable],
        )
        for index, result in zip(runnable, measured, strict=True):
            results[index] = result
    return [result for result in results if result is not None]


def _all_reduce_per_rank_batch(
    *,
    rank: int,
    world_size: int,
    specs: list[dict],
    warmup: int,
    rep: int,
    sized: bool = False,
    use_oneshot: bool | None = None,
) -> list[dict] | None:
    """``sized`` sizes the workspace to the chunk's largest request instead of vLLM's
    budget; ``use_oneshot`` forces the strategy (None leaves FlashInfer's AUTO)."""
    return _per_rank_batch(
        partial(_profile_one_shape, use_oneshot=use_oneshot),
        rank,
        world_size,
        specs,
        warmup,
        rep,
        sized=sized,
    )


def _fused_per_rank_batch(
    *, rank: int, world_size: int, specs: list[dict], warmup: int, rep: int
) -> list[dict] | None:
    return _per_rank_batch(_profile_one_fused_shape, rank, world_size, specs, warmup, rep)


def _per_rank_batch(
    profile_one,
    rank: int,
    world_size: int,
    specs: list[dict],
    warmup: int,
    rep: int,
    *,
    sized: bool = False,
) -> list[dict] | None:
    flashinfer_comm, torch, dist, torch_dist_backend = _imports()
    # vLLM passes the TP group's gloo CPU group to the workspace.
    cpu_group = dist.new_group(backend="gloo")
    by_workspace: dict[tuple[int, DType], list[tuple[int, dict]]] = defaultdict(list)
    for spec_index, spec in enumerate(specs):
        dtype = DType.from_value(spec["dtype"])
        by_workspace[(int(spec["hidden_dim"]), dtype)].append((spec_index, spec))

    ordered: list[dict | None] = [None] * len(specs)
    try:
        for (hidden_dim, dtype), indexed_specs in by_workspace.items():
            torch_dtype = dtype.torch()
            if sized:
                max_token_num = max(int(spec["num_tokens"]) for _, spec in indexed_specs)
            else:
                max_token_num = max_workspace_bytes(world_size) // (hidden_dim * _ELEM_SIZE[dtype])
            workspace = flashinfer_comm.create_allreduce_fusion_workspace(
                backend="mnnvl",
                world_size=world_size,
                rank=rank,
                max_token_num=max_token_num,
                hidden_dim=hidden_dim,
                dtype=torch_dtype,
                comm_backend=torch_dist_backend(group=cpu_group),
                group=cpu_group,
            )
            try:
                if not getattr(workspace, "mc_ptr", 0):
                    raise RuntimeError("FlashInfer MNNVL multicast is unavailable")
                for spec_index, spec in indexed_specs:
                    ordered[spec_index] = profile_one(
                        flashinfer_comm=flashinfer_comm,
                        torch=torch,
                        dist=dist,
                        workspace=workspace,
                        rank=rank,
                        world_size=world_size,
                        spec=spec,
                        torch_dtype=torch_dtype,
                        warmup=warmup,
                        rep=rep,
                    )
            finally:
                workspace.destroy()
    except (RuntimeError, ValueError, AssertionError) as exc:
        raise KernelLaunchFailed(str(exc)) from exc

    if rank != 0:
        return None
    if any(result is None for result in ordered):
        raise KernelLaunchFailed("missing rank-0 MNNVL result")
    return ordered


def _imports():
    try:
        import flashinfer.comm as flashinfer_comm
        import torch
        import torch.distributed as dist
        from flashinfer.comm.mnnvl import TorchDistBackend
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "the vLLM fork environment with FlashInfer comm is required"
        ) from exc
    return flashinfer_comm, torch, dist, TorchDistBackend


def _profile_one_shape(
    *,
    flashinfer_comm,
    torch,
    dist,
    workspace,
    rank: int,
    world_size: int,
    spec: dict,
    torch_dtype,
    warmup: int,
    rep: int,
    use_oneshot: bool | None = None,
) -> dict:
    from flashinfer.comm.trtllm_mnnvl_ar import MNNVLAllreduceFusionStrategy as Strategy

    num_tokens = int(spec["num_tokens"])
    hidden_dim = int(spec["hidden_dim"])
    strategy = {None: Strategy.AUTO, True: Strategy.ONESHOT, False: Strategy.TWOSHOT}[use_oneshot]
    if not workspace.is_buffer_size_sufficient(
        tp_size=world_size,
        num_tokens=num_tokens,
        hidden_dim=hidden_dim,
        dtype=torch_dtype,
        strategy=strategy,
    ):
        raise ValueError(
            f"MNNVL workspace cannot hold num_tokens={num_tokens} hidden_dim={hidden_dim}"
        )
    generator = torch.Generator(device="cuda").manual_seed(1234 + rank)
    input_tensor = torch.randn(
        num_tokens, hidden_dim, dtype=torch_dtype, device="cuda", generator=generator
    )

    def launch():
        return flashinfer_comm.allreduce_fusion(
            input=input_tensor,
            workspace=workspace,
            pattern=flashinfer_comm.AllReduceFusionPattern.kAllReduce,
            launch_with_pdl=True,
            trigger_completion_at_end=num_tokens > PDL_ADVANCE_LAUNCH_TOKENS,
            use_oneshot=use_oneshot,
        )

    output_tensor = launch()
    torch.cuda.synchronize()
    _check_against_torch_sum(
        torch=torch,
        dist=dist,
        input_tensor=input_tensor,
        output_tensor=output_tensor,
        world_size=world_size,
    )

    time_ms = _time_cuda_graph(
        torch=torch,
        dist=dist,
        launch=launch,
        input_tensor=input_tensor,
        warmup=warmup,
        rep=max(rep, MIN_TIMED_OPERATIONS),
        operations_per_graph=OPERATIONS_PER_GRAPH,
    )
    return _comm_payload(
        time_ms=time_ms,
        message_size_bytes=input_tensor.numel() * input_tensor.element_size(),
        world_size=world_size,
    )


def _profile_one_fused_shape(
    *,
    flashinfer_comm,
    torch,
    dist,
    workspace,
    rank: int,
    world_size: int,
    spec: dict,
    torch_dtype,
    warmup: int,
    rep: int,
) -> dict:
    num_tokens = int(spec["num_tokens"])
    hidden_dim = int(spec["hidden_dim"])
    if not workspace.is_buffer_size_sufficient(
        tp_size=world_size,
        num_tokens=num_tokens,
        hidden_dim=hidden_dim,
        dtype=torch_dtype,
    ):
        raise ValueError(
            f"MNNVL workspace cannot hold num_tokens={num_tokens} hidden_dim={hidden_dim}"
        )
    generator = torch.Generator(device="cuda").manual_seed(1234 + rank)
    input_tensor = torch.randn(
        num_tokens, hidden_dim, dtype=torch_dtype, device="cuda", generator=generator
    )
    # The residual stream is replicated across TP ranks, as in production.
    residual_in = torch.randn(
        num_tokens,
        hidden_dim,
        dtype=torch_dtype,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(4321),
    )
    residual_out = torch.empty_like(input_tensor)
    norm_out = torch.empty_like(input_tensor)
    rms_gamma = torch.ones(hidden_dim, dtype=torch_dtype, device="cuda")

    def launch():
        flashinfer_comm.allreduce_fusion(
            input=input_tensor,
            workspace=workspace,
            pattern=flashinfer_comm.AllReduceFusionPattern.kARResidualRMSNorm,
            launch_with_pdl=bool(spec["launch_with_pdl"]),
            residual_out=residual_out,
            norm_out=norm_out,
            residual_in=residual_in,
            rms_gamma=rms_gamma,
            rms_eps=RMS_EPS,
            use_oneshot=None,
            fp32_acc=bool(spec["fp32_acc"]),
            trigger_completion_at_end=bool(spec["trigger_completion_at_end"]),
        )

    launch()
    torch.cuda.synchronize()
    gathered = [torch.empty_like(input_tensor) for _ in range(world_size)]
    dist.all_gather(gathered, input_tensor)
    summed = torch.stack(gathered).float().sum(dim=0) + residual_in.float()
    normed = summed * torch.rsqrt(summed.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
    _check_close(torch=torch, dist=dist, actual=residual_out, reference=summed, what="residual")
    _check_close(torch=torch, dist=dist, actual=norm_out, reference=normed, what="RMSNorm")

    time_ms = _time_cuda_graph(
        torch=torch,
        dist=dist,
        launch=launch,
        input_tensor=input_tensor,
        warmup=warmup,
        rep=max(rep, MIN_TIMED_OPERATIONS),
        operations_per_graph=OPERATIONS_PER_GRAPH,
    )
    return _comm_payload(
        time_ms=time_ms,
        message_size_bytes=input_tensor.numel() * input_tensor.element_size(),
        world_size=world_size,
    )


def _check_close(*, torch, dist, actual, reference, what: str) -> None:
    tolerance = 2e-2 * reference.abs() + 3e-2
    worst = ((actual.float() - reference).abs() - tolerance).max().reshape(1)
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    if worst.item() > 0:
        raise AssertionError(
            f"MNNVL fused {what} differs from the fp32 reference by {worst.item():.4g} "
            "beyond tolerance"
        )


def _check_against_torch_sum(*, torch, dist, input_tensor, output_tensor, world_size: int) -> None:
    gathered = [torch.empty_like(input_tensor) for _ in range(world_size)]
    dist.all_gather(gathered, input_tensor)
    reference = torch.stack(gathered).float().sum(dim=0)
    # One bf16 rounding of the fp32 sum, plus slack for a low-precision
    # accumulation order inside the kernel.
    tolerance = 2e-2 * reference.abs() + 3e-2
    excess = ((output_tensor.float() - reference).abs() - tolerance).max()
    worst = excess.reshape(1)
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    if worst.item() > 0:
        raise AssertionError(
            f"MNNVL all-reduce differs from the torch rank sum by {worst.item():.4g} "
            "beyond tolerance"
        )
