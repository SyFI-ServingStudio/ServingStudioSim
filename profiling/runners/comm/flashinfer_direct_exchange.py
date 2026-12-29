"""FlashInfer's own direct-write exchange kernels on one NVLink node (list-native).

* ``row_all_gather`` and ``moe_ep_reduce_scatter``: ``flashinfer.comm.mixed_comm``
  with a named mode. ``FUSED_OPT_WAITS_MC`` stores through an NVLink multicast
  mapping (and reduces with multicast loads), ``FUSED_OPT_WAITS_UC`` stores to
  each peer in turn. ``use_autotune`` is off, so the handler never picks a mode
  and never falls back to NCCL.
* ``partial_output_all_to_all``: ``flashinfer.comm.dcp_alltoall``, the all-to-all
  of partial attention outputs with their fp32 softmax statistics.

Every shape is first compared with a Torch reference, then timed by the shared
CUDA-graph replay (``_graph.py``), slowest rank, as the ``mnnvl_lamport`` rows are.
"""

from __future__ import annotations

from functools import partial

from profiling.runners.comm._batch import all_error, run_comm_batch
from profiling.runners.comm._graph import graph_time_ms
from profiling.runners.comm._launcher import TorchMpLauncher
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult

# The FlashInfer release whose sources these legs were read against.
FLASHINFER_VERSION = "0.7.6.post1"
_LAUNCH_BACKEND = "cpu:gloo,cuda:nccl"
_MIXED_COMM_GROUP_SIZES = (2, 4, 8)
# Two adjacent bf16 -0.0: MixedComm's "not arrived yet" word. The kernel sends +0.0 instead.
_NEGATIVE_ZERO_PAIR = -0x7FFF8000


def profile_row_all_gather_multicast_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    return _run(kwargs_list, "gather", "FUSED_OPT_WAITS_MC")


def profile_row_all_gather_unicast_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    return _run(kwargs_list, "gather", "FUSED_OPT_WAITS_UC")


def profile_reduce_scatter_multicast_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    return _run(kwargs_list, "reduce_scatter", "FUSED_OPT_WAITS_MC")


def profile_reduce_scatter_unicast_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    return _run(kwargs_list, "reduce_scatter", "FUSED_OPT_WAITS_UC")


def profile_partial_output_all_to_all_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    return _run(kwargs_list, "all_to_all", None)


def _run(kwargs_list: list[dict], leg: str, mode: str | None) -> list[RunnerResult]:
    if not kwargs_list:
        return []
    for spec in kwargs_list:
        error = spec_error(spec, leg)
        if error:
            return all_error(len(kwargs_list), error)
    launcher = TorchMpLauncher(int(kwargs_list[0]["num_gpus"]), backend=_LAUNCH_BACKEND)
    body = _all_to_all_per_rank
    if leg != "all_to_all":
        body = partial(_mixed_comm_per_rank, leg=leg, mode=mode)
    return run_comm_batch(launcher, body, kwargs_list)


def spec_error(spec: dict, leg: str) -> str | None:
    """Why FlashInfer's kernel cannot run ``spec``, or None."""
    num_gpus = int(spec["num_gpus"])
    if spec["fabric"] != "nvlink":
        return "direct writes need NVLink-mapped memory: fabric must be nvlink"
    if leg == "all_to_all":
        if num_gpus < 2 or int(spec["blocks_per_peer"]) < 1:
            return f"the all-to-all needs at least 2 ranks and 1 block per peer, got {spec}"
        if str(spec["value_dtype"]) != "bf16":
            return "the partial-output all-to-all is measured for bf16 values only"
        if int(spec["value_elements"]) < 1 or int(spec["value_elements"]) % 8:
            return "value_elements must be a multiple of 8 (16-byte packets)"
        if int(spec["stats_elements"]) < 2 or int(spec["stats_elements"]) % 2:
            return "stats_elements must be even and at least 2"
        return None
    tokens = [int(t) for t in spec["per_rank_tokens"]]
    if num_gpus not in _MIXED_COMM_GROUP_SIZES or len(tokens) != num_gpus:
        return f"MixedComm runs 2, 4 or 8 ranks of one node with one count each, got {spec}"
    if len(set(tokens)) != 1 or tokens[0] < 1:
        return f"MixedComm exchanges equal, non-empty shards only, got {tokens}"
    if str(spec["dtype"]) != "bf16":
        return "the MixedComm exchange is measured for bf16 rows only"
    if int(spec["hidden_size"]) % 8:
        return "hidden_size must be a multiple of 8 (16-byte packets)"
    return None


def _flashinfer():
    try:
        import flashinfer
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"torch and flashinfer are required: {exc}") from exc
    if flashinfer.__version__ != FLASHINFER_VERSION:
        raise ProfilerNotImplemented(
            f"these legs are written for FlashInfer {FLASHINFER_VERSION}, "
            f"the image has {flashinfer.__version__}"
        )
    return torch


def _metrics(time_ms: float, bytes_one_way: int) -> dict:
    """Every rank sends and receives the same bytes, so algbw equals busbw."""
    gbps = bytes_one_way / (time_ms / 1e3) / 1e9
    return {"time_ms": time_ms, "algbw_gbps": gbps, "busbw_gbps": gbps}


def _expect_same_words(torch, name: str, got, want) -> None:
    """Bit-for-bit: float equality would accept -0.0 for +0.0."""
    got, want = got.contiguous().view(torch.int32), want.contiguous().view(torch.int32)
    if not torch.equal(got, want):
        differing = int((got != want).sum())
        raise KernelLaunchFailed(f"{name}: {differing} of {want.numel()} words differ from Torch")


# ---------------------------------------------------------------- all-gather, reduce-scatter
def _mixed_comm_per_rank(*, rank, world_size, specs, warmup, rep, leg, mode) -> list[dict] | None:
    torch = _flashinfer()
    from flashinfer.comm.mixed_comm import MixedCommHandler, MixedCommMode

    handler = MixedCommHandler(
        world_rank=rank, world_size=world_size, local_rank=rank, local_size=world_size,
        inter_rank=0, inter_size=1, local_tp_size=1, local_dp_size=world_size,
        inter_tp_size=1, inter_dp_size=1, dtype=torch.bfloat16,
        device=torch.device("cuda", torch.cuda.current_device()), use_autotune=False,
    )  # fmt: skip
    time_leg = {"gather": _time_gather, "reduce_scatter": _time_reduce_scatter}[leg]
    results = []
    for spec in specs:
        shape = int(spec["per_rank_tokens"][0]), int(spec["hidden_size"])
        results.append(time_leg(torch, handler, MixedCommMode[mode], *shape, rank, world_size))
        torch.cuda.empty_cache()
    # Unmapping peers' memory is collective, so it cannot wait for the process group's teardown.
    handler.shutdown()
    return results if rank == 0 else None


def _rows(torch, rank: int, rows: int, hidden: int):
    g = torch.Generator(device="cuda").manual_seed(5000 + rank)
    x = torch.randn((rows, hidden), generator=g, device="cuda").to(torch.bfloat16)
    x.view(torch.int32)[-1, -1] = _NEGATIVE_ZERO_PAIR
    return x


def _time_gather(torch, handler, mode, rows, hidden, rank, world) -> dict:
    from flashinfer.comm.mixed_comm import MixedCommOp, run_mixed_comm

    x = _rows(torch, rank, rows, hidden)
    out = torch.empty((rows * world, hidden), dtype=torch.bfloat16, device="cuda")

    def call() -> None:
        run_mixed_comm(MixedCommOp.ALLGATHER, handler, x, out, mode=mode)

    call()
    torch.cuda.synchronize()
    want = torch.cat([_rows(torch, r, rows, hidden) for r in range(world)])
    words = want.view(torch.int32)
    words[words == _NEGATIVE_ZERO_PAIR] = 0
    _expect_same_words(torch, "all-gather", out, want)
    time_ms = graph_time_ms(torch, call, rows * world * hidden * 2)
    _expect_same_words(torch, "all-gather after replay", out, want)
    return _metrics(time_ms, (world - 1) * rows * hidden * 2)


def _short_integers(torch, rank: int, rows: int, hidden: int):
    """Integers whose sum over 8 ranks is itself a bf16 number, so no rounding rule matters."""
    g = torch.Generator(device="cuda").manual_seed(8000 + rank)
    return torch.randint(-16, 17, (rows, hidden), generator=g, device="cuda").to(torch.bfloat16)


def _exactly_summable(torch, rank: int, rows: int, hidden: int):
    """bf16 values whose fp32 sum over 8 ranks is exact, so it does not depend on the order.

    8-bit significands with exponents over 12 binades: at most 8 + 12 + 3 = 23 bits.
    """
    g = torch.Generator(device="cuda").manual_seed(6000 + rank)
    significand = torch.randint(128, 256, (rows, hidden), generator=g, device="cuda").float()
    exponent = torch.randint(-13, -1, (rows, hidden), generator=g, device="cuda").float()
    sign = torch.randint(0, 2, (rows, hidden), generator=g, device="cuda").float() * 2 - 1
    return (sign * significand * torch.exp2(exponent)).to(torch.bfloat16)


def _bf16_steps(torch, got, want) -> int:
    """The largest distance between two bf16 tensors, counted in representable values."""

    def order(t):
        bits = t.contiguous().view(torch.int16).int()
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    return int((order(got) - order(want)).abs().max())


def _time_reduce_scatter(torch, handler, mode, rows, hidden, rank, world) -> dict:
    from flashinfer.comm.mixed_comm import MixedCommOp, run_mixed_comm

    x = torch.empty((rows * world, hidden), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")

    def call() -> None:
        run_mixed_comm(MixedCommOp.REDUCESCATTER, handler, x, out, mode=mode)

    def check(inputs, allowed_steps: int) -> None:
        total = torch.zeros((rows, hidden), dtype=torch.float32, device="cuda")
        for r in range(world):
            total += inputs(torch, r, rows * world, hidden)[rank * rows : (rank + 1) * rows]
        steps = _bf16_steps(torch, out, total.to(torch.bfloat16))
        if steps > allowed_steps:
            raise KernelLaunchFailed(f"reduce-scatter is {steps} bf16 steps from the fp32 sum")

    # The NVLink reduction does not always round to the nearest bf16 value: one step is allowed.
    rounding_steps = 1 if mode.name.endswith("_MC") else 0
    for inputs, allowed_steps in ((_short_integers, 0), (_exactly_summable, rounding_steps)):
        x.copy_(inputs(torch, rank, rows * world, hidden))
        call()
        torch.cuda.synchronize()
        check(inputs, allowed_steps)
    time_ms = graph_time_ms(torch, call, rows * world * hidden * 2)
    check(_exactly_summable, rounding_steps)
    return _metrics(time_ms, (world - 1) * rows * hidden * 2)


# ------------------------------------------------------- partial outputs with softmax statistics
def _all_to_all_per_rank(*, rank, world_size, specs, warmup, rep) -> list[dict] | None:
    import gc

    torch = _flashinfer()
    import torch.distributed as dist
    from flashinfer.comm import dcp_alltoall
    from flashinfer.comm.comm_backend import TorchDistBackend
    from flashinfer.comm.mapping import Mapping
    from flashinfer.comm.mnnvl import MnnvlConfig

    # MNNVL exchanges its handles as Python objects, which must not ride on NCCL.
    group = dist.new_group(backend="gloo")
    workspace = dcp_alltoall.decode_cp_a2a_allocate_mnnvl_workspace(
        Mapping(world_size, rank, world_size, cp_size=world_size),
        mnnvl_config=MnnvlConfig(comm_backend=TorchDistBackend(group)),
    )
    dcp_alltoall.decode_cp_a2a_init_workspace(workspace, rank, world_size)
    dist.barrier()
    results = []
    for spec in specs:
        results.append(_time_all_to_all(torch, dcp_alltoall, workspace, spec, rank, world_size))
        torch.cuda.empty_cache()
    # Unmapping the workspace is collective, so drop it while the group is alive.
    dist.barrier()
    del workspace
    dcp_alltoall._workspace_keepalive.clear()
    gc.collect()
    dist.barrier()
    return results if rank == 0 else None


def _partial_outputs(torch, rank: int, blocks: int, world: int, values: int, stats: int):
    g = torch.Generator(device="cuda").manual_seed(7000 + rank)
    return (
        torch.randn((blocks, world, values), generator=g, device="cuda").to(torch.bfloat16),
        torch.randn((blocks, world, stats), generator=g, device="cuda"),
    )


def _time_all_to_all(torch, dcp_alltoall, workspace, spec, rank, world) -> dict:
    blocks, values, stats = (
        int(spec[name]) for name in ("blocks_per_peer", "value_elements", "stats_elements")
    )
    sent = _partial_outputs(torch, rank, blocks, world, values, stats)
    received = tuple(torch.empty_like(t) for t in sent)

    def call() -> None:
        # Without PDL, as the other exchange rows: a launch starts after the previous one ends.
        dcp_alltoall.decode_cp_a2a_alltoall(
            *sent, workspace, rank, world, enable_pdl=False, out=received
        )

    call()
    torch.cuda.synchronize()
    want = tuple(torch.empty_like(t) for t in sent)
    for peer in range(world):
        for mine, theirs in zip(want, _partial_outputs(torch, peer, blocks, world, values, stats)):
            mine[:, peer] = theirs[:, rank]
    for name, got, ref in zip(("values", "stats"), received, want):
        _expect_same_words(torch, f"all-to-all {name}", got, ref)
    block_bytes = 2 * values + 4 * stats
    time_ms = graph_time_ms(torch, call, blocks * world * block_bytes)
    for name, got, ref in zip(("values", "stats"), received, want):
        _expect_same_words(torch, f"all-to-all {name} after replay", got, ref)
    return _metrics(time_ms, (world - 1) * blocks * block_bytes)
