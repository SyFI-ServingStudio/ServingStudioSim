"""DeepGEMM ``fp8_fp4_mega_moe`` runner for non-gated ReLU² + post-expert RMSNorm.

Kind: ``mega_moe_relu2_postnorm``, backend: ``deepgemm_sm100``.

Mirrors vLLM's ``DeepGemmMegaMoEExperts`` call with ``activation="relu2"``,
``post_expert_norm_scales`` / ``post_expert_norm_eps=1e-12``, and replicated
BF16 shared experts (``shared_dtype=torch.bfloat16``, ``x_bf16``):
- Routed experts: MXFP8 activations x MXFP4 weights, non-gated L1 of shape
  ``[E_local, I, H]`` (no gate/up interleaving) and L2 ``[E_local, H, I]``;
- Post-expert norm: FP32 ``[E_local + (1 if num_shared else 0), H]`` scales
  applied via RMSNorm (``eps=1e-12``) before routing-weighted combine;
- Shared expert: BF16 non-gated ``relu2`` L1 ``[S_I, H]`` and L2 ``[H, S_I]``
  reading unquantized BF16 ``x_bf16``, fused into the same launch.

The rank group is spawned once per chunk. Specs with the same geometry share
one symmetric buffer and one set of weights; the buffer capacity
(``num_max_tokens_per_rank``) is the largest token count of the group unless a
caller pins it.

Timing matches ``mega_moe_deepgemm.py``: each timed launch follows a GPU sleep
and a one-element NCCL all-reduce so all ranks launch together; every rank
records its own CUPTI kernel duration per launch, and the row keeps the median
over launches of the per-launch maximum across ranks.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from profiling.db.args import DType
from profiling.profilers.board import wait_for_full_clock
from profiling.runners.comm._batch import all_error
from profiling.runners.comm._launcher import TorchMpLauncher
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics, RunnerResult

KERNEL_NAME = "mega_moe"
MMA_TYPE = "fp8xfp4"
ACTIVATION = "relu2"
POST_EXPERT_NORM_EPS = 1e-12
_WARMUP = 3
_ITERS = 20
# GPU-side sleep before each timed launch (~5 ms on B200): longer than the host
# needs to queue the all-reduce and the kernel behind it.
_SLEEP_CYCLES = 10_000_000
# Tokens per rank for the one correctness check per geometry.
_CHECK_TOKENS = 256
# calc_diff (1 - cosine-like similarity) bound between kernel and Torch reference.
_CHECK_MAX_DIFF = 5e-3
_SEED = 20261201


def profile_mega_moe_relu2_postnorm_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    return run_batch(kwargs_list)


def run_batch(kwargs_list: list[dict], capacities: list[int] | None = None) -> list[RunnerResult]:
    """Profile every spec in one rank group. ``capacities`` pins each spec's
    symmetric-buffer capacity (diagnostics only); by default a geometry group
    uses its largest token count."""
    if not kwargs_list:
        return []
    try:
        for spec in kwargs_list:
            _validate(**spec)
        ep_sizes = {int(spec["ep_size"]) for spec in kwargs_list}
        if len(ep_sizes) != 1:
            raise ProfilerNotImplemented("all batch specs must use the same ep_size")
        if capacities is not None and len(capacities) != len(kwargs_list):
            raise ValueError("capacities must match kwargs_list")
    except Exception as exc:  # noqa: BLE001 - one bad spec fails the lockstep group
        return all_error(len(kwargs_list), str(exc))
    try:
        payloads = TorchMpLauncher(ep_sizes.pop()).run(
            _per_rank_batch, specs=kwargs_list, capacities=capacities
        )
    except Exception as exc:  # noqa: BLE001 - the rank group tore down; fail the chunk
        return all_error(len(kwargs_list), str(exc))
    if payloads is None or len(payloads) != len(kwargs_list):
        return all_error(len(kwargs_list), "mega_moe_relu2_postnorm rank group returned no payloads")
    return [
        RunnerResult(
            metrics=ComputeMetrics(
                time_ms=p["time_ms"],
                tflops=p["tflops"],
                memory_bandwidth_gbps=p["memory_bandwidth_gbps"],
                energy_j=p["energy_j"],
            )
        )
        for p in payloads
    ]


def _validate(
    ep_size: int,
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    shared_intermediate_size: int,
    num_experts: int,
    num_shared_experts: int,
    top_k: int,
    activation_dtype: DType | str,
    weight_dtype: DType | str,
    shared_weight_dtype: DType | str,
    per_slot_rows: list[int] | tuple[int, ...],
) -> None:
    if DType.from_value(activation_dtype) is not DType.MXFP8_E4M3:
        raise ProfilerNotImplemented(
            "deepgemm_sm100 mega_moe_relu2_postnorm needs activation_dtype=mxfp8_e4m3"
        )
    if DType.from_value(weight_dtype) is not DType.MXFP4_E2M1:
        raise ProfilerNotImplemented(
            "deepgemm_sm100 mega_moe_relu2_postnorm needs weight_dtype=mxfp4_e2m1"
        )
    if DType.from_value(shared_weight_dtype) is not DType.BF16:
        raise ProfilerNotImplemented(
            "deepgemm_sm100 mega_moe_relu2_postnorm needs shared_weight_dtype=bf16"
        )
    if ep_size < 1:
        raise ValueError(f"mega_moe_relu2_postnorm needs ep_size >= 1, got {ep_size}")
    if num_tokens < 1:
        raise ValueError("num_tokens must be positive")
    if num_experts % ep_size:
        raise ValueError(f"num_experts={num_experts} must divide by ep_size={ep_size}")
    # DeepGEMM SymmBuffer and SF layouts require hidden and intermediate multiples of 128.
    if hidden_size <= 0 or intermediate_size <= 0 or hidden_size % 128 or intermediate_size % 128:
        raise ValueError("hidden_size and intermediate_size must be positive multiples of 128")
    if num_shared_experts < 0 or not 1 <= top_k <= num_experts:
        raise ValueError("bad num_shared_experts or top_k")
    if num_shared_experts == 0:
        if shared_intermediate_size != 0:
            raise ValueError(
                "shared_intermediate_size must be 0 when num_shared_experts == 0"
            )
    else:
        if shared_intermediate_size <= 0:
            raise ValueError(
                "shared_intermediate_size must be positive when num_shared_experts > 0"
            )
        total_shared_inter = shared_intermediate_size * num_shared_experts
        if total_shared_inter % intermediate_size != 0:
            raise ValueError(
                f"total shared intermediate size ({total_shared_inter}) must be a multiple of "
                f"intermediate_size ({intermediate_size})"
            )
    rows = [int(r) for r in per_slot_rows]
    if len(rows) != num_experts:
        raise ValueError(f"per_slot_rows has {len(rows)} entries, num_experts={num_experts}")
    group_tokens = ep_size * num_tokens
    if min(rows) < 0 or sum(rows) != group_tokens * top_k:
        raise ValueError("per_slot_rows must be non-negative and sum to ep_size*num_tokens*top_k")
    if max(rows) > group_tokens:
        raise ValueError("a slot cannot receive more rows than the group has tokens")


def slot_topk(per_slot_rows: list[int], ep_size: int, num_tokens: int, top_k: int) -> Any:
    """``[ep_size, num_tokens, top_k]`` distinct slot ids whose histogram is
    exactly ``per_slot_rows``.

    Each slot covers at most ``N = ep_size * num_tokens`` consecutive pairs in
    column-major order, so no token receives the same slot twice. Both slot
    order and token order are shuffled with a fixed seed so each slot receives
    scattered tokens from all source ranks.
    """
    import numpy as np

    rng = np.random.default_rng(_SEED)
    n = ep_size * num_tokens
    order = rng.permutation(len(per_slot_rows))
    flat = np.repeat(order.astype(np.int64), np.asarray(per_slot_rows, dtype=np.int64)[order])
    pairs = flat.reshape(top_k, n).T[rng.permutation(n)]  # [group token, k]
    return pairs.reshape(ep_size, num_tokens, top_k)


def _import_deep_gemm() -> Any:
    """Resolve vLLM's vendored DeepGEMM (or pip-installed ``deep_gemm``)."""
    try:
        from vllm.utils.deep_gemm import _import_deep_gemm as vllm_import_dg

        dg = vllm_import_dg()
        if dg is not None:
            return dg
    except ImportError:
        pass
    try:
        import deep_gemm

        return deep_gemm
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "deep_gemm (or vendored vllm.third_party.deep_gemm) is required"
        ) from exc


def _geometry(spec: dict) -> tuple:
    return (
        int(spec["hidden_size"]),
        int(spec["intermediate_size"]),
        int(spec["shared_intermediate_size"]),
        int(spec["num_experts"]),
        int(spec["num_shared_experts"]),
        int(spec["top_k"]),
    )


def _per_rank_batch(
    *, rank: int, world_size: int, specs: list[dict], capacities: list[int] | None
) -> list[dict] | None:
    import torch

    groups: OrderedDict[tuple, list[int]] = OrderedDict()
    for index, spec in enumerate(specs):
        groups.setdefault(_geometry(spec), []).append(index)

    payloads: list[dict | None] = [None] * len(specs)
    for geometry, indices in groups.items():
        if capacities is None:
            buckets = {max(int(specs[i]["num_tokens"]) for i in indices): indices}
        else:
            buckets: dict[int, list[int]] = {}
            for i in indices:
                buckets.setdefault(int(capacities[i]), []).append(i)
        layer = _Layer(rank, world_size, *geometry)
        try:
            layer.check(min(_CHECK_TOKENS, min(int(specs[i]["num_tokens"]) for i in indices)))
            for capacity, members in buckets.items():
                layer.allocate(capacity)
                for i in members:
                    payloads[i] = layer.measure(
                        int(specs[i]["num_tokens"]), specs[i]["per_slot_rows"]
                    )
        finally:
            layer.destroy()
        torch.cuda.empty_cache()
    return payloads if rank == 0 else None


class _Layer:
    """One rank's weights and symmetric buffer for one MoE geometry."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        hidden: int,
        intermediate: int,
        shared_intermediate: int,
        num_experts: int,
        num_shared: int,
        top_k: int,
    ) -> None:
        import torch

        self.torch = torch
        self.dg = _import_deep_gemm()
        self.rank = rank
        self.world_size = world_size
        self.hidden = hidden
        self.intermediate = intermediate
        self.shared_intermediate = shared_intermediate
        self.num_experts = num_experts
        self.num_shared = num_shared
        self.top_k = top_k
        self.local_experts = num_experts // world_size
        self.total_shared_inter = shared_intermediate * num_shared
        self.dg_num_shared_experts = (
            self.total_shared_inter // intermediate if num_shared else 0
        )
        self.buffer = None
        torch.manual_seed(_SEED + rank)
        self._make_weights()

    # ---- weights -------------------------------------------------------
    def _make_weights(self) -> None:
        torch = self.torch
        dg = self.dg
        per_token_cast_to_fp4 = dg.utils.per_token_cast_to_fp4
        hidden, inter, local = self.hidden, self.intermediate, self.local_experts

        def fp4_stack(n: int, k: int) -> tuple[Any, Any, Any]:
            w = torch.empty((local, n, k // 2), device="cuda", dtype=torch.int8)
            sf = torch.empty((local, n, k // 32), device="cuda", dtype=torch.float)
            for e in range(local):
                bf16 = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / k**0.5
                w[e], sf[e] = per_token_cast_to_fp4(bf16, use_ue8m0=True, gran_k=32)
            packed_sf = dg.transform_sf_into_required_layout(sf, n, k, (1, 32), local)
            return w, sf, packed_sf

        # Non-gated relu2: L1 has `inter` rows (not `2 * inter`).
        l1, l1_sf, l1_packed = fp4_stack(inter, hidden)
        l2, l2_sf, l2_packed = fp4_stack(hidden, inter)
        self._raw_routed = (l1, l1_sf, l2, l2_sf)
        self.l1, self.l2 = dg.transform_weights_for_mega_moe(
            (l1, l1_packed), (l2, l2_packed), activation=ACTIVATION
        )

        # Per-expert FP32 post-norm scales, plus one trailing row for the fused shared expert.
        norm_rows = local + (1 if self.num_shared else 0)
        self.post_expert_norm_scales = (
            0.5 + torch.rand((norm_rows, hidden), device="cuda", dtype=torch.float32)
        ).contiguous()

        self.shared_kwargs: dict[str, Any] = {}
        self._raw_shared = None
        if self.num_shared:
            s_inter = self.total_shared_inter
            s1 = (
                torch.randn((s_inter, hidden), device="cuda", dtype=torch.bfloat16)
                / hidden**0.5
            ).contiguous()
            s2 = (
                torch.randn((hidden, s_inter), device="cuda", dtype=torch.bfloat16)
                / s_inter**0.5
            ).contiguous()
            self._raw_shared = (s1, s2)
            self.shared_kwargs = {"shared_l1_weights": s1, "shared_l2_weights": s2}

        self.recv_stats = torch.zeros((local,), device="cuda", dtype=torch.int)

    # ---- buffer and inputs ---------------------------------------------
    def allocate(self, capacity: int) -> None:
        import torch.distributed as dist

        self._free_buffer()
        buf_kwargs = {"shared_dtype": self.torch.bfloat16} if self.num_shared else {}
        self.buffer = self.dg.get_symm_buffer_for_mega_moe(
            dist.group.WORLD,
            self.num_experts,
            capacity,
            self.top_k,
            self.hidden,
            self.intermediate,
            num_shared_experts=self.dg_num_shared_experts,
            mma_type=MMA_TYPE,
            activation=ACTIVATION,
            with_post_expert_norm=True,
            **buf_kwargs,
        )
        if hasattr(self.dg, "destroy_localizer"):
            self.dg.destroy_localizer()

    def _inputs(self, num_tokens: int, per_slot_rows: Any = None) -> dict[str, Any]:
        torch = self.torch
        generator = torch.Generator(device="cuda").manual_seed(_SEED * 7 + self.rank)
        x_bf16 = torch.randn(
            (num_tokens, self.hidden), device="cuda", dtype=torch.bfloat16, generator=generator
        ).contiguous()
        x_fp8, x_sf = _cast_fp8(self.dg, x_bf16)
        if per_slot_rows is None:
            topk_idx = (
                torch.rand((num_tokens, self.num_experts), device="cuda", generator=generator)
                .topk(self.top_k, dim=1)
                .indices
            )
        else:
            ids = slot_topk(
                [int(r) for r in per_slot_rows], self.world_size, num_tokens, self.top_k
            )[self.rank]
            topk_idx = torch.from_numpy(ids.copy()).to(device="cuda", dtype=torch.int64)
        topk_weights = torch.rand(
            (num_tokens, self.top_k), device="cuda", dtype=torch.float, generator=generator
        )
        return {
            "x_bf16": x_bf16,
            "x_fp8": x_fp8,
            "x_sf": x_sf,
            "topk_idx": topk_idx,
            "topk_weights": topk_weights,
        }

    def _write_inputs(self, inputs: dict[str, Any], num_tokens: int) -> None:
        buffer = self.buffer
        buffer.x[:num_tokens].copy_(inputs["x_fp8"])
        buffer.x_sf[:num_tokens].copy_(inputs["x_sf"])
        buffer.topk_idx[:num_tokens].copy_(inputs["topk_idx"])
        buffer.topk_weights[:num_tokens].copy_(inputs["topk_weights"])

    def _block_m(self, num_tokens: int) -> int:
        return self.dg.get_block_m_for_mega_moe(
            self.world_size,
            self.num_experts,
            self.buffer.num_max_tokens_per_rank,
            num_tokens,
            self.top_k,
            MMA_TYPE,
        )

    def _call(self, y: Any, x_bf16: Any) -> None:
        extra_kwargs = {"x_bf16": x_bf16} if self.num_shared else {}
        self.dg.fp8_fp4_mega_moe(
            y,
            self.l1,
            self.l2,
            self.buffer,
            **self.shared_kwargs,
            **extra_kwargs,
            cumulative_local_expert_recv_stats=self.recv_stats,
            activation=ACTIVATION,
            activation_clamp=None,
            fast_math=True,
            post_expert_norm_scales=self.post_expert_norm_scales,
            post_expert_norm_eps=POST_EXPERT_NORM_EPS,
        )

    # ---- correctness ---------------------------------------------------
    def check(self, num_tokens: int) -> None:
        """Compare one call against the Torch reference (outside any timing)."""
        import torch.distributed as dist

        from profiling.runners.moe import mega_moe_relu2_postnorm_reference as ref

        torch = self.torch
        dg = self.dg
        calc_diff = dg.testing.calc_diff
        cast_back_from_fp4 = dg.utils.cast_back_from_fp4
        cast_back_from_fp8 = dg.utils.cast_back_from_fp8

        self.allocate(num_tokens)
        inputs = self._inputs(num_tokens)
        self._write_inputs(inputs, num_tokens)
        y = torch.empty((num_tokens, self.hidden), device="cuda", dtype=torch.bfloat16)
        self._call(y, inputs["x_bf16"])
        torch.cuda.synchronize()

        def gather(t: Any) -> Any:
            parts = [torch.empty_like(t) for _ in range(self.world_size)]
            dist.all_gather(parts, t.contiguous())
            return torch.cat(parts)

        x = cast_back_from_fp8(inputs["x_fp8"], inputs["x_sf"], gran_k=32, use_packed_ue8m0=True)
        all_x = gather(x)
        all_idx = gather(inputs["topk_idx"])
        all_w = gather(inputs["topk_weights"])
        l1, l1_sf, l2, l2_sf = self._raw_routed

        def dequant(w: Any, sf: Any) -> Any:
            return torch.stack(
                [cast_back_from_fp4(w[e], sf[e], gran_k=32) for e in range(w.shape[0])]
            )

        partial = ref.expert_partial(
            torch,
            all_x,
            all_idx,
            all_w,
            dequant(l1, l1_sf),
            dequant(l2, l2_sf),
            self.post_expert_norm_scales[: self.local_experts],
            self.rank * self.local_experts,
            POST_EXPERT_NORM_EPS,
        )
        dist.all_reduce(partial)
        expected = partial[self.rank * num_tokens : (self.rank + 1) * num_tokens]
        if self._raw_shared is not None:
            s1, s2 = self._raw_shared
            expected = expected + ref.shared_experts(
                torch,
                inputs["x_bf16"],
                s1,
                s2,
                self.post_expert_norm_scales[self.local_experts],
                POST_EXPERT_NORM_EPS,
            )
        diff = float(calc_diff(y.float(), expected))
        diffs = [None] * self.world_size
        dist.all_gather_object(diffs, diff)
        if max(diffs) > _CHECK_MAX_DIFF:
            raise KernelLaunchFailed(
                f"mega_moe_relu2_postnorm differs from the Torch reference: calc_diff={diffs}"
            )
        self.check_diff = max(diffs)

    # ---- timing --------------------------------------------------------
    def measure(self, num_tokens: int, per_slot_rows: Any) -> dict:
        import torch.distributed as dist

        from profiling.profilers.cupti_kernel_profiler import (
            CuptiKernelProfiler,
            match_kernel_records,
        )
        from profiling.profilers.energy import energy_enabled

        torch = self.torch
        if num_tokens > self.buffer.num_max_tokens_per_rank:
            raise ValueError("num_tokens exceeds the symmetric buffer")
        block_m = self._block_m(num_tokens)
        inputs = self._inputs(num_tokens, per_slot_rows)
        y = torch.empty((num_tokens, self.hidden), device="cuda", dtype=torch.bfloat16)
        token = torch.zeros((1,), device="cuda")

        def launch() -> None:
            torch.cuda._sleep(_SLEEP_CYCLES)
            dist.all_reduce(token)
            self._call(y, inputs["x_bf16"])

        # The first call JIT-compiles the kernel for this tile config.
        for _ in range(_WARMUP):
            self._write_inputs(inputs, num_tokens)
            launch()
            torch.cuda.synchronize()
        wait_for_full_clock()
        dist.barrier()

        profiler = CuptiKernelProfiler(device=torch.device("cuda", torch.cuda.current_device()))
        per_launch_ms = []
        for _ in range(_ITERS):
            self._write_inputs(inputs, num_tokens)
            records = profiler.capture_once(launch, clear_l2_before_run=True)
            matched = match_kernel_records(
                records,
                kernel_name_contains=KERNEL_NAME,
                other_kernels_left_out="a delay and an all-reduce start the ranks together",
            )
            if len(matched) != 1:
                raise KernelLaunchFailed(
                    f"expected one mega_moe launch, got {len(matched)}"
                )
            per_launch_ms.append(matched[0].duration_ns / 1e6)

        local = torch.tensor(per_launch_ms, device="cuda", dtype=torch.float64)
        ranks = [torch.empty_like(local) for _ in range(self.world_size)]
        dist.all_gather(ranks, local)
        table = torch.stack(ranks)  # [rank, launch]
        time_ms = float(table.max(dim=0).values.median())

        energy_j = (
            self._energy(time_ms, inputs, num_tokens, y) if energy_enabled() else 0.0
        )
        flops, nbytes = self._work(inputs["topk_idx"], num_tokens)
        return {
            "time_ms": time_ms,
            "tflops": flops / (time_ms * 1e-3) / 1e12,
            "memory_bandwidth_gbps": nbytes / (time_ms * 1e-3) / 1e9,
            "energy_j": energy_j,
            "rank_median_ms": [float(r.median()) for r in table],
            "launch_min_ms": float(table.min()),
            "launch_max_ms": float(table.max()),
            "block_m": block_m,
            "capacity": int(self.buffer.num_max_tokens_per_rank),
        }

    def _energy(self, time_ms: float, inputs: dict, num_tokens: int, y: Any) -> float:
        """Mean per-GPU energy of back-to-back calls; every rank runs the same count."""
        import torch.distributed as dist

        from profiling.profilers import nvml
        from profiling.profilers._duration import DEFAULT_MIN_DURATION_MS, iters_for_duration
        from profiling.profilers.energy import (
            _measure_total_energy_counter_once,
            _nvml_handle_for_cuda_device,
        )

        torch = self.torch
        iters = iters_for_duration(DEFAULT_MIN_DURATION_MS, time_ms)
        self._write_inputs(inputs, num_tokens)
        nvml.nvmlInit()
        handle = _nvml_handle_for_cuda_device(torch, torch.cuda.current_device())
        dist.barrier()
        attempt = _measure_total_energy_counter_once(
            torch, handle, lambda: self._call(y, inputs["x_bf16"]), iters
        )
        per_call = torch.tensor([attempt.energy_j / iters], device="cuda", dtype=torch.float64)
        dist.all_reduce(per_call)
        return float(per_call) / self.world_size

    def _work(self, topk_idx: Any, num_tokens: int) -> tuple[float, float]:
        """Rank-local FLOPs and HBM bytes for non-gated ReLU² routed + BF16 shared experts."""
        import torch.distributed as dist

        torch = self.torch
        counts = torch.bincount(topk_idx.flatten(), minlength=self.num_experts)
        dist.all_reduce(counts)
        local = counts[self.rank * self.local_experts : (self.rank + 1) * self.local_experts]
        recv = int(local.sum())
        touched = int((local > 0).sum())
        hidden, inter = self.hidden, self.intermediate
        shared_inter = self.total_shared_inter
        # Non-gated: 2 GEMMs (H->I, I->H) => 4 * H * I FLOPs per token.
        flops = 4.0 * hidden * (recv * inter + num_tokens * shared_inter)
        norm_vectors = touched + (1 if self.num_shared else 0)
        nbytes = (
            touched * 2 * hidden * inter * 0.5  # FP4 routed weights (L1 + L2)
            + norm_vectors * hidden * 4  # FP32 post-expert norm scales
            + recv * (hidden + 2 * inter + 2 * hidden)  # fp8 in, fp8 mid (w+r), bf16 out
            + (2 * hidden * shared_inter * 2 if self.num_shared else 0)  # BF16 shared weights
            + (
                num_tokens * (2 * hidden + 4 * shared_inter + 2 * hidden)
                if self.num_shared
                else 0
            )
        )
        return flops, float(nbytes)

    def _free_buffer(self) -> None:
        if self.buffer is not None:
            self.buffer.destroy()
            self.buffer = None

    def destroy(self) -> None:
        self._free_buffer()


def _cast_fp8(dg: Any, x: Any) -> tuple[Any, Any]:
    """MXFP8 rows with packed UE8M0 scales."""
    return dg.utils.per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
