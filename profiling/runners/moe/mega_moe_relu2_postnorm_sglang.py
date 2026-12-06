"""SGLang's DeepGEMM MegaMoE for Ergo (``--moe-a2a-backend megamoe``,
``SGLANG_ERGO_MEGAMOE_IMPL=deepgemm``).

Kind ``mega_moe_relu2_postnorm``, backend ``sglang_deepgemm``, run in SGLang's
environment (its ``sgl-deep-gemm`` build). Mirrors
``layers/moe/ergo_mega_moe.py``:

- the buffer is ``deep_gemm.mega.SymmBuffer(..., activation="relu2",
  gather_output=True)``: attention TP holds every token on every rank, each rank
  routes its ``ceil(T / tp)`` slice, and ``broadcast_y=True`` writes every rank's
  output rows to every rank (the kernel replaces the TP all-gather);
- no fused shared expert (SGLang runs the shared expert outside, TP-sharded), so
  the spec has ``num_shared_experts = 0``;
- ``post_expert_norm=True`` with the per-expert FP32 gains, ``recipe=(1, 1, 32)``,
  ``fast_math=True``.

``num_tokens`` is one launch's per-rank rows (SGLang launches once per
``SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK`` rows of the slice). Timing,
weights and routing reuse the vLLM runner (``mega_moe_relu2_postnorm.py``).
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.comm._batch import all_error
from profiling.runners.comm._launcher import TorchMpLauncher
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics, RunnerResult
from profiling.runners.moe import mega_moe_relu2_postnorm as base


def profile_mega_moe_relu2_postnorm_sglang_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    if not kwargs_list:
        return []
    try:
        for spec in kwargs_list:
            base._validate(**spec)
            if int(spec["num_shared_experts"]) != 0:
                raise ProfilerNotImplemented(
                    "sglang_deepgemm runs the shared expert outside MegaMoE: num_shared_experts=0"
                )
        ep_sizes = {int(spec["ep_size"]) for spec in kwargs_list}
        if len(ep_sizes) != 1:
            raise ProfilerNotImplemented("all batch specs must use the same ep_size")
    except Exception as exc:  # noqa: BLE001
        return all_error(len(kwargs_list), str(exc))
    try:
        payloads = TorchMpLauncher(ep_sizes.pop()).run(_per_rank_batch, specs=kwargs_list)
    except Exception as exc:  # noqa: BLE001
        return all_error(len(kwargs_list), str(exc))
    if payloads is None or len(payloads) != len(kwargs_list):
        return all_error(len(kwargs_list), "sglang mega_moe rank group returned no payloads")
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


class _SglangLayer(base._Layer):
    """SGLang's call: gather_output buffer, broadcast_y, post_expert_norm_weight."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self._y_full = None

    def _make_weights(self) -> None:
        super()._make_weights()

    def allocate(self, capacity: int) -> None:
        import torch.distributed as dist
        from deep_gemm.mega import SymmBuffer

        self._free_buffer()
        self.buffer = SymmBuffer(
            dist.group.WORLD,
            self.num_experts,
            capacity,
            self.top_k,
            self.hidden,
            self.intermediate,
            mma_type=base.MMA_TYPE,
            activation=base.ACTIVATION,
            gather_output=True,
        )

    def _call(self, y: Any, x_bf16: Any) -> None:
        # SGLang passes a leading slice of gathered_y that receives every rank's rows.
        n = y.shape[0]
        out = self.buffer.gathered_y[: self.world_size * n]
        self.dg.fp8_fp4_mega_moe(
            out,
            self.l1,
            self.l2,
            self.buffer,
            recipe=(1, 1, 32),
            activation=base.ACTIVATION,
            fast_math=True,
            post_expert_norm=True,
            post_expert_norm_weight=self.post_expert_norm_scales[: self.local_experts],
            post_expert_norm_eps=base.POST_EXPERT_NORM_EPS,
            broadcast_y=True,
        )
        y.copy_(out[self.rank * n : (self.rank + 1) * n]) if self._checking else None

    _checking = False

    def measure(self, num_tokens: int, per_slot_rows: Any) -> dict:
        try:
            return super().measure(num_tokens, per_slot_rows)
        except RuntimeError as exc:
            if "CUPTI" not in str(exc):
                raise
        return self._measure_events(num_tokens, per_slot_rows)

    def _measure_events(self, num_tokens: int, per_slot_rows: Any) -> dict:
        """CUDA-event timing when CUPTI cannot attach on this rank (seen on B300 in the
        SGLang image: CUPTI_ERROR_INVALID_DEVICE): the same launch protocol (GPU sleep,
        one-element all-reduce, then the kernel), events right around the kernel, median
        over launches of the slowest rank."""
        import torch
        import torch.distributed as dist

        torch_ = self.torch
        inputs = self._inputs(num_tokens, per_slot_rows)
        y = torch_.empty((num_tokens, self.hidden), device="cuda", dtype=torch_.bfloat16)
        token = torch_.zeros((1,), device="cuda")
        for _ in range(base._WARMUP):
            self._write_inputs(inputs, num_tokens)
            self._call(y, inputs["x_bf16"])
            torch_.cuda.synchronize()
        dist.barrier()
        times = []
        for _ in range(base._ITERS):
            self._write_inputs(inputs, num_tokens)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch_.cuda._sleep(base._SLEEP_CYCLES)
            dist.all_reduce(token)
            start.record()
            self._call(y, inputs["x_bf16"])
            end.record()
            torch_.cuda.synchronize()
            times.append(start.elapsed_time(end))
        local = torch_.tensor(times, device="cuda", dtype=torch_.float64)
        ranks = [torch_.empty_like(local) for _ in range(self.world_size)]
        dist.all_gather(ranks, local)
        table = torch_.stack(ranks)
        time_ms = float(table.max(dim=0).values.median())
        flops, nbytes = self._work(inputs["topk_idx"], num_tokens)
        return {
            "time_ms": time_ms,
            "tflops": flops / (time_ms * 1e-3) / 1e12,
            "memory_bandwidth_gbps": nbytes / (time_ms * 1e-3) / 1e9,
            "energy_j": 0.0,
            "timer": "cuda_events",
        }

    def check(self, num_tokens: int) -> None:
        self._checking = True
        try:
            super().check(num_tokens)
        finally:
            self._checking = False


def _per_rank_batch(*, rank: int, world_size: int, specs: list[dict]) -> list[dict] | None:
    import torch

    payloads: list[dict | None] = [None] * len(specs)
    groups: dict[tuple, list[int]] = {}
    for index, spec in enumerate(specs):
        groups.setdefault(base._geometry(spec), []).append(index)
    for geometry, indices in groups.items():
        layer = _SglangLayer(rank, world_size, *geometry)
        try:
            layer.check(min(base._CHECK_TOKENS, min(int(specs[i]["num_tokens"]) for i in indices)))
            layer.allocate(max(int(specs[i]["num_tokens"]) for i in indices))
            for i in indices:
                payloads[i] = layer.measure(int(specs[i]["num_tokens"]), specs[i]["per_slot_rows"])
        finally:
            layer.destroy()
        torch.cuda.empty_cache()
    return payloads if rank == 0 else None


__all__ = ["profile_mega_moe_relu2_postnorm_sglang_batch", "DType"]
