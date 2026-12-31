"""DeepGEMM ``nvfp4_mega_moe`` runner (kind ``mega_moe``, backend ``deepgemm_nvfp4_sm100``).

Mirrors vLLM's ``MEGA_MOE_NVFP4`` experts (vLLM 5629b26,
``model_executor/layers/fused_moe/deep_gemm_mega_moe.py`` ``forward``): the
routed experts are NVFP4 (E2M1 values, one E4M3 scale per 16, one FP32 global
scale per expert passed as ``l1_alpha`` / ``l2_alpha``), the dispatched tokens
are NVFP4 with one FP32 scale per token (``use_x_scales``), the shared expert is
bf16 and fused, SwiGLU clamp 10 (GLM-5.3's ``swiglu_limit``), ``fast_math``.
The tokens are staged by vLLM's own ``prepare_megamoe_nvfp4_inputs`` outside
the timed launch, and the weights go through DeepGEMM's
``transform_weights_for_mega_moe`` with MN-major scales as vLLM's Step5 NVFP4
MegaMoE prepares them (``models/step5/nvidia/mega_moe.py`` ``_prepare_nvfp4``).

Everything else -- the rank group, the per-rank token counts, the slot
histogram realized exactly, the barrier-aligned CUPTI timing -- is the
``deepgemm_sm100`` runner's (:mod:`mega_moe_deepgemm`).

Correctness follows vLLM's ``tests/kernels/moe/test_deep_gemm_mega_moe.py``
``test_deep_gemm_mega_moe_matches_reference`` NVFP4 case: per-token NVFP4
round trip of the input, the clamped SwiGLU in bf16, the routed L2 input
NVFP4-quantized unweighted with the global ``l2_activation_scale``, the bf16
expert output weighted, the bf16 shared expert added, ``calc_diff < 1e-3``.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult
from profiling.runners.moe import mega_moe_deepgemm as base

# GLM-5.3-Flash `swiglu_limit` (model/config/glm53_flash_nvfp4.json); vLLM's
# GLM MegaMoE passes it as the activation clamp.
ACTIVATION_CLAMP = 10.0
# vLLM test `_calc_diff(output, expected) < 1e-3`.
_CHECK_MAX_DIFF = 1e-3
# NVFP4 global scale per tensor: amax / (E2M1 max 6 x E4M3 max 448).
_NVFP4_RANGE = 6.0 * 448.0


def profile_mega_moe_nvfp4_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    return base.run_batch(kwargs_list, layer_cls=_Nvfp4Layer, validate=_validate)


def _validate(
    *,
    activation_dtype: DType | str,
    weight_dtype: DType | str,
    shared_dtype: DType | str | None = None,
    **spec: Any,
) -> None:
    if DType.from_value(activation_dtype) is not DType.NVFP4_E2M1:
        raise ProfilerNotImplemented(
            "deepgemm_nvfp4_sm100 mega_moe needs activation_dtype=nvfp4_e2m1"
        )
    if DType.from_value(weight_dtype) is not DType.NVFP4_E2M1:
        raise ProfilerNotImplemented("deepgemm_nvfp4_sm100 mega_moe needs weight_dtype=nvfp4_e2m1")
    if shared_dtype is None or DType.from_value(shared_dtype) is not DType.BF16:
        raise ProfilerNotImplemented(
            "deepgemm_nvfp4_sm100 mega_moe fuses a bf16 shared expert (shared_dtype=bf16)"
        )
    base.validate_geometry(**spec)


def profile_mega_moe_nvfp4_mxfp8_shared_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    return base.run_batch(
        kwargs_list, layer_cls=_Nvfp4Mxfp8SharedLayer, validate=_validate_mxfp8_shared
    )


def _validate_mxfp8_shared(
    *,
    activation_dtype: DType | str,
    weight_dtype: DType | str,
    shared_dtype: DType | str | None = None,
    **spec: Any,
) -> None:
    for name, value in (("activation_dtype", activation_dtype), ("weight_dtype", weight_dtype)):
        if DType.from_value(value) is not DType.NVFP4_E2M1:
            raise ProfilerNotImplemented(f"this mega_moe backend needs {name}=nvfp4_e2m1")
    # Absent means mxfp8_e4m3 (MegaMoeArgs.shared_dtype).
    if shared_dtype is not None and DType.from_value(shared_dtype) is not DType.MXFP8_E4M3:
        raise ProfilerNotImplemented("this mega_moe backend fuses an mxfp8_e4m3 shared expert")
    base.validate_geometry(**spec)


def l2_activation_scale(clamp: float) -> float:
    """Global scale of the routed L2 input: the clamped SwiGLU output is at most
    ``clamp * silu(clamp)`` in magnitude, mapped onto the NVFP4 range (vLLM
    calibrates it as the checkpoint's down-projection input scale)."""
    import math

    return clamp * clamp / (1.0 + math.exp(-clamp)) / _NVFP4_RANGE


def _deep_gemm() -> Any:
    from vllm.third_party import deep_gemm

    return deep_gemm


def _activate(torch: Any, h: Any, clamp: float) -> Any:
    """vLLM test ``_activate`` for plain SwiGLU with a clamp."""
    gate, up = h.bfloat16().float().chunk(2, dim=-1)
    gate, up = gate.clamp(max=clamp), up.clamp(-clamp, clamp)
    return gate * torch.sigmoid(gate) * up


class _Nvfp4Layer(base._Layer):
    """One rank's NVFP4 weights and ``NVFP4SymmBuffer`` for one MoE geometry."""

    clamp: float | None = ACTIVATION_CLAMP
    shared_bytes = 2  # per value of the shared expert's weights and activations

    def _make_weights(self) -> None:
        from vllm.third_party.deep_gemm.utils.nvfp4 import per_token_cast_to_nvfp4

        torch = self.torch
        dg = _deep_gemm()
        hidden, inter, local = self.hidden, self.intermediate, self.local_experts

        def nvfp4_stack(n: int, k: int) -> tuple[Any, Any, Any]:
            # randn / sqrt(k) keeps GEMM outputs O(1); one global scale per expert.
            w = torch.empty((local, n, k // 2), device="cuda", dtype=torch.int8)
            sf = torch.empty((local, n, k // 64), device="cuda", dtype=torch.int32)
            gs = torch.empty((local,), device="cuda", dtype=torch.float32)
            for e in range(local):
                bf16 = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / k**0.5
                gs[e] = bf16.float().abs().amax() / _NVFP4_RANGE
                q, s = per_token_cast_to_nvfp4(bf16, float(gs[e]))
                w[e], sf[e] = q.view(torch.int8), s
            return w, sf, gs

        l1, l1_sf, l1_gs = nvfp4_stack(2 * inter, hidden)
        l2, l2_sf, l2_gs = nvfp4_stack(hidden, inter)
        # Kept for the reference check only, in checkpoint ([gate; up]) order.
        self._raw_routed = (l1, l1_sf, l1_gs, l2, l2_sf, l2_gs)

        def mn_major(sf: Any) -> Any:
            return sf.transpose(-1, -2).contiguous().transpose(-1, -2)

        self.l1, self.l2 = dg.transform_weights_for_mega_moe(
            (l1, mn_major(l1_sf)), (l2, mn_major(l2_sf))
        )
        self.l1_alpha = l1_gs
        self.l2_global_scale = l2_gs
        self.l2_scale = l2_activation_scale(ACTIVATION_CLAMP)
        self.l2_alpha = torch.empty_like(l2_gs)
        self.shared_kwargs: dict[str, Any] = {}
        self._raw_shared = None
        if self.num_shared:
            shared_inter = inter * self.num_shared
            s1 = (
                torch.randn((2 * shared_inter, hidden), device="cuda", dtype=torch.bfloat16)
                / hidden**0.5
            )
            s2 = (
                torch.randn((hidden, shared_inter), device="cuda", dtype=torch.bfloat16)
                / shared_inter**0.5
            )
            t1, t2 = dg.transform_weights_for_mega_moe(*self._shared_weights(s1, s2))
            self.shared_kwargs = {"shared_l1_weights": t1, "shared_l2_weights": t2}

    def _shared_weights(self, s1: Any, s2: Any) -> tuple[Any, Any]:
        """The shared expert's weights as the kernel takes them, kept for the check."""
        self._raw_shared = (s1, s2)
        return s1, s2

    def _shared_dtype(self) -> Any:
        return self.torch.bfloat16

    def _shared_reference(self, hidden_states: Any) -> Any:
        torch = self.torch
        s1, s2 = self._raw_shared
        a = _activate(torch, hidden_states.bfloat16().float() @ s1.float().t(), self._clamp())
        return (a.bfloat16().float() @ s2.float().t()).bfloat16().float()

    def _clamp(self) -> float:
        return float("inf") if self.clamp is None else self.clamp

    def _shared_scales(self, block_m: int) -> dict[str, Any]:
        """Extra staging arguments of a shared expert whose input has block scales."""
        return {}

    def _launch_kwargs(self) -> dict[str, Any]:
        return {}

    def allocate(self, capacity: int) -> None:
        import torch.distributed as dist

        self._free_buffer()
        self.buffer = _deep_gemm().NVFP4SymmBuffer(
            dist.group.WORLD,
            self.num_experts,
            capacity,
            self.top_k,
            self.hidden,
            self.intermediate,
            num_shared_experts=self.num_shared,
            shared_dtype=self._shared_dtype(),
        )

    def _inputs(
        self,
        num_tokens: int,
        rank_tokens: list[int] | None = None,
        per_slot_rows: Any = None,
    ) -> dict[str, Any]:
        return self._routing(num_tokens, rank_tokens, per_slot_rows)

    def _write_inputs(self, inputs: dict[str, Any], num_tokens: int, block_m: int) -> None:
        from vllm.model_executor.layers.fused_moe.prepare_megamoe import (
            prepare_megamoe_nvfp4_inputs,
        )

        buffer = self.buffer
        n = num_tokens
        prepare_megamoe_nvfp4_inputs(
            inputs["x"],
            inputs["topk_weights"],
            inputs["topk_idx"],
            buffer.x[:n],
            buffer.x_sf[:n],
            buffer.x_scales[:n],
            buffer.topk_idx[:n],
            buffer.topk_weights[:n],
            is_padding=inputs["padding"],
            shared_x=buffer.shared_l1_acts[:n] if self.num_shared else None,
            w2_global_scale=self.l2_global_scale,
            l2_alpha=self.l2_alpha,
            l2_activation_scale=self.l2_scale,
            **self._shared_scales(block_m),
        )

    def _block_m(self, num_tokens: int) -> int:
        return _deep_gemm().get_block_m_for_nvfp4_mega_moe(
            self.world_size,
            self.num_experts,
            self.buffer.num_max_tokens_per_rank,
            num_tokens,
            self.top_k,
        )

    def _call(self, y: Any) -> None:
        _deep_gemm().nvfp4_mega_moe(
            y,
            self.l1,
            self.l2,
            self.buffer,
            **self.shared_kwargs,
            activation_clamp=self.clamp,
            fast_math=True,
            l1_alpha=self.l1_alpha,
            l2_alpha=self.l2_alpha,
            l2_activation_scale=self.l2_scale,
            use_x_scales=True,
            **self._launch_kwargs(),
        )

    # ---- correctness ---------------------------------------------------
    def check(self, num_tokens: int) -> None:
        """Compare one call against vLLM's NVFP4 MegaMoE reference (outside timing)."""
        import torch.distributed as dist
        from vllm.third_party.deep_gemm.utils.nvfp4 import (
            cast_back_from_nvfp4,
            per_token_cast_to_nvfp4,
        )

        torch = self.torch
        self.allocate(num_tokens)
        inputs = self._inputs(num_tokens)
        self._write_inputs(inputs, num_tokens, self._block_m(num_tokens))
        y = torch.empty((num_tokens, self.hidden), device="cuda", dtype=torch.bfloat16)
        self._call(y)
        torch.cuda.synchronize()

        def gather(t: Any) -> Any:
            parts = [torch.empty_like(t) for _ in range(self.world_size)]
            dist.all_gather(parts, t.contiguous())
            return torch.cat(parts)

        def round_trip(x: Any, scale: float | None = None) -> Any:
            if scale is not None:
                return cast_back_from_nvfp4(*per_token_cast_to_nvfp4(x, scale), scale)
            x = x.bfloat16().float()
            scales = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / _NVFP4_RANGE
            return cast_back_from_nvfp4(*per_token_cast_to_nvfp4(x / scales)) * scales

        hidden_states = inputs["x"].float()
        all_x = gather(round_trip(hidden_states))
        all_idx = gather(inputs["topk_idx"])
        all_w = gather(inputs["topk_weights"])
        l1, l1_sf, l1_gs, l2, l2_sf, l2_gs = self._raw_routed
        partial = torch.zeros_like(all_x)
        first = self.rank * self.local_experts
        for local in range(self.local_experts):
            token, choice = (all_idx == first + local).nonzero(as_tuple=True)
            if token.numel() == 0:
                continue
            w13 = cast_back_from_nvfp4(l1[local], l1_sf[local], float(l1_gs[local]))
            w2 = cast_back_from_nvfp4(l2[local], l2_sf[local], float(l2_gs[local]))
            a = _activate(torch, all_x[token] @ w13.t(), self._clamp())
            a = round_trip(a, self.l2_scale)
            out = (a @ w2.t()).bfloat16().float() * all_w[token, choice].unsqueeze(-1)
            partial.index_add_(0, token, out)
        dist.all_reduce(partial)
        expected = partial[self.rank * num_tokens : (self.rank + 1) * num_tokens]
        if self._raw_shared is not None:
            expected = expected + self._shared_reference(hidden_states)
        out, ref = y.double(), expected.double()
        diff = float(1 - 2 * (out * ref).sum() / (out * out + ref * ref).sum())
        diffs = [None] * self.world_size
        dist.all_gather_object(diffs, diff)
        if max(diffs) > _CHECK_MAX_DIFF:
            raise KernelLaunchFailed(
                f"nvfp4 mega_moe differs from the Torch reference: calc_diff={diffs}"
            )
        self.check_diff = max(diffs)

    def _work(self, topk_idx: Any, num_tokens: int) -> tuple[float, float]:
        """Rank-local FLOPs and HBM bytes: NVFP4 routed weights and activations
        (0.5 B per value), the shared expert at its own width, bf16 outputs."""
        import torch.distributed as dist

        torch = self.torch
        routed = topk_idx.flatten()
        counts = torch.bincount(routed[routed >= 0], minlength=self.num_experts)
        dist.all_reduce(counts)
        local = counts[self.rank * self.local_experts : (self.rank + 1) * self.local_experts]
        recv = int(local.sum())
        touched = int((local > 0).sum())
        hidden, inter = self.hidden, self.intermediate
        shared_inter = inter * self.num_shared
        flops = 6.0 * hidden * (recv * inter + num_tokens * shared_inter)
        nbytes = (
            touched * 3 * hidden * inter * 0.5  # FP4 routed weights
            + recv * (0.5 * hidden + 2 * 0.5 * inter + 2 * hidden)  # fp4 in, fp4 mid, bf16 out
            + 3 * hidden * shared_inter * self.shared_bytes  # shared weights
            + num_tokens * (self.shared_bytes * (hidden + 2 * shared_inter) + 2 * hidden)
        )
        return flops, float(nbytes)


def _mean_tokens(rank_tokens: list[int]) -> int:
    """vLLM ``DeepGemmMegaMoEExperts._mean_num_tokens``: the ceiling of the group's mean."""
    return -(-sum(rank_tokens) // len(rank_tokens))


class _Nvfp4Mxfp8SharedLayer(_Nvfp4Layer):
    """The launch of vLLM's nightly: an MXFP8 shared expert, no SwiGLU clamp, and one block
    size on every rank, chosen from the group's mean token count
    (``num_tokens_for_block_m``)."""

    clamp = None
    shared_bytes = 1

    def allocate(self, capacity: int) -> None:
        super().allocate(capacity)
        self._block_tokens: int | None = None

    def _shared_dtype(self) -> Any:
        return self.torch.float8_e4m3fn

    def _shared_weights(self, s1: Any, s2: Any) -> tuple[Any, Any]:
        from vllm.third_party.deep_gemm.utils import align, per_token_cast_to_fp8

        torch = self.torch
        raw, tma = [], []
        for w in (s1, s2):
            fp8, sf = per_token_cast_to_fp8(w, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
            rows, packed_k = sf.shape
            sf_tma = torch.empty_strided(
                (rows, packed_k), (1, align(rows, 4)), dtype=sf.dtype, device=sf.device
            )
            sf_tma.copy_(sf)
            raw.append((fp8, sf))
            tma.append((fp8, sf_tma))
        self._raw_shared = tuple(raw)
        return tma[0], tma[1]

    def _shared_reference(self, hidden_states: Any) -> Any:
        from vllm.third_party.deep_gemm.utils import cast_back_from_fp8, per_token_cast_to_fp8

        torch = self.torch

        def back(fp8: Any, sf: Any) -> Any:
            return cast_back_from_fp8(fp8, sf, gran_k=32, use_packed_ue8m0=True).float()

        def round_trip(x: Any) -> Any:
            return back(
                *per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
            )

        w1, w2 = (back(*w) for w in self._raw_shared)
        a = _activate(torch, round_trip(hidden_states) @ w1.t(), self._clamp())
        return (round_trip(a) @ w2.t()).bfloat16().float()

    def _shared_scales(self, block_m: int) -> dict[str, Any]:
        if not self.num_shared:
            return {}
        return {"shared_x_sf": self.buffer.shared_l1_acts_sf, "shared_block_m": block_m}

    def _block_m(self, num_tokens: int) -> int:
        # The launch gets the same count, so the staged scales match its blocks.
        if self._block_tokens is None:
            self._block_tokens = num_tokens
        return super()._block_m(self._block_tokens)

    def _launch_kwargs(self) -> dict[str, Any]:
        return {"num_tokens_for_block_m": self._block_tokens}

    def measure(self, rank_tokens: list[int], per_slot_rows: Any, padded: bool = False) -> dict:
        entering = [max(rank_tokens)] * len(rank_tokens) if padded else rank_tokens
        self._block_tokens = _mean_tokens(entering)
        return super().measure(rank_tokens, per_slot_rows, padded)
