"""NVFP4 W4A4 port of upstream DeepGEMM 09e7d8e's Mega MoE inference kernel (backend
``deepgemm_sm100_upstream_nvfp4_gs``; kind ``mega_moe``, NVFP4 activations and weights).

Image ``deepinfer_dg_upstream_nvfp4_gs_moe_env`` (``profiling/container/dg_upstream_nvfp4_moe``):
upstream 09e7d8e + the M4 port (multi-word L2 readiness masks, extra source slots) +
``nvfp4_port.py``, which adds ``_C.get_symm_buffer_size_for_nvfp4_mega_moe_inference`` and
``_C.nvfp4_mega_moe_inference``; then version m_gate_sft's two JIT headers (B300 dispatch SF
pull by TMA; early shared L2 claimed from the routed loop) and its own BLOCK_M rule
(``gs/block_m_rule.py``, ``_C.get_block_m_for_nvfp4_mega_moe_inference``).
Upstream's skeleton (dispatch pull, ring, scheduler, per-K-block
L1 -> L2 readiness, combine) with the MMA core, SF layout and scale recipe of sgl-deep-gemm
0.2.6's ``nvfp4xnvfp4`` path: ``kind::mxf4nvf4.block16`` on packed E2M1, E4M3 per 16, FP32 per
expert; FC1 input per-token dynamic factor ``amax / 2688``; FC2 input static per-expert factor
with the top-k weight applied before its quantization (the ``static_wf1`` reference mode).
BF16 combine.

Shared expert (``num_shared_experts >= 1``): MXFP8, as the released MiniMax-M4 checkpoint holds it
and as upstream's own kernel and the official MiniMax MoE kernel fuse it: E4M3 weights and tokens
with one UE8M0 scale per 32, computed inside the same launch on upstream's FP8 path
(``kind::mxf8f6f4``), its SwiGLU output re-quantized to MXFP8. The tokens are quantized outside the
kernel a second time (FP8 + UE8M0 per 32, the shared expert's copy), as the NVFP4 copy is.
``num_shared_experts = 0`` runs the routed experts only.

Weights, inputs and the check reference are the NVFP4 runner's (``mega_moe_nvfp4``); timing,
the per-rank token counts and the routing the base runner's (``mega_moe_deepgemm``). The
reference check runs on every measured point (its tokens and routing), outside the timed loop.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult
from profiling.runners.moe import mega_moe_deepgemm as base
from profiling.runners.moe import mega_moe_nvfp4 as nvr
from profiling.runners.moe import mega_moe_nvfp4_reference as nv

# The reference mode the check gates on (top-k weight before the H quantization).
_H_QUANT = "static_wf1"
# Rank 0's per-point check line on stderr; the local executor passes it on.
_DIAG = "VIBESIM_DIAG mega_moe_point_check "


def _validate(
    *,
    activation_dtype: DType | str,
    weight_dtype: DType | str,
    shared_dtype: DType | str | None = None,
    **spec: Any,
) -> None:
    if DType.from_value(activation_dtype) is not DType.NVFP4_E2M1:
        raise ProfilerNotImplemented("this mega_moe backend needs activation_dtype=nvfp4_e2m1")
    if DType.from_value(weight_dtype) is not DType.NVFP4_E2M1:
        raise ProfilerNotImplemented("this mega_moe backend needs weight_dtype=nvfp4_e2m1")
    if shared_dtype is not None and DType.from_value(shared_dtype) is not DType.MXFP8_E4M3:
        raise ProfilerNotImplemented("this mega_moe backend fuses an mxfp8_e4m3 shared expert")
    base.validate_geometry(**spec)


def _interleave_packed_fp4(t: Any) -> Any:
    """Gate/up rows per 16 output channels as [gate even 8, up even 8, gate odd 8, up odd 8]
    (sgl-deep-gemm ``_interleave_weights_packed_fp4``): a warp's 32 TMEM lanes then hold
    channels (2r, 2r + 1) in its two 16-lane halves, one packed E2M1 byte per lane and token."""
    import torch

    g, n, *rest = t.shape
    half = n // 2
    gate = t[:, :half].reshape(g, half // 16, 16, *rest)
    up = t[:, half:].reshape(g, half // 16, 16, *rest)
    out = torch.cat([gate[:, :, 0::2], up[:, :, 0::2], gate[:, :, 1::2], up[:, :, 1::2]], dim=2)
    return torch.empty_like(t).copy_(out.reshape(g, n, *rest))


def _sf_for_kernel(sf: Any) -> Any:
    """E4M3 ``[E, N, K / 16]`` -> int ``[E, N, K / 64]`` MN-major, UTCCP-transposed."""
    import torch
    from deep_gemm.mega_moe.utils import _transpose_sf_for_utccp

    packed = sf.contiguous().view(torch.int32)
    mn_major = packed.transpose(1, 2).contiguous().transpose(1, 2)
    return _transpose_sf_for_utccp(mn_major)


class _UpstreamNvfp4Buffer:
    def __init__(
        self,
        group: Any,
        num_experts: int,
        capacity: int,
        top_k: int,
        hidden: int,
        inter: int,
        num_shared: int = 0,
    ) -> None:
        from deep_gemm import _C
        from deep_gemm.mega_moe.symmetric_buffer import SymmetricBuffer
        from deep_gemm.utils.math import align

        self.num_max_tokens_per_rank = align(
            capacity, _C.get_token_alignment_for_mega_moe_inference()
        )
        self.num_experts, self.num_topk = num_experts, top_k
        num_bytes, slice_fn = _C.get_symm_buffer_size_for_nvfp4_mega_moe_inference(
            group.size(),
            num_experts,
            self.num_max_tokens_per_rank,
            top_k,
            hidden,
            inter,
            num_shared,
        )
        self.sym = SymmetricBuffer(group, num_bytes)
        (
            self.x,
            self.x_sf,
            self.x_scales,
            self.topk_idx,
            self.topk_weights,
            self.l1_acts,
            self.l1_acts_sf,
            self.l2_acts,
            self.l2_acts_sf,
            self.shared_x,
            self.shared_x_sf,
            self.shared_l2_acts,
            self.shared_l2_acts_sf,
        ) = slice_fn(self.sym.buffer)

    def destroy(self) -> None:
        self.x = self.x_sf = self.x_scales = self.topk_idx = self.topk_weights = None
        self.l1_acts = self.l1_acts_sf = self.l2_acts = self.l2_acts_sf = None
        self.shared_x = self.shared_x_sf = self.shared_l2_acts = self.shared_l2_acts_sf = None
        self.sym.destroy()


class _GsLayer(nvr._Nvfp4Layer):
    def _transform(self, g: Any) -> None:
        self.l1 = (
            _interleave_packed_fp4(self.l1_q),
            _sf_for_kernel(_interleave_packed_fp4(self.l1_sf)),
        )
        self.l2 = (self.l2_q.contiguous(), _sf_for_kernel(self.l2_sf))
        self.l1_alphas = self.l1_scale.float().contiguous()
        self.l2_act_scales = (1.0 / self.h_scale).float().contiguous()
        self.l2_alphas = (self.l2_scale * self.h_scale).float().contiguous()
        self.shared_kwargs = {}
        self.raw_shared = None
        # Fused MXFP8 shared expert: kernel-layout weights, and their dequantized FP32 copies in
        # checkpoint ([gate; up]) order for the reference
        self.shared_weights = None
        self.raw_shared_mxfp8 = None
        if self.num_shared:
            from deep_gemm.mega_moe.inference import transform_weights_for_mega_moe_inference
            from deep_gemm.utils import cast_back_from_fp8

            torch = self.torch
            hidden, si = self.hidden, self.intermediate * self.num_shared
            s1 = (torch.randn((2 * si, hidden), generator=g, device="cuda") / hidden**0.5).to(
                torch.bfloat16
            )
            s2 = (torch.randn((hidden, si), generator=g, device="cuda") / si**0.5).to(
                torch.bfloat16
            )
            s1_fp8, s1_sf, s1_tma = base._cast_fp8(torch, s1)
            s2_fp8, s2_sf, s2_tma = base._cast_fp8(torch, s2)
            self.raw_shared_mxfp8 = (
                cast_back_from_fp8(s1_fp8, s1_sf, gran_k=32, use_packed_ue8m0=True),
                cast_back_from_fp8(s2_fp8, s2_sf, gran_k=32, use_packed_ue8m0=True),
            )
            self.shared_weights = transform_weights_for_mega_moe_inference(
                (s1_fp8, s1_tma), (s2_fp8, s2_tma)
            )

    def allocate(self, capacity: int) -> None:
        import torch.distributed as dist

        self._free_buffer()
        self.buffer = _UpstreamNvfp4Buffer(
            dist.group.WORLD,
            self.num_experts,
            capacity,
            self.top_k,
            self.hidden,
            self.intermediate,
            self.num_shared,
        )

    def _block_m(self, num_tokens: int) -> int:
        from deep_gemm import _C

        # The launch's own rule; the shared expert's SF layout needs the same tile.
        return _C.get_block_m_for_nvfp4_mega_moe_inference(
            self.world_size,
            self.num_experts,
            self.buffer.num_max_tokens_per_rank,
            num_tokens,
            self.top_k,
            self.num_shared,
        )

    def _inputs(
        self,
        num_tokens: int,
        rank_tokens: list[int] | None = None,
        per_slot_rows: Any = None,
    ) -> dict[str, Any]:
        inputs = super()._inputs(num_tokens, rank_tokens, per_slot_rows)
        if self.num_shared:
            # The shared expert's own MXFP8 copy of the same BF16 tokens
            from deep_gemm.utils import cast_back_from_fp8

            x_fp8, x_sf, _ = base._cast_fp8(self.torch, inputs["x"])
            inputs["x_fp8"], inputs["x_fp8_sf"] = x_fp8, x_sf
            inputs["x_mx"] = cast_back_from_fp8(x_fp8, x_sf, gran_k=32, use_packed_ue8m0=True)
        return inputs

    def _write_inputs(self, inputs: dict[str, Any], num_tokens: int, block_m: int) -> None:
        b = self.buffer
        b.x[:num_tokens].copy_(inputs["xq"])
        b.x_sf[:num_tokens].copy_(inputs["xsf"].view(self.torch.int32))
        b.x_scales[:num_tokens].copy_(inputs["rs"])
        b.topk_idx[:num_tokens].copy_(inputs["topk_idx"])
        b.topk_weights[:num_tokens].copy_(inputs["topk_weights"])
        if self.num_shared:
            b.shared_x[:num_tokens].copy_(inputs["x_fp8"])
            base._write_shared_sf(self.torch, b.shared_x_sf, inputs["x_fp8_sf"], block_m)

    def _call(self, y: Any) -> None:
        from deep_gemm import _C

        b = self.buffer
        s1, s2 = self.shared_weights if self.shared_weights is not None else (None, None)
        _C.nvfp4_mega_moe_inference(
            y,
            self.l1,
            self.l2,
            s1,
            s2,
            self.l1_alphas,
            self.l2_alphas,
            self.l2_act_scales,
            self.recv_stats,
            b.sym.buffer,
            b.sym.handle.buffer_ptrs,
            b.sym.group.rank(),
            b.num_max_tokens_per_rank,
            b.num_experts,
            b.num_topk,
            base.ACTIVATION_CLAMP,
            True,
        )

    def check(self, num_tokens: int) -> None:
        """One call at 256 tokens per rank against the rounding-emulating reference with the
        top-k weight applied before the H quantization (``static_wf1``); all modes logged. The
        reference adds the MXFP8 shared expert (``mega_moe_nvfp4_reference``) when there is one."""
        import sys

        import torch.distributed as dist

        torch = self.torch
        num_tokens = base._CHECK_TOKENS
        self.allocate(num_tokens)
        inputs = self._inputs(num_tokens)
        self._write_inputs(inputs, num_tokens, self._block_m(num_tokens))
        y = torch.empty((num_tokens, self.hidden), device="cuda", dtype=torch.bfloat16)
        self._call(y)
        torch.cuda.synchronize()
        got = {
            m: nv.calc_diff(
                y.float(),
                nv.emulated_reference(torch, dist, self, inputs, base.ACTIVATION_CLAMP, m),
            )
            for m in ("static_wf1", "static", "none")
        }
        diffs = [None] * self.world_size
        dist.all_gather_object(diffs, got)
        self.check_diff = max(d[_H_QUANT] for d in diffs)
        if self.rank == 0:
            print(
                f"[mega_moe upstream nvfp4] check calc_diff per rank: {diffs}",
                file=sys.stderr,
                flush=True,
            )
        if self.check_diff > nvr._CHECK_MAX_DIFF:
            raise KernelLaunchFailed(f"upstream nvfp4 mega_moe differs from the reference: {diffs}")

    def _work(self, topk_idx: Any, num_tokens: int) -> tuple[float, float]:
        """NVFP4 routed work (the NVFP4 runner's) plus the MXFP8 shared expert: E4M3 weights and
        tokens + one UE8M0 per 32, FP8 SwiGLU output written and read back, BF16 output."""
        flops, nbytes = super()._work(topk_idx, num_tokens)
        if self.num_shared:
            h, si = self.hidden, self.intermediate * self.num_shared
            fp8 = 1 + 1 / 32
            flops += 6.0 * h * num_tokens * si
            nbytes += 3 * h * si * fp8 + num_tokens * (h * fp8 + 2 * si * fp8 + 2 * h)
        return flops, float(nbytes)

    def measure(self, rank_tokens: list[int], per_slot_rows: Any, padded: bool = False) -> dict:
        """The reference check at this point's tokens and routing, then the timed launches.
        Rank 0 logs one ``VIBESIM_DIAG mega_moe_point_check {json}`` line (the DB has no
        column for it); a point over the bound fails like the per-geometry check."""
        import hashlib
        import json
        import sys

        import torch.distributed as dist

        torch = self.torch
        num_tokens = max(rank_tokens) if padded else rank_tokens[self.rank]
        inputs = self._inputs(num_tokens, rank_tokens, per_slot_rows)
        self._write_inputs(inputs, num_tokens, self._block_m(num_tokens))
        y = torch.empty((num_tokens, self.hidden), device="cuda", dtype=torch.bfloat16)
        self._call(y)
        torch.cuda.synchronize()
        got = nv.calc_diff(
            y.float(),
            nv.emulated_reference(torch, dist, self, inputs, base.ACTIVATION_CLAMP, _H_QUANT),
        )
        diffs = [None] * self.world_size
        dist.all_gather_object(diffs, got)
        del y, inputs
        point_diff = max(diffs)
        if self.rank == 0:
            rows = json.dumps(per_slot_rows, separators=(",", ":"), sort_keys=True)
            print(
                _DIAG
                + json.dumps(
                    {
                        "ep_size": self.world_size,
                        "num_experts": self.num_experts,
                        "num_shared_experts": self.num_shared,
                        "rank_tokens": rank_tokens,
                        "padded": padded,
                        "per_slot_rows_sha256": hashlib.sha256(rows.encode()).hexdigest(),
                        "calc_diff": point_diff,
                        "calc_diff_per_rank": diffs,
                        "reference": _H_QUANT,
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
        if point_diff > nvr._CHECK_MAX_DIFF:
            raise KernelLaunchFailed(
                f"nvfp4 gs mega_moe differs from the reference at rank_tokens={rank_tokens}: "
                f"{diffs}"
            )
        return super().measure(rank_tokens, per_slot_rows, padded)


def profile_mega_moe_batch_upstream_nvfp4_gs(kwargs_list: list[dict]) -> list[RunnerResult]:
    return base.run_batch(kwargs_list, layer_cls=_GsLayer, validate=_validate)
