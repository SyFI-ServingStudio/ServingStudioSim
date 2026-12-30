"""NVFP4 W4A4 Mega MoE runners (kind ``mega_moe``, NVFP4 activations and weights).

:class:`_Nvfp4Layer` holds what every NVFP4 Mega MoE backend shares (weights, tokens, work);
backend ``sgl_deepgemm_nvfp4`` (SGLang's sgl-deep-gemm ``nvfp4_mega_moe``, :class:`_SglNvfp4Layer`)
is here, ``deepgemm_sm100_upstream_nvfp4_gs`` in ``mega_moe_nvfp4_upstream``.

The format is the released M4 checkpoint's (MSA nv_dev E2E section 1.4): routed weights E2M1 +
one E4M3 scale per 16 + one FP32 factor per expert tensor; the layer input quantized per token
to E2M1 + E4M3 per 16 with a dynamic per-token FP32 row scale ``amax / (6 * 448)``; the SwiGLU
output quantized inside the kernel with a static per-expert factor (calibrated here on random
tokens); top-k weight applied after GEMM2. sgl's kernel fuses no MXFP8 shared expert (the
release's format), so it runs the routed experts only (``num_shared_experts = 0``) and the
shared expert is priced beside the launch. SwiGLU clamp 10 as the other mega_moe rows
(MiniMax-M4's SwiGLU-OAI is not a kernel option; it changes values, not the work).

Weights are seeded Gaussians quantized as a checkpoint holds them. Timing, rank-group handling,
the per-rank token counts (ragged or padded, padding rows routed nowhere) and the per-slot
routing are the MXFP8 x MXFP4 runner's (``mega_moe_deepgemm``). Correctness:
one call per geometry against an FP32 reference that applies the kernel's roundings (BF16
gate/up, NVFP4 SwiGLU output with the per-expert factor and the 2^-9 block-scale floor, BF16
partials), the reference of megamoe-latency's harness (``bench/harness_s/recon_nvfp4.py``).
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult
from profiling.runners.moe import mega_moe_deepgemm as base
from profiling.runners.moe import mega_moe_nvfp4_reference as nv

# calc_diff bound against the rounding-emulating reference; megamoe-latency's harness passes
# its kernels at 1e-4 (rare FP4 rounding flips from a different accumulation order).
_CHECK_MAX_DIFF = 1e-3
_CALIB_TOKENS = 256


def _validate_nvfp4(activation_dtype: DType | str, weight_dtype: DType | str, backend: str) -> None:
    if DType.from_value(activation_dtype) is not DType.NVFP4_E2M1:
        raise ProfilerNotImplemented(f"{backend} mega_moe needs activation_dtype=nvfp4_e2m1")
    if DType.from_value(weight_dtype) is not DType.NVFP4_E2M1:
        raise ProfilerNotImplemented(f"{backend} mega_moe needs weight_dtype=nvfp4_e2m1")


def _validate_sgl(
    *,
    activation_dtype: DType | str,
    weight_dtype: DType | str,
    shared_dtype: DType | str | None = None,
    **spec: Any,
) -> None:
    _validate_nvfp4(activation_dtype, weight_dtype, "sgl_deepgemm_nvfp4")
    if int(spec["num_shared_experts"]):
        raise ProfilerNotImplemented(
            "sgl nvfp4_mega_moe fuses only an NVFP4 shared expert; key num_shared_experts=0"
        )
    base.validate_geometry(**spec)


class _Nvfp4Layer(base._Layer):
    """One rank's NVFP4 weights (as the checkpoint holds them, plus the calibrated SwiGLU-output
    factor), NVFP4 tokens and the routed work; a backend adds its kernel layouts
    (``_transform``), buffer, inputs staging, launch and check."""

    def _make_weights(self) -> None:
        import deep_gemm

        torch = self.torch
        torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(deep_gemm, "set_pdl"):
            deep_gemm.set_pdl(True)
        hidden, inter, local = self.hidden, self.intermediate, self.local_experts
        g = torch.Generator(device="cuda").manual_seed(base._SEED + 31 * self.rank)

        def group(n: int, k: int) -> tuple[Any, Any, Any]:
            q = torch.empty((local, n, k // 2), dtype=torch.int8, device="cuda")
            sf = torch.empty((local, n, k // 16), dtype=torch.float8_e4m3fn, device="cuda")
            sc = torch.empty((local,), dtype=torch.float, device="cuda")
            for e in range(local):
                w = (
                    (torch.randn((n, k), generator=g, device="cuda") / k**0.5)
                    .to(torch.bfloat16)
                    .float()
                )
                sc[e] = w.abs().amax() / (nv.FP4_MAX * nv.FP8_MAX)
                q[e], sf[e] = nv.nvfp4_quant(w, sc[e : e + 1])
            return q, sf, sc

        self.l1_q, self.l1_sf, self.l1_scale = group(2 * inter, hidden)
        self.l2_q, self.l2_sf, self.l2_scale = group(hidden, inter)
        # Static per-expert factor of the SwiGLU output (the checkpoint's W2 input scale),
        # calibrated on random tokens through each expert.
        gc = torch.Generator(device="cuda").manual_seed(9001)
        xc = (
            torch.randn((_CALIB_TOKENS, hidden), generator=gc, device="cuda")
            .to(torch.bfloat16)
            .float()
        )
        rs = xc.abs().amax(dim=1) / (nv.FP4_MAX * nv.FP8_MAX)
        xq, xsf = nv.nvfp4_quant(xc, rs)
        xd = nv.nvfp4_dequant(xq, xsf, rs)
        self.h_scale = torch.empty((local,), dtype=torch.float, device="cuda")
        for e in range(local):
            w1 = nv.nvfp4_dequant(self.l1_q[e], self.l1_sf[e], self.l1_scale[e : e + 1])
            h = nv.swiglu((xd @ w1.t()).bfloat16().float(), inter, base.ACTIVATION_CLAMP)
            self.h_scale[e] = h.abs().amax() / (nv.FP4_MAX * nv.FP8_MAX)
        self._transform(g)
        self.recv_stats = torch.zeros((local,), device="cuda", dtype=torch.int)

    def _inputs(
        self,
        num_tokens: int,
        rank_tokens: list[int] | None = None,
        per_slot_rows: Any = None,
    ) -> dict[str, Any]:
        """The base runner's tokens and routing, the tokens quantized to NVFP4 with a
        dynamic per-token factor ``amax / (6 * 448)``."""
        inputs = self._routing(num_tokens, rank_tokens, per_slot_rows)
        x = inputs["x"].float()
        rs = (x.abs().amax(dim=1) / (nv.FP4_MAX * nv.FP8_MAX)).clamp_min(1e-12)
        inputs["xq"], inputs["xsf"] = nv.nvfp4_quant(x, rs)
        inputs["rs"] = rs.contiguous()
        return inputs

    def _work(self, topk_idx: Any, num_tokens: int) -> tuple[float, float]:
        """Rank-local FLOPs and HBM bytes of the routed experts: NVFP4 weights and activations
        (E2M1 + one E4M3 scale per 16), BF16 output."""
        import torch.distributed as dist

        torch = self.torch
        routed = topk_idx.flatten()
        counts = torch.bincount(routed[routed >= 0], minlength=self.num_experts)
        dist.all_reduce(counts)
        local = counts[self.rank * self.local_experts : (self.rank + 1) * self.local_experts]
        recv = int(local.sum())
        touched = int((local > 0).sum())
        h, i = self.hidden, self.intermediate
        fp4 = 0.5 + 1 / 16
        flops = 6.0 * h * recv * i
        nbytes = touched * 3 * h * i * fp4 + recv * (h * fp4 + 2 * i * fp4 + 2 * h)
        return flops, float(nbytes)


_SGL_MMA = "nvfp4xnvfp4"


class _SglNvfp4Layer(_Nvfp4Layer):
    """SGLang's NVFP4 MegaMoE: sgl-deep-gemm's ``nvfp4_mega_moe`` (``mma_type="nvfp4xnvfp4"``)
    as SGLang calls it (``layers/muse_spark/muse_spark_megamoe.py`` ``forward_megamoe``):
    ``mega_moe_pre_dispatch`` quantizes the BF16 tokens to NVFP4 with a per-token scale
    (``use_x_scales``), ``l1_alphas`` / ``l2_alphas`` are the per-expert weight factors and
    ``l2_act_scales`` the static SwiGLU-output factor (ModelOpt ``down_proj_input_scale``
    inverted, ``l2_alphas`` divided by it). Its fused shared expert takes the routed MMA
    type only, so the key carries no shared expert (``num_shared_experts = 0``); M4's MXFP8
    shared expert is priced outside the launch. Weights in its own ``megamoe`` layout
    (``transform_weights_for_mega_moe`` after ``transform_ue4m3_sf_into_required_layout``)."""

    def _transform(self, g: Any) -> None:
        import deep_gemm

        torch = self.torch
        if self.num_shared:
            raise ProfilerNotImplemented(
                "sgl nvfp4_mega_moe fuses only an NVFP4 shared expert; key num_shared_experts=0"
            )
        from deep_gemm.utils.math import transform_ue4m3_sf_into_required_layout as sf_layout

        # As SGLang's MiniMax-M3 NVFP4 MegaMoE prepares a checkpoint
        # (quantization/minimax_m3_nvfp4.py process_weights_after_loading).
        self.l1, self.l2 = deep_gemm.transform_weights_for_mega_moe(
            (self.l1_q, sf_layout(self.l1_sf, self.l1_q.shape[1])),
            (self.l2_q, sf_layout(self.l2_sf, self.l2_q.shape[1])),
            mma_type=_SGL_MMA,
        )
        self.l1_alphas = torch.stack([self.l1_scale, self.l1_scale], dim=1).contiguous()
        self.l2_act_scales = (1.0 / self.h_scale).contiguous()
        self.l2_alphas = (self.l2_scale * self.h_scale).contiguous()
        self.shared_kwargs = {}
        self.raw_shared = None  # no BF16 shared expert for the reference

    def allocate(self, capacity: int) -> None:
        import deep_gemm
        import torch.distributed as dist

        self._free_buffer()
        self.buffer = deep_gemm.get_symm_buffer_for_mega_moe(
            dist.group.WORLD,
            self.num_experts,
            capacity,
            self.top_k,
            self.hidden,
            self.intermediate,
            num_shared_experts=0,
            mma_type=_SGL_MMA,
            activation="swiglu",
        )

    def _block_m(self, num_tokens: int) -> int:
        import deep_gemm

        return deep_gemm.get_block_m_for_mega_moe(
            self.world_size,
            self.num_experts,
            self.buffer.num_max_tokens_per_rank,
            num_tokens,
            self.top_k,
            _SGL_MMA,
        )

    def _write_inputs(self, inputs: dict[str, Any], num_tokens: int, block_m: int) -> None:
        import deep_gemm

        b = self.buffer
        deep_gemm.mega_moe_pre_dispatch(
            inputs["x"],
            inputs["topk_idx"].to(self.torch.int32).contiguous(),
            inputs["topk_weights"].contiguous(),
            b.x,
            b.x_sf,
            b.topk_idx,
            b.topk_weights,
            num_tokens,
            group_size=16,
            mma_type=_SGL_MMA,
            buf_x_scales=b.x_scales,
        )

    def _call(self, y: Any) -> None:
        import deep_gemm

        deep_gemm.nvfp4_mega_moe(
            y,
            self.l1,
            self.l2,
            self.buffer,
            cumulative_local_expert_recv_stats=self.recv_stats,
            activation="swiglu",
            activation_clamp=base.ACTIVATION_CLAMP,
            fast_math=True,
            use_x_scales=True,
            l1_alphas=self.l1_alphas,
            l2_alphas=self.l2_alphas,
            l2_act_scales=self.l2_act_scales,
        )

    def check(self, num_tokens: int) -> None:
        import sys

        import torch.distributed as dist

        torch = self.torch
        num_tokens = base._CHECK_TOKENS
        self.allocate(num_tokens)
        inputs = self._inputs(num_tokens)
        self._write_inputs(inputs, num_tokens, 0)
        torch.cuda.synchronize()
        xs = self.buffer.x_scales[:num_tokens].float().clone()
        rs = inputs["rs"]
        # pre_dispatch's per-token factor, as a dequant factor (amax / (6 * 448)) or its inverse
        if float(((xs - rs).abs() / rs).max()) > float(((1.0 / xs - rs).abs() / rs).max()):
            xs = 1.0 / xs
        xq, xsf = nv.nvfp4_quant(inputs["x"].float(), xs)
        same_codes = float((self.buffer.x[:num_tokens].view(torch.int8) == xq).float().mean())
        ref_inputs = dict(inputs, xq=xq, xsf=xsf, rs=xs)
        y = torch.empty((num_tokens, self.hidden), device="cuda", dtype=torch.bfloat16)
        self._call(y)
        torch.cuda.synchronize()
        # The H rounding SGLang's kernel applies is not documented: every candidate is
        # compared, the closest one is the check (module doc of the reference).
        modes = ("static", "static_wf1", "dynamic", "none")
        got = {
            m: nv.calc_diff(
                y.float(),
                nv.emulated_reference(torch, dist, self, ref_inputs, base.ACTIVATION_CLAMP, m),
            )
            for m in modes
        }
        diff = min(got.values())
        diffs = [None] * self.world_size
        dist.all_gather_object(diffs, (diff, same_codes, float(((xs - rs).abs() / rs).max()), got))
        self.check_info = diffs
        if self.rank == 0:
            print(
                "[mega_moe sgl nvfp4] check (calc_diff, same x codes, x scale vs amax/2688): "
                f"{diffs}",
                file=sys.stderr,
                flush=True,
            )
        if max(d[0] for d in diffs) > _CHECK_MAX_DIFF:
            raise KernelLaunchFailed(f"sgl nvfp4 mega_moe differs from the reference: {diffs}")
        self.check_diff = max(d[0] for d in diffs)


def profile_mega_moe_batch_sgl_nvfp4(kwargs_list: list[dict]) -> list[RunnerResult]:
    return base.run_batch(kwargs_list, layer_cls=_SglNvfp4Layer, validate=_validate_sgl)
