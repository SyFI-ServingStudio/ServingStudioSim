"""NVFP4 helpers and the rounding-emulating reference of the NVFP4 W4A4 Mega MoE runner.

Copied from neo-kernels megamoe-latency ``bench/harness_s/recon_nvfp4.py`` (the harness its
NVFP4 Mega MoE trees pass at calc_diff < 1e-4): host E2M1/E4M3 quant and dequant bit-exact
with the kernel's math, SwiGLU with the kernel's clamp, and the ``emul`` reference (dequantized
NVFP4 inputs and weights, BF16 gate/up, NVFP4 SwiGLU output with the per-expert factor and the
2^-9 block-scale floor, BF16 per-expert partials, BF16 fused shared expert, or the MXFP8 fused shared
expert: MXFP8 tokens and weights, BF16 gate/up, MXFP8 SwiGLU output, BF16 result).
"""

from __future__ import annotations

from typing import Any

FP8_MAX = 448.0
FP4_MAX = 6.0
_H_SF_FLOOR = 2.0**-9


def e2m1_codes(x: Any) -> Any:
    """RN-even to E2M1 (satfinite), int8 codes with the sign in bit 3."""
    import torch

    ax = x.abs()
    code = torch.zeros_like(x, dtype=torch.uint8)
    for boundary, round_up in zip(
        (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), (False, True, False, True, False, True, False)
    ):
        code += (ax >= boundary if round_up else ax > boundary).to(torch.uint8)
    sign = (x < 0) & (code != 0)
    return (code | (sign.to(torch.uint8) << 3)).view(torch.int8)


def e2m1_values(codes: Any) -> Any:
    import torch

    table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=codes.device)
    idx = (codes & 0x07).to(torch.long)
    v = table[idx]
    return torch.where(((codes & 0x08) != 0) & (idx != 0), -v, v)


def nvfp4_quant(x: Any, scale: Any, sf_floor: float = 0.0) -> tuple[Any, Any]:
    """x [M, K] float; ``scale`` the FP32 dequant factor, scalar or one per row.
    Returns packed int8 codes [M, K/2] and E4M3 block scales [M, K/16]."""
    import torch

    m, k = x.shape
    xb = x.float().view(m, k // 16, 16)
    s = scale.float().reshape(-1, 1, 1)
    amax = xb.abs().amax(dim=2, keepdim=True)
    sf = (amax / (FP4_MAX * s)).clamp_min(sf_floor).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    full = sf.float() * s
    q = torch.where(
        full > 0, xb / torch.where(full > 0, full, torch.ones_like(full)), torch.zeros_like(xb)
    )
    c2 = e2m1_codes(q).view(m, k // 2, 2)
    packed = (c2[:, :, 0] & 0x0F) | ((c2[:, :, 1] & 0x0F) << 4)
    return packed.contiguous(), sf.view(m, k // 16).contiguous()


def nvfp4_dequant(packed: Any, sf: Any, scale: Any) -> Any:
    import torch

    m, k2 = packed.shape
    codes = torch.empty((m, k2 * 2), dtype=torch.int8, device=packed.device)
    codes[:, 0::2] = packed & 0x0F
    codes[:, 1::2] = (packed >> 4) & 0x0F
    v = e2m1_values(codes).view(m, k2 * 2 // 16, 16) * sf.float().view(m, k2 * 2 // 16, 1)
    return (v * scale.float().reshape(-1, 1, 1)).view(m, k2 * 2)


def swiglu(h: Any, inter: int, clamp: float) -> Any:
    import torch

    gate, up = h[:, :inter], h[:, inter:]
    return torch.nn.functional.silu(gate.clamp(max=clamp)) * up.clamp(-clamp, clamp)


def calc_diff(x: Any, y: Any) -> float:
    x, y = x.double(), y.double()
    den = (x * x + y * y).sum()
    return 0.0 if den == 0 else float(1 - 2 * (x * y).sum() / den)


def emulated_reference(
    torch: Any, dist: Any, layer: Any, inputs: dict, clamp: float, h_quant: str = "static"
) -> Any:
    """FP32 output of this rank's tokens with the kernel's roundings (module doc).
    ``h_quant``: how the SwiGLU output is quantized to NVFP4 before GEMM2: ``static``
    (per-expert factor ``layer.h_scale``, top-k weight after GEMM2; the neo/P kernels),
    ``static_wf1`` (top-k weight applied before the quantization), ``dynamic`` (a
    per-row factor amax / (6 * 448)) or ``none`` (H kept in FP32)."""
    xq, xsf, rs = inputs["xq"], inputs["xsf"], inputs["rs"]
    num_tokens, hidden = inputs["x"].shape
    world, local, inter = layer.world_size, layer.local_experts, layer.intermediate
    x = nvfp4_dequant(xq, xsf, rs)
    # Ranks may hold different counts (a ragged split): every rank's rows are
    # padded to the largest count with rows routed nowhere (id -1), so the
    # collectives see equal shapes, and the padding is cut off the result.
    width = torch.tensor([num_tokens], device="cuda")
    dist.all_reduce(width, op=dist.ReduceOp.MAX)
    width = int(width)

    def gather(t: Any, fill: float) -> Any:
        if t.shape[0] != width:
            padded = torch.full((width, *t.shape[1:]), fill, dtype=t.dtype, device=t.device)
            padded[: t.shape[0]] = t
            t = padded
        out = torch.empty((world * width, *t.shape[1:]), dtype=t.dtype, device=t.device)
        dist.all_gather_into_tensor(out, t.contiguous())
        return out

    all_x = gather(x, 0.0)
    all_idx = gather(inputs["topk_idx"], -1)
    all_w = gather(inputs["topk_weights"], 0.0)
    part = torch.zeros((world * width, hidden), dtype=torch.float, device="cuda")
    for e in range(local):
        rows, slots = (all_idx == layer.rank * local + e).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        w1 = nvfp4_dequant(layer.l1_q[e], layer.l1_sf[e], layer.l1_scale[e])
        w2 = nvfp4_dequant(layer.l2_q[e], layer.l2_sf[e], layer.l2_scale[e])
        a = swiglu((all_x[rows] @ w1.t()).bfloat16().float(), inter, clamp)
        wt = all_w[rows, slots].unsqueeze(1)
        if h_quant == "static_wf1":
            a = a * wt
            wt = torch.ones_like(wt)
        if h_quant in ("static", "static_wf1"):
            aq, asf = nvfp4_quant(a, layer.h_scale[e], sf_floor=_H_SF_FLOOR)
            a = nvfp4_dequant(aq, asf, layer.h_scale[e])
        elif h_quant == "dynamic":
            hs = (a.abs().amax(dim=1) / (FP4_MAX * FP8_MAX)).clamp_min(1e-12)
            aq, asf = nvfp4_quant(a, hs)
            a = nvfp4_dequant(aq, asf, hs)
        part.index_add_(0, rows, ((a @ w2.t()) * wt).bfloat16().float())
    y = torch.empty((width, hidden), dtype=torch.float, device="cuda")
    dist.reduce_scatter_tensor(y, part)
    y = y[:num_tokens]
    if layer.raw_shared is not None:
        s1, s2 = layer.raw_shared
        xs = inputs["x"].float()
        h = swiglu((xs @ s1.float().t()).bfloat16().float(), s1.shape[0] // 2, clamp)
        y += (h.bfloat16().float() @ s2.float().t()).bfloat16().float()
    shared_mx = getattr(layer, "raw_shared_mxfp8", None)
    if shared_mx is not None:
        from profiling.runners.moe.mxfp4_fused_moe_reference import quantize_dequantize_mxfp8

        s1, s2 = shared_mx
        h = swiglu((inputs["x_mx"] @ s1.t()).bfloat16().float(), s1.shape[0] // 2, clamp)
        y += (quantize_dequantize_mxfp8(torch, h) @ s2.t()).bfloat16().float()
    return y
