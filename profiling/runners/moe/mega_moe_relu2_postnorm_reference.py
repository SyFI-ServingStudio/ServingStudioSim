"""Torch reference for the non-gated ReLU² + post-expert RMSNorm fused EP MoE layer.

Independent of DeepGEMM: takes dequantized FP32 routed weights (non-gated L1 of
shape ``[E_local, I, H]`` and L2 of shape ``[E_local, H, I]``), per-expert FP32
output RMSNorm scales ``[E_local, H]``, and optional BF16/FP32 shared expert
weights (``[S_I, H]``, ``[H, S_I]``) with shared RMSNorm scale ``[H]``.

For every token:

    routed_e(x) = rms_norm(q8(relu(x @ l1_e.T)^2) @ l2_e.T, eps) * scale_e
    shared(x)   = rms_norm((relu(x_bf16 @ s1.T)^2) @ s2.T, eps) * scale_shared
    y = sum_k w_k * routed_{e_k}(x) + shared(x)

where ``q8`` is the OCP MXFP8 round-trip the kernel applies to the routed L2
input, ``rms_norm(v, eps) = v * rsqrt(mean(v^2, dim=-1, keepdim=True) + eps)``,
and routing weights ``w_k`` are applied *after* the per-expert RMSNorm.
``expert_partial`` evaluates only the slots owned by one EP rank so the runner
all-reduces partials across ranks.
"""

from __future__ import annotations

from typing import Any

from profiling.runners.moe.mxfp4_fused_moe_reference import quantize_dequantize_mxfp8


def relu2(torch: Any, x: Any) -> Any:
    """Non-gated squared ReLU: ``relu(x)^2``."""
    return torch.nn.functional.relu(x).square()


def rms_norm(torch: Any, x: Any, scale: Any, eps: float) -> Any:
    """FP32 RMSNorm along the last dimension followed by elementwise ``scale``."""
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + eps)
    return x_f32 * inv_rms * scale.float()


def expert_partial(
    torch: Any,
    x: Any,
    topk_idx: Any,
    topk_weights: Any,
    l1: Any,
    l2: Any,
    post_norm_scales: Any,
    first_slot: int,
    eps: float,
) -> Any:
    """Contribution of slots ``[first_slot, first_slot + len(l1))`` to every token.

    ``x`` [T, H] fp32, ``topk_idx`` [T, K] global slot ids, ``topk_weights``
    [T, K], ``l1`` [E_local, I, H], ``l2`` [E_local, H, I],
    ``post_norm_scales`` [E_local, H] fp32.
    """
    out = torch.zeros_like(x, dtype=torch.float32)
    for local in range(l1.shape[0]):
        token, choice = (topk_idx == first_slot + local).nonzero(as_tuple=True)
        if token.numel() == 0:
            continue
        act = relu2(torch, x[token].float() @ l1[local].float().T)
        down = quantize_dequantize_mxfp8(torch, act) @ l2[local].float().T
        normed = rms_norm(torch, down, post_norm_scales[local], eps)
        scale = topk_weights[token, choice].float().unsqueeze(-1)
        out.index_add_(0, token, normed * scale)
    return out


def shared_experts(
    torch: Any,
    x_bf16: Any,
    l1: Any,
    l2: Any,
    post_norm_scale: Any,
    eps: float,
) -> Any:
    """Fused BF16 non-gated ReLU² shared expert with FP32 output RMSNorm.

    ``x_bf16`` [T, H] bf16/fp32, ``l1`` [S_I, H], ``l2`` [H, S_I],
    ``post_norm_scale`` [H] fp32.
    """
    act = relu2(torch, x_bf16.float() @ l1.float().T)
    down = act @ l2.float().T
    return rms_norm(torch, down, post_norm_scale, eps)
