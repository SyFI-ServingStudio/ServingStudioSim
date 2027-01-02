"""NVFP4 in plain PyTorch: what the packed codes mean, and how a tensor is rounded to them."""

from __future__ import annotations

from typing import Any

GROUP_SIZE = 16
# The magnitudes of the eight E2M1 codes; bit 3 is the sign.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode(torch: Any, codes: Any, scales: Any) -> Any:
    """FP4 pairs, the even element in the low half of the byte, times their groups' scales."""
    values = torch.tensor(_E2M1 + tuple(-value for value in _E2M1), device=codes.device)
    elements = values[torch.stack([codes & 15, codes >> 4], dim=-1).flatten(-2).int()]
    return elements * scales.float().repeat_interleave(GROUP_SIZE, dim=-1)


def round_to_nvfp4(torch: Any, x: Any) -> Any:
    """``x`` after NVFP4 with a global scale of 1, in FP32."""
    groups = x.float().unflatten(-1, (-1, GROUP_SIZE))
    scale = (groups.abs().amax(-1, keepdim=True) / _E2M1[-1]).to(torch.float8_e4m3fn).float()
    values = torch.tensor(_E2M1, device=x.device)
    magnitude = (groups.abs() / scale.clamp_min(1e-30))[..., None]
    nearest = values[(magnitude - values).abs().argmin(-1)]
    return (nearest.copysign(groups) * scale).flatten(-2)


__all__ = ["decode", "round_to_nvfp4"]
