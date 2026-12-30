"""Independent value reference for SiLU-and-mul."""

from typing import Any


def silu_and_mul_reference(torch: Any, input_tensor: Any) -> Any:
    gate, up = input_tensor.float().chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate) * up).to(input_tensor.dtype)


def interleaved_silu_and_mul_reference(torch: Any, gate_up: Any, weights: Any = None) -> Any:
    """Rows of [g0, u0, g1, u1, ...]; ``weights`` [rows, experts] scales each expert's equal part."""
    gate, up = gate_up.float().unflatten(-1, (-1, 2)).unbind(-1)
    out = torch.nn.functional.silu(gate) * up
    if weights is not None:
        out = out * weights.repeat_interleave(out.shape[1] // weights.shape[1], dim=1)
    return out.to(gate_up.dtype)


__all__ = ["interleaved_silu_and_mul_reference", "silu_and_mul_reference"]
