"""FFN specs — one file per mechanism (dense today; MoE / shared-expert future)."""

from .dense import DenseNonGated, DenseSwiGLU
from .moe import MoE

__all__ = ["DenseNonGated", "DenseSwiGLU", "MoE"]
