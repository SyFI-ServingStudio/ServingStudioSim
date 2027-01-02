"""SGLang's RoPE on the end of every head (``rope_rotate``).

Backend ``sglang_jit`` is the rotation of the DeepSeek V4 path:
``fused_rope_inplace(x[..., -rope_dim:], None, freqs, positions, inverse=...)``
(``kernels/ops/attention/dsv4/norm_rope.py``), both ways:

- forward on a query (``_compute_q_b`` of ``srt/models/deepseek_v4.py``). When the attention
  kernel wants more heads than the rank has, ``_compute_q`` of ``deepseek_v4_dspark.py`` then
  copies the query into the first heads of a padded one, a second launch. ``output_heads``
  above ``num_heads`` is that case;
- inverse on the attention's output, whose padded heads stay between the rows: ``output_heads``
  is the row stride.

Backend ``sglang_fused_rope`` is the rotation of the general MLA path, as ``prepare_mla_qkv``
(``srt/models/deepseek_common/attention_forward_methods/forward_mla.py``) calls it:
``apply_rope_with_cos_sin_cache_inplace`` on the query heads and the row's one key head.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import (
    expect_close,
    generator,
    positive_ints,
    profile_call,
    rope_table,
    rotate_tail,
)

_BACKEND = "rope_rotate:sglang_jit"
_FUSED_ROPE = "rope_rotate:sglang_fused_rope"


def profile_rope_rotate_sglang_jit(
    num_tokens: int,
    num_heads: int,
    output_heads: int,
    head_dim: int,
    rope_dim: int,
    inverse: bool,
    dtype: DType | str,
) -> ComputeMetrics:
    positive_ints(
        _BACKEND,
        num_tokens=num_tokens,
        num_heads=num_heads,
        output_heads=output_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
    )
    if output_heads < num_heads or rope_dim > head_dim or rope_dim % 2:
        raise ValueError(
            f"{_BACKEND}: {num_heads}/{output_heads} heads, RoPE {rope_dim} of {head_dim}"
        )
    if type(inverse) is not bool:
        raise ValueError(f"{_BACKEND}: inverse must be a bool, got {inverse!r}")
    if DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{_BACKEND} rotates bf16 heads, not {dtype}")

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace

        g = generator(torch)
        heads = torch.randn(num_tokens, num_heads, head_dim, device="cuda", generator=g).bfloat16()
        shape = (num_tokens, output_heads, head_dim)
        padded = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
        out = padded[:, :num_heads]
        copies = output_heads > num_heads and not inverse
        # The rotation is in place, so later calls turn it further; the time stays the same.
        rotated = heads.clone() if copies else out
        rotated.copy_(heads)
        freqs = rope_table(torch, num_tokens, rope_dim)
        positions = torch.arange(num_tokens, device="cuda")

        def call() -> None:
            fused_rope_inplace(rotated[..., -rope_dim:], None, freqs, positions, inverse=inverse)
            if copies:
                out.copy_(rotated)

        call()
        expect_close(_BACKEND, "the heads", out, rotate_tail(torch, heads, freqs, inverse=inverse))
        if bool(padded[:, num_heads:].any()):
            raise KernelLaunchFailed(f"{_BACKEND}: the call wrote a head past num_heads")
        moved = rope_dim + (head_dim if copies else 0)
        return call, 2 * 2 * num_tokens * num_heads * moved

    return profile_call(_BACKEND, prepare)


def profile_rope_rotate_sglang_fused_rope(
    num_tokens: int,
    num_heads: int,
    output_heads: int,
    head_dim: int,
    rope_dim: int,
    inverse: bool,
    dtype: DType | str,
) -> ComputeMetrics:
    positive_ints(
        _FUSED_ROPE,
        num_tokens=num_tokens,
        num_heads=num_heads,
        output_heads=output_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
    )
    if rope_dim > head_dim or rope_dim % 2:
        raise ValueError(f"{_FUSED_ROPE}: RoPE {rope_dim} of {head_dim}")
    if output_heads != num_heads or inverse is not False:
        raise ProfilerNotImplemented(
            f"{_FUSED_ROPE} turns a query in place, forward: got {num_heads}/{output_heads} heads, "
            f"inverse {inverse!r}"
        )
    if DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{_FUSED_ROPE} rotates bf16 heads, not {dtype}")

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.rope import apply_rope_with_cos_sin_cache_inplace

        g = generator(torch)
        heads = torch.randn(num_tokens, num_heads, head_dim, device="cuda", generator=g).bfloat16()
        key = torch.randn(num_tokens, 1, rope_dim, device="cuda", generator=g).bfloat16()
        # The rotation is in place, so later calls turn them further; the time stays the same.
        rotated, rotated_key = heads.clone(), key.clone()
        freqs = rope_table(torch, num_tokens, rope_dim)
        cos_sin = torch.cat([freqs.real, freqs.imag], dim=-1)
        positions = torch.arange(num_tokens, device="cuda")

        def call() -> None:
            apply_rope_with_cos_sin_cache_inplace(
                rotated[..., -rope_dim:], rotated_key, cos_sin, positions, is_neox=False
            )

        call()
        for what, got, x in (("the heads", rotated, heads), ("the key", rotated_key, key)):
            expect_close(_FUSED_ROPE, what, got, rotate_tail(torch, x, freqs))
        return call, 2 * 2 * num_tokens * (num_heads + 1) * rope_dim

    return profile_call(_FUSED_ROPE, prepare)


__all__ = ["profile_rope_rotate_sglang_fused_rope", "profile_rope_rotate_sglang_jit"]
