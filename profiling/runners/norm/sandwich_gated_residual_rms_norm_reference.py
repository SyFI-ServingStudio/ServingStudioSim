"""Independent PyTorch fp32 reference and acceptance check for sandwich gated residual RMSNorm."""

from __future__ import annotations

from typing import Any

RESIDUAL_RTOL = 1e-4
RESIDUAL_ATOL = 1e-4
NEXT_INPUT_RTOL = 2e-2
NEXT_INPUT_ATOL = 2e-2


def sandwich_gated_residual_rms_norm_reference(
    torch: Any,
    branch: Any,
    residual: Any,
    post_weight: Any,
    branch_coef: Any,
    residual_coef: Any,
    next_weight: Any,
    eps: float,
    shared: Any | None = None,
    shared_scale: Any | None = None,
) -> tuple[Any, Any]:
    """Compute ``(residual_out, next_input)`` in fp32 matching the fused Triton kernel.

    Semantics per row:
    1. If ``shared`` is provided, RMS-normalize ``shared`` with ``shared_scale``
       in fp32, round to ``branch.dtype``, add to ``branch``, and round to
       ``branch.dtype``.
    2. Apply post-RMSNorm with ``post_weight`` in fp32.
    3. Compute ``residual_out = branch_coef * branch + residual_coef * residual``
       in fp32.
    4. Apply pre-RMSNorm to ``residual_out`` with ``next_weight`` in fp32 and
       cast to ``branch.dtype``.
    """
    b = branch.float()
    if shared is not None:
        if shared_scale is None:
            raise ValueError("shared_scale must be provided when shared is not None")
        s = shared.float()
        s_rms = torch.sqrt(s.square().mean(-1, keepdim=True) + eps)
        s_normed = (s / s_rms * shared_scale.float()).to(branch.dtype).float()
        b = (b + s_normed).to(branch.dtype).float()

    post_rstd = torch.rsqrt(b.square().mean(-1, keepdim=True) + eps)
    b_post = b * post_rstd * post_weight.float()

    res_out = branch_coef.float() * b_post + residual_coef.float() * residual.float()

    next_rstd = torch.rsqrt(res_out.square().mean(-1, keepdim=True) + eps)
    next_in = (res_out * next_rstd * next_weight.float()).to(branch.dtype)
    return res_out.to(residual.dtype), next_in


def check_sandwich_gated_residual_rms_norm(
    torch: Any,
    actual_residual_out: Any,
    actual_next_input: Any,
    expected_residual_out: Any,
    expected_next_input: Any,
) -> None:
    """Verify kernel outputs against the independent PyTorch fp32 reference."""
    if actual_residual_out.dtype != expected_residual_out.dtype:
        raise AssertionError(
            f"residual_out dtype mismatch: got {actual_residual_out.dtype}, "
            f"expected {expected_residual_out.dtype}"
        )
    if actual_next_input.dtype != expected_next_input.dtype:
        raise AssertionError(
            f"next_input dtype mismatch: got {actual_next_input.dtype}, "
            f"expected {expected_next_input.dtype}"
        )
    if actual_residual_out.shape != expected_residual_out.shape:
        raise AssertionError(
            f"residual_out shape mismatch: got {tuple(actual_residual_out.shape)}, "
            f"expected {tuple(expected_residual_out.shape)}"
        )
    if actual_next_input.shape != expected_next_input.shape:
        raise AssertionError(
            f"next_input shape mismatch: got {tuple(actual_next_input.shape)}, "
            f"expected {tuple(expected_next_input.shape)}"
        )
    if not torch.isfinite(actual_residual_out).all():
        raise AssertionError("residual_out contains non-finite values")
    if not torch.isfinite(actual_next_input).all():
        raise AssertionError("next_input contains non-finite values")

    if not torch.allclose(
        actual_residual_out.float(),
        expected_residual_out.float(),
        rtol=RESIDUAL_RTOL,
        atol=RESIDUAL_ATOL,
    ):
        max_diff = float(
            (actual_residual_out.float() - expected_residual_out.float()).abs().max().item()
        )
        raise AssertionError(
            f"residual_out differs from reference (max abs diff {max_diff:.3e} > "
            f"rtol={RESIDUAL_RTOL}, atol={RESIDUAL_ATOL})"
        )

    if not torch.allclose(
        actual_next_input.float(),
        expected_next_input.float(),
        rtol=NEXT_INPUT_RTOL,
        atol=NEXT_INPUT_ATOL,
    ):
        max_diff = float(
            (actual_next_input.float() - expected_next_input.float()).abs().max().item()
        )
        raise AssertionError(
            f"next_input differs from reference (max abs diff {max_diff:.3e} > "
            f"rtol={NEXT_INPUT_RTOL}, atol={NEXT_INPUT_ATOL})"
        )


__all__ = [
    "NEXT_INPUT_ATOL",
    "NEXT_INPUT_RTOL",
    "RESIDUAL_ATOL",
    "RESIDUAL_RTOL",
    "check_sandwich_gated_residual_rms_norm",
    "sandwich_gated_residual_rms_norm_reference",
]
