"""CPU tests for sandwich_gated_residual_rms_norm: schema, arg validation, reference math, and checks."""

from __future__ import annotations

from dataclasses import asdict

import pytest
import torch

from profiling.db.args import DType
from profiling.db.batch import coerce_args
from profiling.db.registry import find_kernel_profiler_spec
from profiling.db.storage import args_hash
from profiling.kernels.sandwich_gated_residual_rms_norm import (
    KIND,
    SandwichGatedResidualRmsNormArgs,
)
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.norm.sandwich_gated_residual_rms_norm_reference import (
    check_sandwich_gated_residual_rms_norm,
    sandwich_gated_residual_rms_norm_reference,
)
from profiling.runners.norm.sandwich_gated_residual_rms_norm_vllm_triton import (
    _validate_args,
    logical_bytes,
    logical_flops,
)


def test_schema_coercion_and_distinct_args_hash_for_has_shared() -> None:
    # Catches schema/hash drift if has_shared or residual_dtype were dropped or
    # coerced identically across distinct configs.
    spec = find_kernel_profiler_spec(KIND, "vllm_triton")
    assert spec.args_schema is SandwichGatedResidualRmsNormArgs
    assert spec.subprocess_env == "vllm_ergo_env"  # vllm.models.ergo: the Ergo image only

    a = coerce_args(
        SandwichGatedResidualRmsNormArgs,
        {
            "m": 128,
            "hidden": 8192,
            "dtype": "bf16",
            "residual_dtype": "fp32",
            "has_shared": False,
        },
    )
    b = coerce_args(
        SandwichGatedResidualRmsNormArgs,
        {
            "m": 128,
            "hidden": 8192,
            "dtype": DType.BF16,
            "residual_dtype": DType.FP32,
            "has_shared": True,
        },
    )
    assert a.dtype is DType.BF16
    assert a.residual_dtype is DType.FP32
    assert a.has_shared is False
    assert b.has_shared is True
    col_types = {
        "m": "INTEGER",
        "hidden": "INTEGER",
        "dtype": "TEXT",
        "residual_dtype": "TEXT",
        "has_shared": "INTEGER",
    }
    assert args_hash(asdict(a), col_types) != args_hash(asdict(b), col_types)


def test_validate_args_rejects_invalid_shapes_and_unsupported_dtypes() -> None:
    # Catches invalid dimensions, bool-as-int leakage, and unsupported dtypes
    # before touching CUDA or Triton.
    assert _validate_args(64, 8192, "bf16", "fp32", False) == (
        64,
        8192,
        DType.BF16,
        DType.FP32,
        False,
    )
    assert _validate_args(1, 8192, DType.BF16, DType.FP32, True) == (
        1,
        8192,
        DType.BF16,
        DType.FP32,
        True,
    )

    with pytest.raises(ValueError, match="m"):
        _validate_args(0, 8192, "bf16", "fp32", False)
    with pytest.raises(ValueError, match="hidden"):
        _validate_args(16, -8, "bf16", "fp32", False)
    with pytest.raises(ValueError, match="m"):
        _validate_args(True, 8192, "bf16", "fp32", False)
    with pytest.raises(ValueError, match="has_shared"):
        _validate_args(16, 8192, "bf16", "fp32", 1)  # type: ignore[arg-type]

    with pytest.raises(ProfilerNotImplemented, match="bf16"):
        _validate_args(16, 8192, "fp16", "fp32", False)
    with pytest.raises(ProfilerNotImplemented, match="fp32"):
        _validate_args(16, 8192, "bf16", "bf16", False)


def _sample_inputs(has_shared: bool):
    g = torch.Generator().manual_seed(11)
    m, hidden = 4, 64
    branch = torch.randn((m, hidden), dtype=torch.bfloat16, generator=g)
    residual = torch.randn((m, hidden), dtype=torch.float32, generator=g)
    post_weight = 1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, generator=g)
    next_weight = 1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, generator=g)
    scale = torch.randn((hidden,), dtype=torch.float32, generator=g)
    branch_coef = torch.sigmoid(scale)
    residual_coef = torch.sqrt(1.0 - branch_coef * branch_coef)
    if has_shared:
        shared = torch.randn((m, hidden), dtype=torch.bfloat16, generator=g)
        shared_scale = 1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, generator=g)
    else:
        shared = None
        shared_scale = None
    return (
        branch,
        residual,
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
        shared,
        shared_scale,
    )


@pytest.mark.parametrize("has_shared", [False, True])
def test_reference_matches_step_by_step_fp32_math(has_shared: bool) -> None:
    # Catches missing bf16 intermediate rounding in the shared branch or wrong
    # norm/gating order in the reference oracle.
    eps = 1e-12
    (
        branch,
        residual,
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
        shared,
        shared_scale,
    ) = _sample_inputs(has_shared)
    branch_before = branch.clone()
    residual_before = residual.clone()

    res_out, next_in = sandwich_gated_residual_rms_norm_reference(
        torch,
        branch,
        residual,
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
        eps,
        shared=shared,
        shared_scale=shared_scale,
    )

    # Independent manual calculation matching vLLM's residual_norm_native.
    b = branch.float()
    if has_shared:
        assert shared is not None and shared_scale is not None
        s = shared.float()
        s = (s / torch.sqrt(s.square().mean(-1, keepdim=True) + eps) * shared_scale).to(
            torch.bfloat16
        ).float()
        b = (b + s).to(torch.bfloat16).float()
    b_post = torch.nn.functional.rms_norm(b, post_weight.shape, post_weight, eps)
    manual_res = branch_coef * b_post + residual_coef * residual
    manual_next = torch.nn.functional.rms_norm(
        manual_res, next_weight.shape, next_weight, eps
    ).to(torch.bfloat16)

    assert res_out.dtype == torch.float32
    assert next_in.dtype == torch.bfloat16
    assert torch.allclose(res_out, manual_res, rtol=1e-6, atol=1e-6)
    assert torch.equal(next_in, manual_next)
    assert torch.equal(branch, branch_before)
    assert torch.equal(residual, residual_before)


def test_acceptance_check_rejects_bad_residual_next_input_or_dtype() -> None:
    # Catches a permissive acceptance check that would pass corrupted outputs.
    (
        branch,
        residual,
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
        shared,
        shared_scale,
    ) = _sample_inputs(False)
    expected_res, expected_next = sandwich_gated_residual_rms_norm_reference(
        torch,
        branch,
        residual,
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
        1e-12,
        shared=shared,
        shared_scale=shared_scale,
    )
    check_sandwich_gated_residual_rms_norm(
        torch,
        expected_res.clone(),
        expected_next.clone(),
        expected_res,
        expected_next,
    )

    bad_res = expected_res.clone()
    bad_res[0, 0] += 1e-2
    with pytest.raises(AssertionError, match="residual_out"):
        check_sandwich_gated_residual_rms_norm(
            torch, bad_res, expected_next, expected_res, expected_next
        )

    bad_next = expected_next.clone()
    bad_next[0, 0] += 0.25
    with pytest.raises(AssertionError, match="next_input"):
        check_sandwich_gated_residual_rms_norm(
            torch, expected_res, bad_next, expected_res, expected_next
        )

    with pytest.raises(AssertionError, match="dtype"):
        check_sandwich_gated_residual_rms_norm(
            torch, expected_res.to(torch.bfloat16), expected_next, expected_res, expected_next
        )


def test_logical_bytes_and_flops_account_for_shared_branch() -> None:
    # Catches miscounted plane traffic when has_shared toggles on.
    no_shared_bytes = logical_bytes(128, 8192, DType.BF16, DType.FP32, False)
    with_shared_bytes = logical_bytes(128, 8192, DType.BF16, DType.FP32, True)
    # Without shared: 12*m*H + 16*H; with shared: +2*m*H (bf16 shared) + 4*H (fp32 scale).
    assert no_shared_bytes == 12 * 128 * 8192 + 16 * 8192
    assert with_shared_bytes - no_shared_bytes == 2 * 128 * 8192 + 4 * 8192
    assert logical_flops(128, 8192, True) > logical_flops(128, 8192, False)
