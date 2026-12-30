"""CPU checks of the SGLang mHC, Engram and CUTLASS MXFP4 MoE backends."""

import pytest

from profiling.runners.embedding import engram_sglang
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.mhc import mhc_sglang
from profiling.runners.moe import mxfp4_mxfp8_cutlass_fused_moe as moe

_LOOKUP = dict(
    num_tokens=8,
    local_heads=24,
    head_dim=256,
    quant_block_size=32,
    table_rows=4_000_000,
    weight_dtype="fp8_e4m3",
)


@pytest.mark.parametrize("residency", ["host_uva", "device"])
def test_shared_table_lookup_rejects_the_other_residencies(residency: str) -> None:
    # Defect caught: timing vLLM's private host table, or HBM, under a backend whose
    # engine reads one table shared by every rank of the host.
    with pytest.raises(ValueError, match="host_shared_huge"):
        engram_sglang.profile_engram_lookup_sglang_triton(**_LOOKUP, residency=residency)


def test_combine_rejects_the_geometry_sglang_runs_as_two_launches() -> None:
    with pytest.raises(ProfilerNotImplemented, match="hidden 5120"):
        mhc_sglang.profile_mhc_combine_rms_norm_sglang_triton(8, 4096, 4, "bf16")


def _moe_args(**changes: object) -> dict[str, object]:
    return {
        "num_tokens": 4,
        "hidden_size": 5120,
        "intermediate_size": 2304,
        "num_experts": 8,
        "num_local_experts": 2,
        "top_k": 2,
        "input_dtype": "bf16",
        "weight_format": "mxfp4_e2m1",
        "group_size": 32,
        "routing_method": "precomputed_dsv4",
        "n_group": 1,
        "topk_group": 1,
        "routed_scaling_numerator": 1,
        "routed_scaling_denominator": 1,
        "per_expert_batches": (1,) * 8,
        "gated_activation": None,
        **changes,
    }


def test_moe_accepts_the_served_shape() -> None:
    assert "gated_activation" not in moe._validate_args(**_moe_args())


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"gated_activation": "situ:beta=1,linear_beta=1"}, ProfilerNotImplemented),
        # The routed scale is already in the top-k weights; a second one would be priced here.
        ({"routed_scaling_numerator": 5, "routed_scaling_denominator": 2}, ValueError),
        ({"routing_method": "deepseek_v3"}, ValueError),
        ({"weight_format": "nvfp4_e2m1"}, ValueError),
    ],
)
def test_moe_rejects_what_the_call_does_not_run(
    changes: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        moe._validate_args(**_moe_args(**changes))
