"""SGLang's NVFP4 expert call and the static-scale quantizer before it (no GPU)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.moe import nvfp4_fused_moe_sglang as runner
from profiling.runners.nvfp4_reference import decode, round_to_nvfp4


def _spec(**overrides: object) -> dict:
    spec = {
        "num_tokens": 8,
        "hidden_size": 256,
        "intermediate_size": 64,
        "num_experts": 4,
        "num_local_experts": 4,
        "top_k": 2,
        "input_dtype": "bf16",
        "weight_format": "nvfp4_e2m1",
        "group_size": 16,
        "routing_method": "deepseek_v3",
        "n_group": 1,
        "topk_group": 1,
        "routed_scaling_numerator": 1999,
        "routed_scaling_denominator": 500,
        "per_expert_batches": (4, 4, 4, 4),
    }
    return {**spec, **overrides}


@pytest.mark.parametrize(
    ("kind", "backend", "compute"),
    [
        ("nvfp4_fused_moe", "flashinfer_trtllm_sm100_sglang", DType.NVFP4_E2M1),
        ("nvfp4_quant", "flashinfer_cutedsl_static_scale", DType.BF16),
    ],
)
def test_the_rows_run_in_the_image_that_serves_them(kind, backend, compute) -> None:
    spec = find_kernel_profiler_spec(kind, backend)
    assert spec.subprocess_env == "sglang_hy41_env"
    assert spec.supports.compute == frozenset({compute})
    assert spec.runner_ref.load() is not None


@pytest.mark.parametrize(
    "override",
    [{"routing_method": "minimax2"}, {"gated_activation": "situ:beta=1,linear_beta=1"}],
)
def test_a_call_the_runner_does_not_make_is_refused(override) -> None:
    with pytest.raises(ProfilerNotImplemented, match="deepseek_v3 routing and SwiGLU"):
        runner.profile_nvfp4_fused_moe_sglang_sm100(**_spec(**override))


@pytest.mark.parametrize(
    ("num_tokens", "tune_max", "pdl"),
    [(8, 8, True), (1219, 2048, True), (8192, 8192, True), (8193, 16384, False)],
)
def test_the_launch_follows_the_token_count(monkeypatch, num_tokens, tune_max, pdl) -> None:
    seen: dict = {}

    def call(**kwargs):
        seen.update(kwargs)
        return ["out"]

    monkeypatch.setitem(
        sys.modules, "flashinfer.fused_moe", SimpleNamespace(trtllm_fp4_block_scale_moe=call)
    )
    experts = SimpleNamespace(
        **dict.fromkeys(
            ("w1", "s1", "w2", "s2", "output1_scale", "output1_gate_scale", "output2_scale")
        )
    )
    codes = torch.empty(num_tokens, 0)
    assert runner._launch(experts, _spec(), "clamp", codes, None, None, None, None) == "out"
    assert (seen["tune_max_num_tokens"], seen["enable_pdl"]) == (tune_max, pdl)
    assert seen["gemm1_clamp_limit"] == "clamp"
    assert seen["do_finalize"] and seen["routed_scaling_factor"] == 3.998


def test_the_counts_move_only_among_the_local_experts() -> None:
    counts = (*range(32, 0, -1), 7, 9)
    spread = runner._spread_over_experts(counts, 32)
    assert spread[:32] != counts[:32] and sorted(spread[:32]) == sorted(counts[:32])
    assert spread[32:] == (7, 9)
    assert spread == runner._spread_over_experts(counts, 32)


def test_nvfp4_codes_round_trip() -> None:
    # Codes 1 (0.5) and 15 (-6.0) in one byte, the even element in the low half.
    codes = torch.full((1, 8), 1 | 15 << 4, dtype=torch.uint8)
    values = decode(torch, codes, torch.tensor([[2.0]]))
    assert values.tolist() == [[1.0, -12.0] * 8]
    assert torch.equal(round_to_nvfp4(torch, values), values)
    nudged = values * torch.tensor([1.1, 1.0] * 8)
    assert torch.equal(round_to_nvfp4(torch, nudged), values)


def test_the_reference_clamps_the_gate_and_the_up_half() -> None:
    # One expert whose GEMM1 gives up = gate = 24 for every token: both are cut to 10.
    args = _spec(hidden_size=16, intermediate_size=16, num_experts=2, num_local_experts=1, top_k=1)
    ones = torch.full((1, 16, 8), 2 | 2 << 4, dtype=torch.uint8)  # every element 1.0
    unit = torch.ones(1, 16, 1)
    experts = SimpleNamespace(
        output1_scale=torch.ones(1), output1_gate_scale=torch.ones(1), output2_scale=torch.ones(1)
    )
    weights = (ones.repeat(1, 2, 1), ones, unit.repeat(1, 2, 1), unit)
    hidden, scale = ones[0, :1].squeeze(0), torch.tensor([1.5])
    logits = torch.tensor([8.0, -8.0])
    out = runner._reference(torch, hidden, scale, logits, experts, weights, args)
    # silu(10) * 10 = 99.995; NVFP4 holds it as 6 x 16; 16 such elements, routed scale 3.998.
    assert out == pytest.approx(torch.full((16,), 16 * 96 * 3.998).tolist())
    # An expert on another rank adds nothing.
    assert not runner._reference(torch, hidden, scale, -logits, experts, weights, args).any()
