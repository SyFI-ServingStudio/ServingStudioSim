"""The interleaved SiLU-and-mul reference and the runner's argument checks."""

import pytest
import torch

from profiling.runners.elementwise.silu_and_mul_reference import (
    interleaved_silu_and_mul_reference,
    silu_and_mul_reference,
)
from profiling.runners.elementwise.silu_and_mul_vllm_triton import (
    profile_expert_weighted_silu_and_mul_vllm_triton,
)
from profiling.runners.exceptions import ProfilerNotImplemented


def test_each_expert_part_takes_its_own_weight_and_pairs_alternate() -> None:
    halves = torch.randn(3, 16, dtype=torch.bfloat16)
    pairs = halves.unflatten(-1, (2, 8)).transpose(1, 2).flatten(1)
    plain = silu_and_mul_reference(torch, halves)

    assert torch.equal(interleaved_silu_and_mul_reference(torch, pairs), plain)
    weights = torch.tensor([[1.0, 0.0], [0.0, 2.0], [0.5, 1.0]])
    weighted = interleaved_silu_and_mul_reference(torch, pairs, weights)
    expected = torch.cat([plain[:, :4] * weights[:, :1], plain[:, 4:] * weights[:, 1:]], dim=1)
    torch.testing.assert_close(weighted, expected.to(torch.bfloat16), rtol=1e-2, atol=1e-3)


def test_runner_rejects_other_dtypes_and_empty_shapes() -> None:
    with pytest.raises(ProfilerNotImplemented):
        profile_expert_weighted_silu_and_mul_vllm_triton(8, 2, 768, "fp16")
    with pytest.raises(ValueError, match="num_experts"):
        profile_expert_weighted_silu_and_mul_vllm_triton(8, 0, 768, "bf16")
