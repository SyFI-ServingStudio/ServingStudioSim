import pytest
import torch

from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.attention.dsa_mqa_logits_prefill import _build_operands
from profiling.runners.attention.dsa_mqa_topk_prefill_vllm import (
    check_selection,
    profile_dsa_mqa_topk_prefill,
    visible_keys,
)
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented


def test_backend_runs_in_the_nightly_image():
    spec = find_kernel_profiler_spec("dsa_mqa_topk_prefill", "vllm_cuda")
    assert spec.subprocess_env == "vllm_nightly_env"
    assert spec.runner_ref.load() is profile_dsa_mqa_topk_prefill


def test_visible_keys_sums_the_causal_tail():
    assert visible_keys(3, 10) == 8 + 9 + 10
    assert visible_keys(4, 4) == 1 + 2 + 3 + 4


def test_the_check_takes_the_exact_top_k_and_nothing_else():
    operands = _build_operands(
        torch, num_queries=4, num_keys=64, num_heads=32, head_dim=128, device="cpu"
    )
    dots = torch.einsum("qhd,kd->qhk", operands.q.float(), operands.k.float()).relu()
    scores = torch.einsum("qhk,qh->qk", dots, operands.weights) * operands.k_scale
    selected = scores.masked_fill(~operands.valid_mask, -torch.inf).topk(16).indices.int()
    check_selection(torch, operands, selected, [0, 1, 2, 3])

    wrong = selected.clone()
    wrong[2, 0] = scores[2, :63].argmin()
    with pytest.raises(AssertionError):
        check_selection(torch, operands, wrong, [2])
    wrong[2, 0] = wrong[2, 1]
    with pytest.raises(KernelLaunchFailed):
        check_selection(torch, operands, wrong, [2])


@pytest.mark.parametrize(
    "args",
    [
        (8, 4, 32, 128, 2048, "fp8_e4m3"),
        (8, (1 << 20) + 1, 32, 128, 2048, "fp8_e4m3"),
        (8, 65536, 16, 128, 2048, "fp8_e4m3"),
        (8, 65536, 32, 128, 256, "fp8_e4m3"),
        (8, 65536, 32, 128, 2048, "mxfp4_e2m1"),
    ],
)
def test_calls_the_kernel_does_not_take_are_refused(args):
    with pytest.raises(ProfilerNotImplemented):
        profile_dsa_mqa_topk_prefill(*args)
