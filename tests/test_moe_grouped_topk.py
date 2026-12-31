import pytest
import torch

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.moe.moe_grouped_topk_vllm import check_selection, profile_moe_grouped_topk


def test_backend_runs_in_the_nightly_image():
    spec = find_kernel_profiler_spec("moe_grouped_topk", "vllm_cuda")
    assert spec.subprocess_env == "vllm_nightly_env"
    assert spec.supports.compute == frozenset({DType.FP32})
    assert spec.runner_ref.load() is profile_moe_grouped_topk


def _check(logits, bias, ids):
    """Check a launch that selected ``ids`` and weighed them correctly."""
    chosen = logits.sigmoid().gather(1, ids)
    weights = 2.5 * chosen / chosen.sum(dim=-1, keepdim=True)
    check_selection(torch, "launch", logits, bias, weights, ids)


def test_the_bias_selects_but_does_not_weigh():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    bias = torch.tensor([0.0, 0.0, 0.0, 1.0])
    _check(logits, bias, torch.tensor([[3, 0]]))
    with pytest.raises(KernelLaunchFailed, match="below the best 2"):
        _check(logits, bias, torch.tensor([[0, 1]]))
    with pytest.raises(AssertionError):
        weights = torch.tensor([[1.25, 1.25]])
        check_selection(torch, "launch", logits, bias, weights, torch.tensor([[3, 0]]))


def test_either_expert_of_a_tie_is_right_but_not_one_twice():
    logits, bias = torch.tensor([[2.0, 1.0, 1.0, -1.0]]), torch.zeros(4)
    for last in (1, 2):
        _check(logits, bias, torch.tensor([[0, last]]))
    with pytest.raises(KernelLaunchFailed, match="twice"):
        _check(logits, bias, torch.tensor([[0, 0]]))


@pytest.mark.parametrize("args", [(0, 256, 8, "fp32"), (1, 8, 9, "fp32"), (1, 256, 8, "bf16")])
def test_other_calls_are_refused(args):
    with pytest.raises(ProfilerNotImplemented):
        profile_moe_grouped_topk(*args)
