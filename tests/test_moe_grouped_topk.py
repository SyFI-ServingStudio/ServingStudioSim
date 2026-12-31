import pytest
import torch

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.moe.moe_grouped_topk_vllm import profile_moe_grouped_topk, reference


def test_backend_runs_in_the_nightly_image():
    spec = find_kernel_profiler_spec("moe_grouped_topk", "vllm_cuda")
    assert spec.subprocess_env == "vllm_nightly_env"
    assert spec.supports.compute == frozenset({DType.FP32})
    assert spec.runner_ref.load() is profile_moe_grouped_topk


def test_the_bias_selects_but_does_not_weigh():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    bias = torch.tensor([0.0, 0.0, 0.0, 1.0])
    weights, ids = reference(torch, logits, bias, 2)
    assert ids.tolist() == [[0, 3]]
    chosen = logits.sigmoid()[0, [0, 3]]
    torch.testing.assert_close(weights[0], 2.5 * chosen / chosen.sum())


@pytest.mark.parametrize("args", [(0, 256, 8, "fp32"), (1, 8, 9, "fp32"), (1, 256, 8, "bf16")])
def test_other_calls_are_refused(args):
    with pytest.raises(ProfilerNotImplemented):
        profile_moe_grouped_topk(*args)
