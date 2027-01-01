"""CPU checks of SGLang's gated hyper-connection backends."""

import pytest

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.mhc import hc_gated_sglang

_STREAMS = dict(num_tokens=8, hidden_size=3072, hc_mult=4)


def test_combine_refuses_a_second_gated_output() -> None:
    # Defect caught: a sum the kernel never makes, priced as if it did.
    with pytest.raises(ProfilerNotImplemented, match="gated second one"):
        hc_gated_sglang.profile_hc_combine_sglang_triton(
            **_STREAMS, gated_addend=True, hidden_dtype="bf16"
        )


def test_boundary_refuses_other_dtypes() -> None:
    with pytest.raises(ProfilerNotImplemented, match="bf16"):
        hc_gated_sglang.profile_hc_fused_post_pre_rms_norm_sglang_auto(
            **_STREAMS, fused_post=True, hidden_dtype="fp32"
        )


def test_boundary_runs_where_the_runner_passes_the_engines_arguments() -> None:
    # Defect caught: timing on SM90, where the engine turns on other kernels of the same call.
    spec = find_kernel_profiler_spec("hc_fused_post_pre_rms_norm", "sglang_auto")
    assert spec.supports.compute == frozenset({DType.BF16})
    assert spec.supports.min_compute_capability == (10, 0)
