import pytest

from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.attention.attention_state_merge_vllm import (
    logical_bytes,
    profile_attention_state_merge_vllm_triton,
)
from profiling.runners.exceptions import ProfilerNotImplemented


def test_bytes_count_two_inputs_one_output_and_both_lses():
    assert logical_bytes(3, 64, 512) == 3 * 64 * (6 * 512 + 8)


def test_registered_and_rejects_what_the_kernel_does_not_take():
    assert find_kernel_profiler_spec("attention_state_merge", "vllm_triton").table_name
    with pytest.raises(ProfilerNotImplemented, match="power-of-two"):
        profile_attention_state_merge_vllm_triton(1, 64, 500, "bf16")
    with pytest.raises(ProfilerNotImplemented, match="bf16"):
        profile_attention_state_merge_vllm_triton(1, 64, 512, "fp8_e4m3")
