import pytest

from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.attention import mla_token_ops_vllm as ops
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.moe.moe_nvfp4_input_staging_vllm import (
    logical_bytes,
    profile_moe_nvfp4_input_staging,
)


@pytest.mark.parametrize(
    "kind, backend",
    [
        ("batched_gemm_group_fp8_quant", "vllm_cutedsl"),
        ("mla_query_rope_fp8_quant", "vllm_cutedsl"),
        ("mla_norm_rope_cache_write", "vllm_triton"),
        ("moe_nvfp4_input_staging", "vllm_triton"),
    ],
)
def test_kinds_run_in_the_nightly_image_with_their_runner(kind, backend):
    spec = find_kernel_profiler_spec(kind, backend)
    assert spec.subprocess_env == "vllm_nightly_env"
    module = __import__(spec.runner_ref.module_name, fromlist=["_"])
    assert callable(getattr(module, spec.runner_ref.function_name))


def test_shapes_the_kernels_do_not_take_are_refused():
    refused = [
        lambda: ops.profile_batched_gemm_group_fp8_quant(64, 4, 128, 512, "bf16"),
        lambda: ops.profile_mla_query_rope_fp8_quant(1, 64, 512, 64, 32, 0),
        # One launch does one half, never both.
        lambda: ops.profile_mla_norm_rope_cache_write(1, 2048, 512, 64, "nvfp4_e2m1"),
        lambda: ops.profile_mla_norm_rope_cache_write(1, 2048, 0, 0, "fp8_e4m3"),
        lambda: profile_moe_nvfp4_input_staging(1, 6144, 8, 32, "bf16"),
    ]
    for call in refused:
        with pytest.raises(ProfilerNotImplemented):
            call()


def test_staging_bytes_add_the_shared_copy():
    plain = logical_bytes(2, 6144, 8, 32, "none")
    assert plain == 2 * (12288 + 3072 + 384 + 4 + 128) + 256
    assert logical_bytes(2, 6144, 8, 32, "mxfp8_e4m3") - plain == 2 * (6144 + 192)
