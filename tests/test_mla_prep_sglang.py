import pytest

from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.attention import mla_prep_sglang as prep
from profiling.runners.attention.dsa_sparse_mla_attention_sglang import (
    padded_heads,
    profile_dsa_sparse_mla_attention_sglang_flashmla_bf16,
)
from profiling.runners.exceptions import ProfilerNotImplemented


@pytest.mark.parametrize(
    "kind, backend",
    [
        ("dsa_sparse_mla_attention", "sglang_flashmla_bf16"),
        ("q_kv_rms_norm", "sglang_jit"),
        ("mla_rope_cache_write_query_concat", "sglang_jit"),
        ("mla_cache_append", "sglang_jit"),
    ],
)
def test_backends_run_in_the_image_that_has_them(kind, backend):
    spec = find_kernel_profiler_spec(kind, backend)
    assert spec.subprocess_env == "sglang_hy41_env"
    assert spec.runner_ref.load() is not None


def test_shapes_the_kernels_are_not_compiled_for_are_refused():
    append = dict(num_tokens=8, kv_lora_rank=512, rope_dim=64, block_size=64, kv_dtype="bf16")
    refused = [
        lambda: prep.profile_q_kv_rms_norm_sglang_jit(8, 2048, 512, 1e-6, "bf16"),
        lambda: prep.profile_mla_rope_cache_write_query_concat_sglang_jit(8, 32, 512, 0, "bf16"),
        lambda: prep.profile_mla_cache_append_sglang_jit(
            **append, input_dtype="fp8_e4m3", cache_format="plain"
        ),
    ]
    for call in refused:
        with pytest.raises((ProfilerNotImplemented, ValueError)):
            call()


@pytest.mark.parametrize(
    "num_heads, selected_k",
    [
        (48, 2048),  # between the small-heads kernel's 32 and the 64 that pad to 128
        (64, 2112),  # 128-head FlashMLA scans 128 slots at a time
        (32, 64),  # the small-heads dispatch starts at 128 slots
    ],
)
def test_attention_refuses_what_sglang_cannot_pass_to_flashmla(num_heads, selected_k):
    with pytest.raises(ProfilerNotImplemented):
        profile_dsa_sparse_mla_attention_sglang_flashmla_bf16(
            num_queries=8,
            num_cache_tokens=4096,
            num_heads=num_heads,
            num_kv_heads=1,
            selected_k=selected_k,
            latent_dim=512,
            rope_dim=64,
            value_dim=512,
            softmax_scale=0.0625,
            q_dtype="bf16",
            cache_dtype="bf16",
            index_dtype="int32",
            output_dtype="bf16",
            valid_counts=f"u:{selected_k}x8",
            index_distribution="recent_contiguous",
            cache_layout="token_major_mqa_bf16_latent_rope",
        )


def test_query_padding():
    assert [padded_heads(heads) for heads in (8, 16, 32, 64, 128)] == [64, 64, 64, 128, 128]
