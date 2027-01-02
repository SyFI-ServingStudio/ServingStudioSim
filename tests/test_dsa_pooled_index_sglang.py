"""CPU checks of the SGLang pooled-key indexer runners and of their PyTorch reference."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from profiling.db.registry import find_kernel_profiler_spec
from profiling.db.table import Table
from profiling.runners.attention import dsa_pooled_index_sglang as runners
from profiling.runners.attention.dsa_persistent_topk_decode_flashinfer_radix import (
    profile_dsa_persistent_topk_decode_flashinfer_radix,
)
from profiling.runners.attention.dsa_pooled_index_sglang_reference import (
    dequantized_keys,
    pool_keys,
    pooled_logits,
    rotate_and_quantize,
)
from profiling.runners.exceptions import ProfilerNotImplemented

_LOGITS = {"num_heads": 16, "head_dim": 128, "pool_size": 4, "dtype": "fp8_e4m3"}


@pytest.mark.parametrize(
    ("kind", "backend"),
    [
        ("dsa_pooled_logits_decode", "sglang_triton"),
        ("dsa_pooled_logits_prefill", "sglang_triton"),
        ("dsa_pooled_index_cache_update", "sglang_triton"),
        ("dsa_pooled_index_cache_write", "sglang_triton"),
        ("dsa_indexer_q_rope_quant", "sglang_triton"),
        ("dsa_pooled_topk_page_table", "sglang_triton"),
        ("dsa_persistent_topk_decode", "flashinfer_radix"),
        ("logits_topk", "flashinfer_unsorted"),
    ],
)
def test_each_backend_runs_in_the_image_that_has_its_kernel(kind: str, backend: str) -> None:
    spec = find_kernel_profiler_spec(kind, backend)
    assert spec.subprocess_env == "sglang_hy41_env"
    assert spec.runner_ref.load() is not None
    assert Table(spec, Path("unused")).args_columns


def test_scores_read_every_fourth_slot_of_scattered_pages() -> None:
    # Defect caught: a reference that walks consecutive slots, or pages in cache order.
    cache = torch.zeros(3, 64 * 132, dtype=torch.uint8)
    pages = torch.tensor([2, 0], dtype=torch.int32)
    one = torch.ones(1).to(torch.float8_e4m3fn).view(torch.uint8)
    cache[:, 64 * 128 :].view(torch.float32).fill_(1.0)
    cache[2, 4 * 128] = one  # pool 1: page 2, slot 4, element 0
    cache[0, 0] = one  # pool 16: page 0, slot 0
    cache[0, 64 * 128 : 64 * 128 + 4].view(torch.float32).fill_(3.0)
    query = torch.zeros(2, 128)
    query[0, 0], query[1, 0] = 2.0, -5.0  # the second head is negative and counts nothing
    got = pooled_logits(torch, query, torch.tensor([0.5, 9.0]), cache, pages, 17)
    want = torch.zeros(17)
    want[1], want[16] = 1.0, 3.0
    assert torch.equal(got, want)
    assert dequantized_keys(torch, cache, torch.tensor([0]))[0, 0] == 3.0


def test_rotation_keeps_the_length_and_position_zero_only_reorders() -> None:
    # Defect caught: an unscaled Hadamard matrix, or RoPE on the wrong half.
    x = torch.randn(4, 128, generator=torch.Generator().manual_seed(0)).bfloat16().float()
    freq = torch.ones(32)
    at_zero, scale = rotate_and_quantize(torch, x, torch.zeros(4), freq)
    at_nine, _ = rotate_and_quantize(torch, x, torch.full((4,), 9.0), freq)
    length = (at_zero * scale[:, None]).norm(dim=1)
    torch.testing.assert_close(length, x.norm(dim=1), rtol=0.02, atol=0)
    assert torch.equal(torch.log2(scale), torch.log2(scale).round())
    assert not torch.equal(at_zero, at_nine)
    x[:, 64:] = 0
    still, _ = rotate_and_quantize(torch, x, torch.full((4,), 9.0), freq)
    unturned, _ = rotate_and_quantize(torch, x, torch.zeros(4), freq)
    assert torch.equal(still, unturned)


def test_equal_scores_pool_to_the_mean_of_the_values() -> None:
    # Defect caught: a softmax over the elements instead of over the tokens of a pool.
    raw = torch.randn(2, 4, 128, generator=torch.Generator().manual_seed(0))
    plain = {"wv_t": torch.eye(128), "wg_t": torch.zeros(128, 128), "ape": torch.zeros(4, 128)}
    norm = {"key_norm": torch.ones(128), "inv_freq": torch.ones(32), "eps": 1e-6}
    first = torch.tensor([0, 4])
    got = pool_keys(torch, raw, first, **plain, **norm)
    mean = raw.mean(1, keepdim=True).expand(-1, 4, -1)
    torch.testing.assert_close(got, pool_keys(torch, mean, first, **plain, **norm))


def test_shapes_the_kernels_are_not_compiled_for_are_refused() -> None:
    decode = runners.profile_dsa_pooled_logits_decode_sglang_triton
    with pytest.raises(ProfilerNotImplemented, match="head_dim=128"):
        decode(batch_size=1, prefix_len=64, next_n=8, **{**_LOGITS, "head_dim": 64})
    with pytest.raises(ValueError):
        decode(batch_size=0, prefix_len=64, next_n=8, **_LOGITS)
    with pytest.raises(ValueError, match="prefix_len"):
        runners.profile_dsa_pooled_logits_prefill_sglang_triton(
            num_queries=8, prefix_len=-1, **_LOGITS
        )
    with pytest.raises(ValueError, match="cannot hold"):
        runners.profile_dsa_pooled_index_cache_update_sglang_triton(
            num_requests=1,
            next_n=16,
            pool_size=4,
            tail_ring=16,
            index_dim=128,
            block_size=16,
            input_dtype="bf16",
            cache_dtype="fp8_e4m3",
        )


def test_the_radix_top_k_takes_a_k_that_vllm_does_not() -> None:
    args = {
        "batch_size": 1,
        "context_len": 64,
        "next_n": 8,
        "max_model_len": 1024,
        "logits_row_stride": 1024,
        "logits_dtype": "bf16",
        "index_dtype": "int32",
        "context_mode": "uniform_random",
    }
    # 511 passes the check of top_k and the call stops at the dtype.
    with pytest.raises((ValueError, ProfilerNotImplemented), match="dtype"):
        profile_dsa_persistent_topk_decode_flashinfer_radix(top_k=511, **args)
