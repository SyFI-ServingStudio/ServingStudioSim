"""CPU checks of the fused block indexer kinds: registry, shape gates and the selection oracle."""

from __future__ import annotations

import math

import pytest
import torch

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.attention.block_indexer_q4.reference import (
    block_scores,
    check_rows,
    decode_nvfp4,
    quantize_q,
)
from profiling.runners.attention.fused_block_indexer_decode import (
    profile_persistent_prefill,
    profile_persistent_tiles,
)
from profiling.runners.attention.fused_block_indexer_msa2 import (
    profile_msa2_official_q4kv4,
    profile_msa2_official_q4kv4_prefill,
    visible_blocks,
)
from profiling.runners.exceptions import ProfilerNotImplemented

_KEY = dict(num_heads=16, head_dim=128, compress_ratio=4, block_size=16, top_k=128)


@pytest.mark.parametrize(
    ("kind", "backend", "env"),
    [
        ("fused_block_indexer_decode", "persistent_tiles", "deepinfer_env"),
        ("fused_block_indexer_decode", "msa2_official_q4kv4", "msa2_env"),
        ("fused_block_indexer_prefill", "persistent_tiles", "deepinfer_env"),
        ("fused_block_indexer_prefill", "msa2_official_q4kv4", "msa2_env"),
    ],
)
def test_backends_run_the_official_nvfp4_key_in_their_image(kind, backend, env):
    spec = find_kernel_profiler_spec(kind, backend)
    assert spec.supports.compute == frozenset({DType.NVFP4_E2M1})
    assert spec.subprocess_env == env


@pytest.mark.parametrize("profile", [profile_persistent_tiles, profile_msa2_official_q4kv4])
@pytest.mark.parametrize(
    ("page_size", "dtype"), [(64, "mxfp4_e2m1"), (64, "nvfp4_e2m1"), (32, "mxfp4_e2m1")]
)
def test_decode_takes_only_the_official_key(profile, page_size, dtype):
    # Another key's timings must not be filed under this one.
    with pytest.raises(ProfilerNotImplemented):
        profile(batch_size=1, context_len=4096, next_n=8, page_size=page_size, dtype=dtype, **_KEY)


@pytest.mark.parametrize("profile", [profile_persistent_tiles, profile_msa2_official_q4kv4])
def test_decode_takes_at_most_nine_rows(profile):
    with pytest.raises(ProfilerNotImplemented):
        profile(batch_size=1, context_len=4096, next_n=10, page_size=32, dtype="nvfp4_e2m1", **_KEY)


def test_official_decode_rejects_contexts_shorter_than_the_rows():
    # One row per causal position: context 1 with nine rows has no official form.
    with pytest.raises(ProfilerNotImplemented):
        profile_msa2_official_q4kv4(
            batch_size=1, context_len=1, next_n=9, page_size=32, dtype="nvfp4_e2m1", **_KEY
        )


@pytest.mark.parametrize(
    "profile", [profile_persistent_prefill, profile_msa2_official_q4kv4_prefill]
)
def test_prefill_rows_must_be_a_causal_tail(profile):
    with pytest.raises((ValueError, ProfilerNotImplemented)):
        profile(num_queries=2049, context_len=2048, page_size=32, dtype="nvfp4_e2m1", **_KEY)


def test_rows_see_bottom_right_causal_blocks():
    # The vendor's TopkCase.visible_blocks: ceil((kv - q + i + 1) / 16).
    assert visible_blocks(4096, 9) == [256] * 9
    assert visible_blocks(4097, 9) == [256] * 8 + [257]
    assert visible_blocks(9, 9) == [1] * 9
    tail = visible_blocks(4096, 64)
    assert tail[0] == 253 and tail[-1] == 256 and tail == sorted(tail)


def _request(context_len, rows, seed=3):
    gen = torch.Generator().manual_seed(seed)
    pages = -(-context_len // 128)
    q = torch.randn((rows, 16, 128), generator=gen).to(torch.bfloat16)
    k_cache = torch.randint(0, 256, (pages, 32, 64), generator=gen, dtype=torch.uint8)
    k_scale = torch.randint(0x30, 0x41, (pages, 2, 32, 4), generator=gen, dtype=torch.uint8)
    page_ids = torch.randperm(pages, generator=gen, dtype=torch.int32)
    ends = torch.arange(context_len - rows + 1, context_len + 1, dtype=torch.int32)
    return q, k_cache, k_scale, page_ids, ends


def _exact_selection(q, k_cache, k_scale, page_ids, ends, scale):
    """Independent top-k: forced first + last 9 blocks, then by FP32 score.

    Ties go to the smaller block ID.
    """
    keys = decode_nvfp4(
        k_cache[page_ids.long()].reshape(-1, 64),
        k_scale[page_ids.long()].permute(0, 2, 1, 3).reshape(-1, 8),
    )
    q_values = decode_nvfp4(*quantize_q(q))
    out = torch.full((len(ends), 128), -1, dtype=torch.int32)
    for r, end in enumerate(ends.tolist()):
        v = math.ceil(end / 16)
        frontier = v - 1
        score = block_scores(q_values[r : r + 1], keys, frontier, scale)[0].tolist()
        forced = {0, *range(max(0, v - 9), v)}
        rest = sorted((b for b in range(frontier) if b not in forced), key=lambda b: (-score[b], b))
        picked = sorted(forced | set(rest[: 128 - len(forced)]))
        out[r, : len(picked)] = torch.tensor(picked, dtype=torch.int32)
    return out


def test_oracle_accepts_the_exact_selection_and_rejects_a_missing_forced_block():
    scale = 128**-0.5 * 1.4426950408889634
    q, k_cache, k_scale, page_ids, ends = _request(4096, 3)
    ids = _exact_selection(q, k_cache, k_scale, page_ids, ends, scale)
    assert check_rows(q, k_cache, k_scale, page_ids, ends, ids, scale) == 0
    # Replace the first (forced) block with an unselected one.
    broken = ids.clone()
    unselected = next(b for b in range(256) if b not in set(broken[0].tolist()))
    broken[0] = torch.sort(
        torch.cat((broken[0, 1:], torch.tensor([unselected], dtype=torch.int32)))
    ).values
    with pytest.raises(ValueError):
        check_rows(q, k_cache, k_scale, page_ids, ends, broken, scale)
