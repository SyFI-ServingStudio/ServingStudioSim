"""CPU checks of the ``qk_norm_rope_fp8_kv_write_pooled_index`` cuda_one_launch runner.

Catches: the host index-block map giving a request the wrong number of block lanes (the kernel would skip or
repeat windows), the profiled split putting rows or pasts in a shape the grid does not mean, the main-branch
check accepting a code more than one fp8 step off, and the index reference writing keys outside the blocks the
launch completes.
"""

from __future__ import annotations

import pytest
import torch

from profiling.runners.attention import qk_norm_rope_pooled_index_cuda as runner
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented

GEOM = dict(
    num_qo_heads=128, head_dim=256, rope_dim=64, page_size=16, input_dtype="bf16", kv_dtype="fp8_e4m3",
    index_head_dim=128, index_rope_dim=64, index_pool_tokens=4, index_block_tokens=16, index_page_tokens=128,
    index_dtype="nvfp4_e2m1",
)


def test_short_requests_take_four_lanes_and_long_ones_one_per_four_body_windows():
    assert runner.index_block_count(1, 1003) == runner.index_block_count(16, 0) == 4
    # past 0, 32 rows: windows 0..7 complete two blocks, all body -> head/tail lane + 2 body lanes.
    assert runner.index_block_count(32, 0) == 3
    # past 5: head windows up to row 8, body windows 2..7 (6 windows) -> 1 + 2.
    assert runner.index_block_count(37, 5) == 3
    # a 4096-row piece at past 1005: 1020 body windows -> 1 + 255 lanes.
    assert runner.index_block_count(4096, 1005) == 256
    imap, ioff = runner.build_index_map([8, 32, 3], [0, 0, 7])
    assert ioff == [0, 4, 7, 11]
    assert imap[:5] == [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)]
    assert imap[-1] == (2, 3)


def test_profiled_split_is_even_and_spreads_pasts_over_a_block():
    assert runner.split_rows(10, 3) == [4, 3, 3]
    assert sum(runner.split_rows(4160, 9)) == 4160
    pasts = runner.request_pasts(16)
    assert sorted(p % 16 for p in pasts) == list(range(16))
    assert all(p >= 1024 for p in pasts)


def _fp8(values):
    return torch.tensor(values, dtype=torch.float32).to(torch.float8_e4m3fn)


def test_main_check_allows_rare_one_step_codes_and_small_rope_moves_only():
    want = _fp8([1.0] * 200_000).view(1000, 1, 200)
    assert runner._check_main(torch, want.clone(), want, "q") == (0, 0)
    one_step = want.clone()
    one_step[7, 0, 100] = _fp8([1.125])[0]  # next e4m3 code above 1.0
    assert runner._check_main(torch, one_step, want, "q") == (1, 0)
    two_steps = want.clone()
    two_steps[7, 0, 100] = _fp8([1.25])[0]  # outside the RoPE dims: refused
    with pytest.raises(KernelLaunchFailed, match="more than the allowed"):
        runner._check_main(torch, two_steps, want, "q")
    small = _fp8([0.0703125]).expand(1000, 1, 200).clone()
    cancelled = small.clone()
    cancelled[7, 0, 3] = _fp8([0.05078125])[0]  # 4 steps, 0.0195 apart, in a RoPE dim: one allowed per output
    assert runner._check_main(torch, cancelled, small, "q") == (1, 1)
    second = cancelled.clone()
    second[9, 0, 40] = _fp8([0.0859375])[0]  # a second one in 200k codes: above max(1, 1e-7 x n)
    with pytest.raises(KernelLaunchFailed, match="RoPE-dim codes of 200000"):
        runner._check_main(torch, second, small, "q")
    far = small.clone()
    far[7, 0, 3] = _fp8([0.109375])[0]  # 0.039 apart in a RoPE dim: above 2^-5, refused
    with pytest.raises(KernelLaunchFailed, match="more than the allowed"):
        runner._check_main(torch, far, small, "q")
    outside = small.clone()
    outside[7, 0, 100] = _fp8([0.05078125])[0]  # same gap outside the RoPE dims: refused
    with pytest.raises(KernelLaunchFailed, match="more than the allowed"):
        runner._check_main(torch, outside, small, "q")
    many = want.clone()
    many[0, 0, :3] = _fp8([1.125])[0]  # 3 of 200k > max(1, 2) allowed
    with pytest.raises(KernelLaunchFailed, match="codes differ"):
        runner._check_main(torch, many, want, "q")


def test_launch_bounds_multi_step_codes_over_query_and_cache_together():
    runner._check_launch(54, 541_065_216)  # 16384 rows at 128 heads: up to 54 allowed
    runner._check_launch(1, 8_454_144)  # one in 8.4M codes (256 rows): max(1, ...) allows it
    with pytest.raises(KernelLaunchFailed, match="launch's"):
        runner._check_launch(2, 8_454_144)
    with pytest.raises(KernelLaunchFailed, match="launch's"):
        runner._check_launch(55, 541_065_216)


def test_short_requests_are_priced_at_the_expected_block_completion():
    w, done, idle = runner.completion_placements([8])
    assert w == 0.5
    assert (done[0] % 16) + 8 >= 16 > (idle[0] % 16) + 8  # one placement completes a block, the other does not
    w, done, idle = runner.completion_placements([8] * 4)
    assert w == 1 - 0.5**4
    assert sum((p % 16) + 8 >= 16 for p in done) == 2  # the expected 4 * 8 / 16 requests complete
    assert all((p % 16) + 8 < 16 for p in idle)
    assert runner.completion_placements([1])[0] == 1 / 16
    assert runner.completion_placements([16]) is None  # a 16-row request always completes a block
    assert runner.completion_placements([15, 16]) is None
    from profiling.runners.metrics import ComputeMetrics

    m = runner.expected_metrics(
        ComputeMetrics(time_ms=4.0, tflops=1.0, memory_bandwidth_gbps=10.0, energy_j=2.0),
        ComputeMetrics(time_ms=2.0, tflops=2.0, memory_bandwidth_gbps=20.0, energy_j=1.0),
        0.25,
    )
    assert (m.time_ms, m.energy_j) == (2.5, 1.25)
    assert m.tflops == pytest.approx(1.6) and m.memory_bandwidth_gbps == pytest.approx(16.0)


def test_reference_writes_the_completed_block_and_rings_the_open_rows():
    gen = torch.Generator().manual_seed(3)
    col = 8
    rows, pasts = [4], [14]  # rows 14..17: completes block 0 (rows 0..13 from the ring), opens block 1
    qkv = torch.randn(4, col + 128, generator=gen).to(torch.bfloat16)
    gamma = (0.1 * torch.randn(128, generator=gen)).to(torch.bfloat16)
    u = torch.randn(128, generator=gen).to(torch.bfloat16)
    inv = 1.0 / (10000 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    freqs = torch.outer(torch.arange(64, dtype=torch.float32), inv)
    irope = torch.cat([freqs.cos(), freqs.sin()], -1)
    rid = torch.tensor([1], dtype=torch.int32)
    ring = torch.randn(2, 32, 128, generator=gen).to(torch.bfloat16)
    ptab = torch.tensor([[3, 0]], dtype=torch.int32)
    ki = torch.full((32, 4, 64), 0xEE, dtype=torch.uint8)
    kis = torch.full((32, 4, 8), 0xEE, dtype=torch.uint8)
    live, slot, ki2, kis2 = runner.reference_index(
        torch, qkv, col, gamma, u, irope, rows, pasts, rid, ptab, ring, ki, kis, blocks_per_page=8
    )
    assert slot.tolist() == [32 + 16, 32 + 17]
    assert live.shape == (2, 128)
    written = (ki2 != 0xEE).flatten(1).any(-1).nonzero().flatten().tolist()
    assert written == [3 * 8 + 0]
    assert bool((kis2[24] != 0xEE).any())
    assert bool((ki2[torch.arange(32) != 24] == 0xEE).all())


def test_profile_refuses_shapes_the_kernel_was_not_written_for():
    fn = runner.profile_qk_norm_rope_fp8_kv_write_pooled_index_cuda_one_launch
    with pytest.raises(ValueError, match="exceeds"):
        fn(num_tokens=4, num_requests=8, **GEOM)
    with pytest.raises(ProfilerNotImplemented):
        fn(num_tokens=8, num_requests=1, **{**GEOM, "index_dtype": "fp8_e4m3"})
    with pytest.raises(ProfilerNotImplemented):
        fn(num_tokens=8, num_requests=1, **{**GEOM, "head_dim": 128})
