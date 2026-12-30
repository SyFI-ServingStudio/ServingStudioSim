"""CPU-only contract tests for the ``kv_cache_append`` L1 kind."""

from __future__ import annotations

import subprocess
import sys

import pytest

from profiling.db.args import DType, KvCacheAppendArgs
from profiling.db.registry import find_kernel_profiler_spec, known_backends
from profiling.kernels.kv_cache_append import KIND


def test_args_field_order_matches_runner_kwargs():
    assert list(KvCacheAppendArgs.__dataclass_fields__) == [
        "num_kv_heads",
        "head_dim",
        "block_size",
        "input_dtype",
        "kv_dtype",
        "cache_layout",
        "scale_granularity",
        "num_tokens",
        "head_dim_v",
    ]


def test_kind_and_backends_are_registered():
    assert KIND == "kv_cache_append"
    assert set(known_backends(KIND)) == {
        "torch",
        "vllm_cuda",
        "vllm_cuda_packed_kv",
        "vllm_triton_diffkv",
    }
    packed_spec = find_kernel_profiler_spec(KIND, "vllm_cuda_packed_kv")
    assert packed_spec.subprocess_env == "vllm_env"
    assert packed_spec.supports.allows(DType.BF16, DType.FP8_E4M3)
    torch_spec = find_kernel_profiler_spec(KIND, "torch")
    vllm_spec = find_kernel_profiler_spec(KIND, "vllm_cuda")
    diffkv_spec = find_kernel_profiler_spec(KIND, "vllm_triton_diffkv")
    assert torch_spec.args_schema is KvCacheAppendArgs
    assert vllm_spec.args_schema is KvCacheAppendArgs
    assert diffkv_spec.args_schema is KvCacheAppendArgs
    assert torch_spec.subprocess_env is None
    assert vllm_spec.subprocess_env == "vllm_env"
    assert diffkv_spec.subprocess_env == "vllm_env"
    assert vllm_spec.supports.allows(DType.BF16, DType.FP8_E4M3)
    assert not diffkv_spec.supports.allows(DType.BF16, DType.FP8_E4M3)


def test_kernel_import_does_not_import_runner_or_vllm():
    command = [
        sys.executable,
        "-c",
        (
            "import sys; import profiling.kernels.kv_cache_append; "
            "print('profiling.runners.attention.kv_cache_append' in sys.modules, "
            "'vllm' in sys.modules)"
        ),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    assert completed.stdout.strip() == "False False"


def _spec(**overrides):
    spec = {
        "num_kv_heads": 1,
        "head_dim": 192,
        "head_dim_v": 128,
        "block_size": 32,
        "input_dtype": "bf16",
        "kv_dtype": "bf16",
        "cache_layout": "NHD",
        "scale_granularity": "tensor",
        "num_tokens": 4,
    }
    return {**spec, **overrides}


def test_vllm_cuda_refuses_asymmetric_heads_before_touching_a_gpu():
    """reshape_and_cache_flash sizes V by K's head size; an asymmetric spec
    would otherwise time a write of the wrong shape."""
    from profiling.runners.attention.kv_cache_append import profile_kv_cache_append_vllm_cuda

    with pytest.raises(ValueError, match="vllm_triton_diffkv"):
        profile_kv_cache_append_vllm_cuda(**_spec())


def _engine_views(torch, blocks, page, heads, dim):
    """FlashAttentionImpl's K and V of vLLM's default LBNHC layout: the per-layer cache is
    a [B, H, N, 2 * D] view of [B, N, H, 2 * D] bytes, transposed and split."""
    raw = torch.zeros(blocks * page * heads * 2 * dim, dtype=torch.uint8)
    strides = (page * heads * 2 * dim, 2 * dim, heads * 2 * dim, 1)
    kv_cache = torch.as_strided(raw, (blocks, heads, page, 2 * dim), strides)
    return kv_cache.transpose(1, 2).split(dim, dim=-1)


def _view(tensor):
    return tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset()


def _fake_vllm(monkeypatch, torch, calls):
    """vllm whose reshape_and_cache_flash addresses the cache as the CUDA kernel does: from the
    data pointer by the key cache's block, page and head strides."""
    import types

    def reshape_and_cache_flash(key, value, key_cache, value_cache, slots, dtype, *scales):
        calls.append((key_cache, value_cache, dtype))
        block, page, head, _ = key_cache.stride()
        assert value_cache.stride()[0] == block
        size = key.shape[2]
        for source, cache in ((key, key_cache), (value, value_cache)):
            memory = torch.as_strided(cache, (cache.untyped_storage().nbytes(),), (1,), 0)
            for token, slot in enumerate(slots.tolist()):
                row = slot // key_cache.shape[1] * block + slot % key_cache.shape[1] * page
                for h in range(key.shape[1]):
                    start = cache.storage_offset() + row + h * head
                    bits = source[token, h].to(torch.float8_e4m3fn).view(torch.uint8)
                    memory[start : start + size] = bits.view(memory.dtype)

    ops = types.ModuleType("vllm._custom_ops")
    ops.reshape_and_cache_flash = reshape_and_cache_flash
    utils = types.ModuleType("vllm.utils.torch_utils")
    utils.get_kv_cache_torch_dtype = lambda name, model: torch.uint8 if name == "fp8" else model
    vllm = types.ModuleType("vllm")
    vllm._custom_ops = ops
    for name, module in (
        ("vllm", vllm),
        ("vllm._custom_ops", ops),
        ("vllm.utils", types.ModuleType("vllm.utils")),
        ("vllm.utils.torch_utils", utils),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return ops


def test_packed_append_and_fa3_read_the_engines_views(monkeypatch):
    """Defect caught: K and V in separate halves of a page (head stride 256, V a whole half
    page away), where the kernel copies a row as one run instead of head by head."""
    import torch

    from profiling.runners.attention import fa3_varlen_attention as fa3
    from profiling.runners.attention.kv_cache_append import build_vllm_cuda_packed_kv

    calls = []
    _fake_vllm(monkeypatch, torch, calls)
    page, heads, dim = 1568, 4, 256
    kernel, check = build_vllm_cuda_packed_kv(
        torch,
        num_kv_heads=heads,
        head_dim=dim,
        block_size=page,
        input_dtype=DType.BF16,
        kv_dtype=DType.FP8_E4M3,
        cache_layout="NHD",
        scale_granularity="tensor",
        num_tokens=3,
        device="cpu",
    )
    kernel()
    check()
    key_cache, value_cache, dtype = calls[0]
    assert dtype == "fp8"
    engine = _engine_views(torch, key_cache.shape[0], page, heads, dim)
    assert (_view(key_cache), _view(value_cache)) == tuple(map(_view, engine))
    assert key_cache.stride(2) == 512 and value_cache.storage_offset() == 256

    shape = fa3._validate_args(
        24, heads, dim, page, "fp8_e4m3", "fp8_e4m3", 32, ((1, 1600), (3, 40))
    )
    work = fa3._build_workload(torch, shape, "cpu")
    engine = _engine_views(torch, work.key_cache.shape[0], page, heads, dim)
    assert (_view(work.key_cache), _view(work.value_cache)) == tuple(map(_view, engine))


def test_attention_reads_the_rows_the_packed_append_wrote(monkeypatch):
    """The append's slots are page * page_size + offset of the attention's block table."""
    import torch

    from profiling.runners.attention import fa3_varlen_attention as fa3
    from profiling.runners.attention.fa4_varlen_attention_reference import gather_request_kv
    from profiling.runners.attention.kv_cache_append import check_packed_append

    ops = _fake_vllm(monkeypatch, torch, [])
    page, heads, dim, context = 24, 2, 16, 60
    shape = fa3._validate_args(
        6, heads, dim, page, "fp8_e4m3", "fp8_e4m3", 32, ((1, 9), (1, context))
    )
    work = fa3._build_workload(torch, shape, "cpu")
    before = gather_request_kv(work.key_cache, work.value_cache, work.block_table[0], 9)
    key, value = torch.randn(2, context, heads, dim, dtype=torch.bfloat16)
    tokens = torch.arange(context)
    slots = work.block_table[1].long()[tokens // page] * page + tokens % page
    ops.reshape_and_cache_flash(key, value, work.key_cache, work.value_cache, slots, "fp8")
    keys, values = gather_request_kv(work.key_cache, work.value_cache, work.block_table[1], context)
    assert torch.equal(keys, key.to(torch.float8_e4m3fn).float())
    assert torch.equal(values, value.to(torch.float8_e4m3fn).float())
    after = gather_request_kv(work.key_cache, work.value_cache, work.block_table[0], 9)
    assert all(map(torch.equal, before, after))

    packed = torch.as_strided(
        work.key_cache, (*work.key_cache.shape[:3], 2 * dim), work.key_cache.stride()
    )
    oracle = dict(key=key, value=value, kv_cache=packed, slot_mapping=slots, block_size=page)
    check_packed_append(torch, **oracle)
    work.value_cache[slots[5] // page, slots[5] % page, 1, 3] = 30.0
    with pytest.raises(fa3.KernelLaunchFailed):
        check_packed_append(torch, **oracle)


def test_packed_kv_refuses_asymmetric_heads():
    from profiling.runners.attention.kv_cache_append import (
        profile_kv_cache_append_vllm_cuda_packed_kv,
    )

    with pytest.raises(ValueError, match="vllm_triton_diffkv"):
        profile_kv_cache_append_vllm_cuda_packed_kv(**_spec())


def test_diffkv_refuses_per_head_scales():
    """The diffkv kernel loads one scalar k_scale / v_scale."""
    from profiling.runners.attention.kv_cache_append import (
        profile_kv_cache_append_vllm_triton_diffkv,
    )

    with pytest.raises(ValueError, match="tensor scale"):
        profile_kv_cache_append_vllm_triton_diffkv(**_spec(scale_granularity="head"))


@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_packed_oracle_reads_k_then_v_from_each_slot(layout):
    """The oracle the diffkv runner checks before timing: a packed slot is
    K followed by V. A swapped half or a wrong page offset must fail it."""
    import torch

    from profiling.runners.attention.kv_cache_append import KernelLaunchFailed, check_packed_append

    blocks, page, heads, k_dim, v_dim = 4, 4, 2, 6, 3
    key = torch.randn(3, heads, k_dim)
    value = torch.randn(3, heads, v_dim)
    slots = torch.tensor([5, 0, 14])
    shape = (blocks, page, heads, k_dim + v_dim)
    if layout == "NHD":
        cache = torch.zeros(shape)
    else:
        cache = torch.zeros(blocks, heads, page, k_dim + v_dim).permute(0, 2, 1, 3)
    for token, slot in enumerate(slots.tolist()):
        cache[slot // page, slot % page] = torch.cat([key[token], value[token]], dim=-1)
    check_packed_append(
        torch, key=key, value=value, kv_cache=cache, slot_mapping=slots, block_size=page
    )

    cache[0, 0, :, :v_dim] = value[1]
    with pytest.raises(KernelLaunchFailed):
        check_packed_append(
            torch, key=key, value=value, kv_cache=cache, slot_mapping=slots, block_size=page
        )
