import pytest
import torch

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.attention.fused_fp8_qkv_kv_cache import (
    build_fused_store,
    profile_fused_fp8_qkv_kv_cache,
)
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented


def test_fused_qkv_store_schema_and_input_dtype():
    spec = find_kernel_profiler_spec("fused_fp8_qkv_kv_cache", "sglang")
    assert spec.subprocess_env == "sglang_env"
    assert spec.supports.compute == {DType.BF16}
    with pytest.raises(ProfilerNotImplemented, match="BF16"):
        profile_fused_fp8_qkv_kv_cache(1, 8, 1, 128, DType.FP8_E4M3)


@pytest.mark.parametrize("corrupt", [None, "query", "keys", "values", "null"])
def test_fused_qkv_store_oracle_checks_query_and_both_pools(corrupt):
    def store(q, k, v, keys, values, slots, k_scale, v_scale):
        assert slots.dtype == torch.int64 and slots.min() >= 64
        assert slots.unique().numel() == len(q)
        assert k_scale.item() == v_scale.item() == 1
        assert q.stride(0) == k.stride(0) == v.stride(0) == 1280
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert keys.dtype == values.dtype == torch.float8_e4m3fn
        for name, pool, source in (("keys", keys, k), ("values", values, v)):
            if corrupt != name:
                pool.view(torch.uint8)[slots] = source.to(pool.dtype).view(torch.uint8)
        if corrupt == "null":
            values.view(torch.uint8)[0] = 1
        result = q.flatten(1).to(keys.dtype)
        return torch.zeros_like(result) if corrupt == "query" else result

    run, check = build_fused_store(torch, torch.device("cpu"), store, 129, 8, 1, 128)
    if corrupt is None:
        check(run())
    else:
        with pytest.raises(KernelLaunchFailed, match="incorrect"):
            check(run())
