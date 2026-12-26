"""CPU tests for the one-root NCCL collective kinds (no GPU, no spawn)."""

from __future__ import annotations

import importlib

import pytest

from profiling.db.registry import MetricFamily, find_kernel_profiler_spec

ROOT_KINDS = {
    "nccl_broadcast": "profile_nccl_broadcast_batch",
    "nccl_reduce": "profile_nccl_reduce_batch",
}


@pytest.mark.parametrize("kind, function_name", sorted(ROOT_KINDS.items()))
def test_registered_as_a_list_native_comm_kind_sized_by_its_group(kind, function_name):
    spec = find_kernel_profiler_spec(kind, "nccl")
    assert spec.table_name == kind
    assert spec.metric_family is MetricFamily.COMM
    assert spec.list_native
    # Field order is the contract with the Rust enumerate payload (minus backend).
    assert list(spec.args_schema.__dataclass_fields__) == [
        "num_gpus",
        "message_size_bytes",
        "dtype",
        "fabric",
    ]
    assert spec.gpu_count_fn({"num_gpus": 4}) == 4
    runner = getattr(importlib.import_module(spec.runner_ref.module_name), function_name)
    assert spec.runner_ref.function_name == function_name
    assert callable(runner)


@pytest.mark.parametrize("function_name", sorted(ROOT_KINDS.values()))
def test_a_group_of_one_errors_every_spec_without_spawning(function_name):
    from profiling.runners.comm import nccl

    runner = getattr(nccl, function_name)
    specs = [
        {"num_gpus": 1, "message_size_bytes": size, "dtype": "bf16", "fabric": "nvlink"}
        for size in (1024, 4096)
    ]
    results = runner(specs)
    assert len(results) == len(specs)
    assert all(result.error for result in results)
    assert runner([]) == []
