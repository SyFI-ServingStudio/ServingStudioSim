"""CPU checks of the SGLang mHC, Engram and CUTLASS MXFP4 MoE backends."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

from profiling.db.args import DType, KernelArgs
from profiling.db.registry import iter_kernel_profiler_specs
from profiling.db.table import ProfileRow, Table
from profiling.runners.embedding import engram_sglang
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.mhc import mhc_sglang
from profiling.runners.moe import mxfp4_mxfp8_cutlass_fused_moe as moe

_LOOKUP = dict(
    num_tokens=8,
    local_heads=24,
    head_dim=256,
    quant_block_size=32,
    table_rows=4_000_000,
    weight_dtype="fp8_e4m3",
)


@pytest.mark.parametrize("residency", ["host_uva", "device"])
def test_shared_table_lookup_rejects_the_other_residencies(residency: str) -> None:
    # Defect caught: timing vLLM's private host table, or HBM, under a backend whose
    # engine reads SGLang's own host table.
    with pytest.raises(ValueError, match="host_shared"):
        engram_sglang.profile_engram_lookup_sglang_triton(**_LOOKUP, residency=residency)


def test_the_anonymous_table_stands_for_a_shared_one_only() -> None:
    # Defect caught: a per-rank table's rows under the backend that approximates a shared table.
    with pytest.raises(ValueError, match="residency must be one of"):
        engram_sglang.profile_engram_lookup_sglang_triton_anonymous_table(
            **_LOOKUP, residency="host_private", hash_heads=96
        )


def test_a_row_of_one_host_table_never_answers_for_the_other(tmp_path: Path) -> None:
    # Defect caught: a deployment with one table per rank priced from the shared table's rows,
    # or the reverse. The first needs an all-reduce that the second does not run.
    spec = next(
        s for s in iter_kernel_profiler_specs("engram_lookup") if s.subprocess_env == "sglang_env"
    )
    table = Table(spec, tmp_path)
    shared = spec.args_schema(
        **{**_LOOKUP, "weight_dtype": DType.FP8_E4M3}, residency="host_shared"
    )
    private = replace(shared, residency="host_private", hash_heads=96)

    def found() -> list[bool]:
        return table.exists([shared, private], backend=spec.backend, gpu_name="NVIDIA B200")

    def store(args: KernelArgs) -> None:
        metrics = ComputeMetrics(time_ms=1.0, tflops=0.0, memory_bandwidth_gbps=1.0)
        table.insert([ProfileRow(args, metrics, "NVIDIA B200", spec.backend, "abc")])

    store(shared)
    assert found() == [True, False]
    table = Table(spec, tmp_path / "private")
    store(private)
    assert found() == [False, True]


@pytest.mark.parametrize(
    ("residency", "hash_heads"), [("host_shared", 96), ("host_private", None), ("host_private", 30)]
)
def test_lookup_rejects_columns_the_placement_does_not_have(
    residency: str, hash_heads: int | None
) -> None:
    with pytest.raises(ValueError, match=residency):
        engram_sglang._hash_columns(residency, 24, hash_heads)


@pytest.mark.parametrize(
    ("mode", "huge_kb", "refused"),
    [("never", 1000, True), ("", 1000, True), ("advise", 900, True), ("advise", 1000, False)],
)
def test_lookup_refuses_a_table_without_huge_pages(mode: str, huge_kb: int, refused: bool) -> None:
    # Defect caught: storing a row whose time comes from the host's page size.
    if refused:
        with pytest.raises(ProfilerNotImplemented, match="shmem_enabled"):
            engram_sglang._require_huge_pages("per_node", mode, 1000, huge_kb)
    else:
        engram_sglang._require_huge_pages("per_node", mode, 1000, huge_kb)


def test_a_built_table_serves_every_smaller_one(monkeypatch) -> None:
    import types

    built = {"replication": "per_node", "weight": range(100)}
    released = []
    monkeypatch.setattr(engram_sglang, "_TABLE", built)
    monkeypatch.setattr(engram_sglang, "_release_table", lambda: released.append(1))
    engram = types.SimpleNamespace(
        _HostTable=None, _huge_pages_backing=None, _thp_mode=lambda _knob: "never"
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.engram", engram)

    for rows in (100, 99):
        assert engram_sglang._get_table(None, None, rows, "per_node") is built
    assert not released
    for rows, replication in ((101, "per_node"), (99, "none")):
        with pytest.raises(ProfilerNotImplemented):  # rebuilt, on a host without huge pages
            engram_sglang._get_table(None, None, rows, replication)
    assert released == [1, 1]


def test_combine_rejects_the_geometry_sglang_runs_as_two_launches() -> None:
    with pytest.raises(ProfilerNotImplemented, match="hidden 5120"):
        mhc_sglang.profile_mhc_combine_rms_norm_sglang_triton(8, 4096, 4, "bf16")


def _moe_args(**changes: object) -> dict[str, object]:
    return {
        "num_tokens": 4,
        "hidden_size": 5120,
        "intermediate_size": 2304,
        "num_experts": 8,
        "num_local_experts": 2,
        "top_k": 2,
        "input_dtype": "bf16",
        "weight_format": "mxfp4_e2m1",
        "group_size": 32,
        "routing_method": "precomputed_dsv4",
        "n_group": 1,
        "topk_group": 1,
        "routed_scaling_numerator": 1,
        "routed_scaling_denominator": 1,
        "per_expert_batches": (1,) * 8,
        "gated_activation": None,
        **changes,
    }


def test_moe_accepts_the_served_shape() -> None:
    assert "gated_activation" not in moe._validate_args(**_moe_args())


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"gated_activation": "situ:beta=1,linear_beta=1"}, ProfilerNotImplemented),
        # The routed scale is already in the top-k weights; a second one would be priced here.
        ({"routed_scaling_numerator": 5, "routed_scaling_denominator": 2}, ValueError),
        ({"routing_method": "deepseek_v3"}, ValueError),
        ({"weight_format": "nvfp4_e2m1"}, ValueError),
    ],
)
def test_moe_rejects_what_the_call_does_not_run(
    changes: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        moe._validate_args(**_moe_args(**changes))
