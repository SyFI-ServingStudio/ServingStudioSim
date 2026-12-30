"""Registration of the four official MiniMax MSA v2 kinds.

Their rows come from a full-depth graph replay kept outside this tree, so the
tests pin what this tree owns: the args schema that keys the stored rows, the
exposed-time contract, the eight-GPU footprint, the refusing runner and the
target-MoE wire volume."""

from __future__ import annotations

from dataclasses import fields, replace

import pytest

from profiling import perf_api
from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.kernels.official_target_moe import OfficialTargetMoeArgs, work
from profiling.runners.official_msa import profile_batch

BACKEND = "minimax_msa_v2_sm103"
KINDS = (
    "official_dspark",
    "official_target_attention",
    "official_target_moe",
    "official_verify_head",
)


@pytest.mark.parametrize("kind", KINDS)
def test_each_kind_stores_exposed_time_on_eight_gpus(kind: str) -> None:
    spec = find_kernel_profiler_spec(kind, BACKEND)
    assert spec.reports_exposed_time and spec.list_native
    assert spec.gpu_count_fn({}) == 8
    assert spec.subprocess_env == "msa2_env"
    assert hasattr(perf_api, f"get_{kind}_times")


def test_the_args_that_key_the_stored_rows() -> None:
    def names(kind: str) -> list[str]:
        return [f.name for f in fields(find_kernel_profiler_spec(kind, BACKEND).args_schema)]

    assert names("official_target_attention") == ["stack", "operation", "rank", "histories"]
    assert names("official_verify_head")[:4] == ["stack", "operation", "rank", "batch_size"]
    assert names("official_dspark")[:5] == [
        "path",
        "role",
        "rank",
        "batch_size",
        "work_per_request",
    ]
    assert names("official_target_moe")[-3:] == [
        "batch_size",
        "distinct_experts",
        "history_tokens",
    ]


def test_the_runner_names_the_replay_for_every_spec() -> None:
    spec = find_kernel_profiler_spec("official_dspark", BACKEND)
    assert spec.load_list_runner() is profile_batch
    results = profile_batch([{"backend": BACKEND}, {"backend": BACKEND}])
    assert len(results) == 2
    assert all(r.metrics is None and "alignment/msa_official" in r.error for r in results)


def test_peer_wire_records_follow_single_and_merged_multi_request_abis() -> None:
    args = OfficialTargetMoeArgs(
        hidden_size=7168,
        intermediate_size=3072,
        num_experts=384,
        top_k=4,
        input_dtype=DType.BF16,
        weight_format=DType.NVFP4_E2M1,
        stack="dcp8",
        rank_role="all",
        tail=True,
        batch_size=1,
        distinct_experts=20,
        history_tokens=512,
    )
    single = work(args)
    # 896 owner outputs = 14 pages of 64; RS: 22 records per page for each of
    # top_k experts + shared, AG: 9 records per page; 8 rows to 7 peers.
    assert single.network_bytes == 8 * 7 * (14 * (22 * 5 + 9)) * 16
    multi = work(replace(args, stack="tp7_batch", rank_role="index", batch_size=2))
    assert multi.network_bytes == 16 * 7 * (299 + 14 * 9) * 16
    assert multi.flops is None and multi.hbm_bytes is None
