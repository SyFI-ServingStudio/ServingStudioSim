"""The public sim presets: every deployment the public site can simulate."""

from __future__ import annotations

import json
import os

import pytest

from launcher.schema.loader import schema_from_dict
from profiling.perf_api import DB_PATH
from public_api import preset as public_preset
from public_api import sim_preset, simulate, workloads
from public_api.deployments import BadMember, DeploymentIndex
from public_api.sources import Sources

PRESETS = sim_preset.sim_preset_paths()

# The checks run one simulator process per member; use the host's cores.
JOBS = min(64, os.cpu_count() or 8)

# These tests share a fixture that builds every member; each xdist worker would build its own.
ONE_WORKER = pytest.mark.xdist_group("sims")


def _ids(paths):
    return [f"{path.parent.name}/{path.stem}" for path in paths]


def test_there_are_sim_presets():
    assert PRESETS


@pytest.mark.parametrize("path", PRESETS, ids=_ids(PRESETS))
def test_a_sim_preset_loads_and_expands(path):
    members = sim_preset.members(sim_preset.load(path))

    assert members
    keys = [json.dumps(member["pools"], sort_keys=True) for member in members]
    assert len(set(keys)) == len(keys), "two members are the same deployment"
    labels = [json.dumps(member["labels"], sort_keys=True) for member in members]
    assert len(set(labels)) == len(labels), "two members have the same axis values"
    for member in members:
        for pool in member["pools"].values():
            assert isinstance(pool["replicas"], int) and pool["replicas"] >= 1


@pytest.fixture(scope="module")
def bound(sim_bin) -> tuple[sim_preset.SimIndex, object]:
    """Every sim preset, bound to the arch presets it references, and the
    simulator's schema."""
    sources = Sources(db_path=DB_PATH)
    arch_paths = sorted(
        {
            public_preset.PRESET_ROOT / path.parent.name / f"{group['arch']['preset']}.yaml"
            for path in PRESETS
            for pool in sim_preset.load(path)["pools"].values()
            for group in pool["groups"]
        }
    )
    index = DeploymentIndex.build(
        sources.cost_trees, sources.list_params(), sim_commit=None, paths=arch_paths, jobs=JOBS
    )
    return sim_preset.SimIndex.build(index), schema_from_dict(sources.list_params())


@pytest.fixture(scope="module")
def sims(bound) -> sim_preset.SimIndex:
    """:func:`bound`'s presets, built through the simulator's ``dry-run``, as
    the service checks them at start."""
    sims, registry = bound
    sims.check(
        lambda member, capture, build: simulate.check_capture(
            sims.index, member, capture, registry, build=build
        ),
        jobs=JOBS,
    )
    return sims


@pytest.mark.presets
@ONE_WORKER
@pytest.mark.needs_binary
def test_an_moe_member_replays_its_captures_never_a_synthetic_routing(sims):
    """A member's captures are its arch preset's capture rows (a dense arch,
    which routes nothing, takes every published trace); uniform is never one."""
    for preset in sims.presets.values():
        assert preset.captures, preset.id
        for capture in preset.captures:
            assert capture.trace.startswith("hf://") and capture.trace.endswith("/trace.csv")
            if capture.arch_row is not None:
                assert capture.routing in ("popularity", "corpus"), (preset.id, capture)


@pytest.mark.presets
@ONE_WORKER
@pytest.mark.needs_binary
@pytest.mark.needs_db
def test_every_sim_member_builds_and_is_measured(sims):
    """Each member, on each capture it offers, builds through the deployment's
    ``build_flow`` and finds every profile.db row in the shipped profile.db:
    the site offers only simulations it can run from measurements. A capture
    longer than a member's context is a misfit of its requests, not of the
    member (the test below)."""
    unavailable = [
        (preset.id, member.params, capture, reason)
        for preset in sims.presets.values()
        for member in preset.members
        for capture, reason in member.summary(sims.index)["unavailable"].items()
        if "misfit" not in reason
    ]
    assert not unavailable


def test_each_gpu_of_qwen38_27b_runs_with_its_own_servers_settings():
    """The KV pool comes from each GPU's server log, the H100's sequence limit from its command
    line. Only B200 has a calibrated GPU time multiplier."""
    [path] = [p for p in sim_preset.sim_preset_paths() if p.parent.name == "Qwen3.8-27B-NVFP4"]
    shared = {"type": "chunked_prefill", "max_batch_tokens": 2048, "batch_policy": "mix"}
    expected = {
        "NVIDIA B200": {"attn_gpu_memory_gb": 134.7761, "gpu_time_multiplier": 1.0483},
        "NVIDIA H200": {"attn_gpu_memory_gb": 102.585294, "gpu_time_multiplier": 1.0},
        "NVIDIA H100 80GB HBM3": {
            "attn_gpu_memory_gb": 39.610336,
            "gpu_time_multiplier": 1.0,
            "max_num_seqs": 256,
        },
    }
    found = {}
    for member in sim_preset.members(sim_preset.load(path)):
        [pool] = member["pools"].values()
        gpu = member["labels"]["gpu"]
        assert pool["arch_params"] == {"gpu": gpu}
        assert pool["replicas"] == member["labels"]["replicas"]
        found.setdefault(gpu, []).append(pool["worker"])
    assert found == {gpu: [{**shared, **own}] * 2 for gpu, own in expected.items()}


@pytest.mark.presets
@ONE_WORKER
@pytest.mark.needs_binary
@pytest.mark.needs_db
def test_every_sim_pool_reports_its_kv_cache(sims):
    """Each pool of a configuration carries its build's KV report, which the
    Simulate page shows: on the pool's GPU, at the pool's longest request.
    Pools that differ only in replicas share one report."""
    for preset in sims.presets.values():
        for member in preset.members:
            answer = sims.configuration(preset.id, member.params)
            for role, pool in answer["pools"].items():
                kv = pool["kv_cache"]
                where = (preset.id, member.params, role)
                assert kv is not None, where
                assert kv["gpu_name"] == pool["gpu"], where
                assert kv["partitions"] >= 1, where
                result = kv["result"]
                assert result["max_model_len"] == pool["max_model_len"], where
                assert result["max_concurrency_at_max_model_len"] > 0, where


@pytest.mark.presets
@ONE_WORKER
@pytest.mark.needs_binary
def test_a_capture_longer_than_the_members_context_does_not_fit(bound):
    """A capture whose requests exceed a member's context is that capture's
    misfit, counted as the simulator's own check counts it; a longer context
    fits it."""
    sims, registry = bound
    preset = "GLM-5.3-Flash/glm53_flash_vllm_fp8_kda_dsa_moe_chunked_prefill"
    short = sims.member(preset, {"replicas": 1, "server": "ctx8k"})
    _, found, _, _ = simulate.check_capture(
        sims.index, short, short.capture("diverse_100"), registry, build=False
    )
    assert {k: found[k] for k in ("requests", "total", "max_model_len")} == {
        "requests": 46,
        "total": 100,
        "max_model_len": 8192,
    }
    long = sims.member(preset, {"replicas": 1, "server": "ctx128k"})
    _, fits, _, _ = simulate.check_capture(
        sims.index, long, long.capture("diverse_100"), registry, build=False
    )
    assert fits is None


def _plan_run(bound, tmp_path, preset: str, params: dict, rows: str, tags: list[str]) -> list:
    """``workloads.plan_run`` of a run of ``preset`` ``params`` on its first
    capture's routing, replaying ``rows`` (an independent trace)."""
    sims, registry = bound
    member = sims.member(preset, params)
    trace = tmp_path / "trace.csv"
    trace.write_text(rows)
    block = {
        "trace_files": [str(trace)],
        "input_file_format": "text-generation-independent",
        "input_file_tags": tags,
        "arrival_mode": "trace_timed",
        "request_rate": 1.0,
        "run_to_end": True,
    }
    tree = simulate.run_tree(registry, sims.index, member, member.captures[0], block, tmp_path)
    return workloads.plan_run(simulate.concrete(tree, registry))


@pytest.mark.presets
@ONE_WORKER
@pytest.mark.needs_binary
def test_a_request_past_the_checkpoints_positions_is_refused(bound, tmp_path):
    """Llama 3.1 8B has no max_model_len param: its config's
    max_position_embeddings (131072) bounds every pool."""
    llama = ("Llama-3.1-8B/llama3_dense_tp_whole_prompt", {"tp_size": 1, "replicas": 1})
    header = "id,arrival_time,input_len,output_len\n"
    fits = _plan_run(bound, tmp_path, *llama, header + "a,0.0,130872,200\n", [])
    assert [row["request_id"] for row in fits] == ["a"]
    rows = header + "a,0.0,100,10\nb,0.0,131000,200\n"
    with pytest.raises(workloads.BadWorkload) as error:
        _plan_run(bound, tmp_path, *llama, rows, [])
    assert str(error.value) == (
        "1 of 2 requests exceed pool main's max_model_len 131072 "
        '(prefix_len + input_len + max(output_len, 1)), first ids ["b"]'
    )


@pytest.mark.presets
@ONE_WORKER
@pytest.mark.needs_binary
def test_a_speculative_trace_fits_as_vllm_admits_it_and_matches_its_width(bound, tmp_path):
    """GLM-5.2 NVFP4 MTP at ctx8k drafts 5 tokens; a request may end at
    max_model_len (vLLM clips its last verifies), and a per-position acceptance
    needs one probability for each draft."""
    spec = (
        "GLM-5.2-NVFP4/glm52_vllm_nvfp4_dsa_moe_speculative",
        {"replicas": 1, "server": "ctx8k"},
    )
    header = "id,arrival_time,input_len,output_len,accept_rate\n"
    with pytest.raises(workloads.BadWorkload) as error:
        _plan_run(bound, tmp_path, *spec, header + "a,0.0,8000,193,0.7\n", ["speculative"])
    assert "max_model_len 8192 (prefix_len + input_len + max(output_len, 1))" in str(error.value)
    vectors = header + 'a,0.0,100,10,"[0.9,0.8,0.7,0.6,0.5]"\nb,0.0,100,10,"[0.9,0.8]"\n'
    with pytest.raises(workloads.BadWorkload) as error:
        _plan_run(bound, tmp_path, *spec, vectors, ["speculative"])
    assert "1 of 2 requests give pool main's speculative worker, which drafts 5 tokens" in str(
        error.value
    )
    fits = header + 'a,0.0,100,10,"[0.9,0.8,0.7,0.6,0.5]"\nb,0.0,8000,192,0.6\n'
    assert len(_plan_run(bound, tmp_path, *spec, fits, ["speculative"])) == 2


ERGO = "Ergo/ergo_vllm_mxfp4_tp_attn_ep_moe_dspark"
MIXED = {"target": "sequence_parallel_mixed_kv", "workload": "diverse_100"}
PAGED = {"target": "replicated_paged_fp8", "workload": "diverse_100"}


@pytest.mark.presets
@ONE_WORKER
@pytest.mark.needs_binary
def test_ergo_names_its_gpu_and_the_b200_keeps_its_deployments(bound):
    """The Ergo presets were B200 only. With `gpu` given, each of their five
    members is the deployment it was; without it, or with a GPU they are not
    offered on, a request is refused."""
    sims, _ = bound
    b200, b300 = "NVIDIA B200", "NVIDIA B300"
    sglang_b300 = ("in_moe_kernel", "sglang_communicator", "raised_to_32", "gather_on_every_rank")
    as_before = (None, "flashinfer_then_nccl", None, "trade_for_requests")
    for gpu, target, max_model_len, layout, choices in (
        (b200, MIXED, 131072, ("sequence_parallel", "mixed_kv"), as_before),
        (b200, PAGED, 131072, ("replicated", "paged_fp8"), as_before),
        (b300, MIXED, 131072, ("sequence_parallel", "mixed_kv"), as_before),
        (b300, PAGED, 262144, ("replicated", "paged_fp8"), sglang_b300),
    ):
        params = {"max_model_len": max_model_len, **target}
        _, member = sims.index.member(ERGO, {"gpu": gpu, **params})
        assert member.gpu == gpu and member.error is None
        assert (member.arch["residual"], member.arch["attention"]) == layout
        names = ("expert_exchange", "all_reduce", "decode_kv_splits", "logits_exchange")
        assert tuple(member.arch.get(name) for name in names) == choices
        with pytest.raises(BadMember, match="missing .'gpu'."):
            sims.index.member(ERGO, params)
        with pytest.raises(BadMember, match="gpu is one of"):
            sims.index.member(ERGO, {"gpu": "NVIDIA H200", **params})

    periodic = {"prefill_schedule_mode": "periodic"}
    after_prefill = {"prefill_schedule_mode": "after-prefill"}
    mixed = {"batch_policy": "mix", "max_batch_tokens": 8192, "attn_gpu_memory_gb": 53.687091}
    vllm = {"gpu_time_multiplier": 1.0145, "prefill_gpu_time_multiplier": 1.0542}
    for name, params, worker in (
        ("speculative", {}, mixed | vllm),
        ("replicated_paged_fp8", periodic, mixed | {"prefill_schedule_interval": 1}),
        ("replicated_paged_fp8", after_prefill, mixed | {"prefill_schedule_interval": 2}),
    ):
        preset, params = f"{ERGO}_{name}", {"replicas": 1, **params}
        member = sims.member(preset, {"gpu": b200, **params})
        (pool,) = member.pools.values()
        assert member.error is None and pool["arch_params"]["gpu"] == b200
        fixed = {"type": "speculative", "draft_tokens": 8, "acceptance_seed": 73}
        assert pool["worker"] == {
            **fixed,
            **{k: params[k] for k in params if k != "replicas"},
            **worker,
        }
        with pytest.raises(BadMember, match="missing .'gpu'."):
            sims.member(preset, params)
        with pytest.raises(BadMember, match="gpu is one of"):
            sims.member(preset, {"gpu": "NVIDIA H200", **params})
        if params.get("prefill_schedule_mode") != "after-prefill":
            assert (
                sims.member(preset, {"gpu": b300, **params}).pools["main"]["arch_params"]["gpu"]
                == b300
            )
