"""The public presets: every deployment the public site shows."""

from __future__ import annotations

import itertools
import json
import os
import re
import subprocess

import pytest
import yaml
from fastapi.testclient import TestClient

from launcher.corpus import ROUTING_FILES
from profiling.perf_api import DB_PATH
from public_api import predict, sim_preset
from public_api import preset as public_preset
from public_api.app import create_app
from public_api.deployments import DeploymentIndex, _axes
from public_api.kernels import KernelLibrary
from public_api.sources import Sources

PRESETS = public_preset.preset_paths()
SIM_PRESETS = sim_preset.sim_preset_paths()

# The checks run one simulator process per member; use the host's cores.
JOBS = min(64, os.cpu_count() or 8)

# These tests share a fixture that builds every member; each xdist worker would build its own.
ONE_WORKER = pytest.mark.xdist_group("index")
CAPTURE = re.compile(
    r"^hf://datasets/UW-SyFI/servingstudio-workload@[0-9a-f]{40}/"
    r"[a-z0-9_]+/[a-z0-9_]+/[a-z0-9_]+/capture/\d{8}/(popularity|manifest)\.json$"
)
SYNTHETIC = ("uniform", "random")


def _ids(paths):
    return [f"{path.parent.name}/{path.stem}" for path in paths]


def _routing_tags(debug_sim_bin) -> set[str]:
    """Arch types that take a `routing` param: the MoE ones."""
    params = json.loads(
        subprocess.run(
            [debug_sim_bin, "list-params"], capture_output=True, text=True, check=True
        ).stdout
    )
    return {
        tag
        for tags in params["providers"]["arch"].values()
        for tag, provider in tags.items()
        if any(param["name"] == "routing" for param in provider["params"])
    }


def test_there_are_public_presets():
    assert PRESETS


def _space_matches_members(preset: dict, labels: list[dict]) -> None:
    """The members are exactly the axes' product that the constraints keep, as
    `/models` and `/simulations/presets` describe a preset to their readers."""
    axes = _axes(preset)
    space = public_preset.space(preset)
    members = {json.dumps(label, sort_keys=True) for label in labels}
    for values in itertools.product(*(axis["values"] for axis in axes)):
        combination = dict(zip((axis["name"] for axis in axes), values, strict=True))
        dropped = public_preset.failed_constraints(axes, space, combination)
        assert (json.dumps(combination, sort_keys=True) in members) == (not dropped), combination


@pytest.mark.parametrize("path", PRESETS, ids=_ids(PRESETS))
def test_a_presets_axes_and_constraints_give_its_members(path):
    preset = public_preset.load(path)
    _space_matches_members(preset, [m["labels"] for m in public_preset.members(preset)])


@pytest.mark.parametrize("path", SIM_PRESETS, ids=_ids(SIM_PRESETS))
def test_a_sim_presets_axes_and_constraints_give_its_members(path):
    preset = sim_preset.load(path)
    _space_matches_members(preset, [m["labels"] for m in sim_preset.members(preset)])


@pytest.mark.parametrize("control", ["derived", "constraints"])
def test_an_expression_outside_the_grammar_is_refused_at_load(tmp_path, control):
    """The evaluator runs a list literal; the grammar, which the site reads
    expressions by, has none."""
    written = {"derived": {"sizes": "[1, 2] if True else []"}, "constraints": ["1 in [1, 2]"]}
    for load, source, refusal in (
        (public_preset.load, PRESETS[0], public_preset.PresetError),
        (sim_preset.load, SIM_PRESETS[0], sim_preset.SimPresetError),
    ):
        path = tmp_path / source.parent.name / source.name
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            yaml.safe_dump(yaml.safe_load(source.read_text()) | {control: written[control]})
        )
        with pytest.raises(refusal, match="unsupported expression construct List"):
            load(path)


@pytest.mark.parametrize("path", PRESETS, ids=_ids(PRESETS))
def test_a_public_preset_loads_and_expands(path):
    members = public_preset.members(public_preset.load(path))

    assert members
    keys = [json.dumps([member["gpu"], member["arch"]], sort_keys=True) for member in members]
    assert len(set(keys)) == len(keys), "two members are the same deployment"


@pytest.mark.parametrize("path", PRESETS, ids=_ids(PRESETS))
def test_a_workload_names_its_routing_and_a_pinned_capture(path):
    """A workload is a capture, or a synthetic routing named after itself; a
    synthetic one is never the default (first) row unless there is no capture."""
    preset = public_preset.load(path)
    rows = preset.get("compound", {}).get(public_preset.WORKLOAD, {})
    captured = [name for name, row in rows.items() if row["routing"] not in SYNTHETIC]
    if captured:
        assert next(iter(rows)) == captured[0], "a synthetic workload is the default"

    for name, row in rows.items():
        assert re.fullmatch(r"[a-z0-9_]+", name)
        captures = {field: row.get(field) for field in ROUTING_FILES.values() if row.get(field)}
        if row["routing"] in SYNTHETIC:
            assert name == row["routing"] and not captures, name
            continue
        assert row["routing"] in ("popularity", "corpus"), name
        expected = (
            "expert_popularity_file" if row["routing"] == "popularity" else "token_corpus_file"
        )
        assert list(captures) == [expected], name
        assert CAPTURE.match(captures[expected]), captures[expected]


def test_every_moe_member_states_its_routing(debug_sim_bin):
    moe = _routing_tags(debug_sim_bin)
    for path in PRESETS:
        for member in public_preset.members(public_preset.load(path)):
            arch = member["arch"]
            if arch["type"] not in moe:
                continue
            # There is no default routing: a capture, or uniform/random written out.
            assert arch.get("routing") in ("uniform", "random", "popularity", "corpus"), path
            if arch["routing"] in ("uniform", "random"):
                assert not any(arch.get(field) for field in ROUTING_FILES.values()), path


def test_every_named_arch_is_one_the_simulator_has(debug_sim_bin):
    """model/arch_catalog.yaml names real arch types, each with a name; the
    index refuses a preset whose arch has none."""
    params = json.loads(
        subprocess.run(
            [debug_sim_bin, "list-params"], capture_output=True, text=True, check=True
        ).stdout
    )
    tags = {tag for tags in params["providers"]["arch"].values() for tag in tags}
    catalog = yaml.safe_load(public_preset.ARCH_CATALOG.read_text())
    assert set(catalog) <= tags
    assert all(isinstance(entry.get("name"), str) and entry["name"] for entry in catalog.values())
    used = {public_preset.load(path)["arch"]["type"] for path in PRESETS}
    assert used <= set(catalog), used - set(catalog)


@pytest.fixture(scope="module")
def index(sim_bin) -> DeploymentIndex:
    sources = Sources(db_path=DB_PATH)
    index = DeploymentIndex.build(
        sources.cost_trees, sources.list_params(), sim_commit=None, jobs=JOBS
    )
    index.check(lambda member: predict.missing_specs(member), jobs=JOBS)
    return index


@pytest.mark.presets
@ONE_WORKER
@pytest.mark.needs_binary
@pytest.mark.needs_db
def test_a_request_names_the_gpu_of_a_preset_that_serves_several(index, tmp_path):
    """The GPU is an axis like any other: each value is that GPU's deployment, and a request
    that leaves it out or names another one is refused, never answered for a default."""
    client = TestClient(create_app(KernelLibrary(Sources(db_path=DB_PATH), index), tmp_path))
    several = [
        (preset, axis["values"])
        for preset in index.presets.values()
        for axis in preset.axes
        if axis["name"] == "gpu"
    ]
    assert several
    for preset, gpus in several:
        route = f"/api/public/v1/models/{preset.id}/tree"
        assert {member.gpu for member in preset.members} == set(gpus)
        for member in preset.members:
            assert member.params["gpu"] == member.gpu == member.block["gpu"]
            assert client.get(route, params=member.params).status_code == 200
        unnamed = {k: v for k, v in preset.members[0].params.items() if k != "gpu"}
        for params in (unnamed, {**unnamed, "gpu": "NVIDIA T4"}):
            answer = client.get(route, params=params)
            assert answer.status_code == 400, (preset.id, params)
            assert "gpu" in answer.json()["detail"]["message"]


@pytest.mark.presets
@ONE_WORKER
@pytest.mark.needs_binary
@pytest.mark.needs_db
def test_every_leaf_names_a_published_config(index):
    """Every leaf names a published config: the simulator matches each slot to
    the record its kernel reads, so the Kernels page and the tree name one."""
    for preset in index.presets.values():
        for member in preset.members:
            for section in member.sections:
                for slot in section["slots"]:
                    assert slot["config"] in index.configs, (preset.id, member.params, slot)


@pytest.mark.presets
@ONE_WORKER
@pytest.mark.needs_binary
@pytest.mark.needs_db
def test_every_member_is_measured(index):
    """Each member, with its captures, builds and finds every profile.db row its
    kernels read in the shipped profile.db: the site offers only deployments it
    can predict from measurements."""
    unmeasured = [
        (preset.id, member.params, member.error or member.missing)
        for preset in index.presets.values()
        for member in preset.members
        if member.error or member.missing
    ]
    assert not unmeasured


@pytest.mark.presets
@ONE_WORKER
@pytest.mark.needs_binary
@pytest.mark.needs_db
def test_every_attention_member_declares_its_kv_cache(index):
    """A member that holds attention carries its arch's KV layout, which the
    Models page shows per GPU; an FFN side holds none."""
    for preset in index.presets.values():
        for member in preset.members:
            kv = member.kv_cache
            if member.contract == "layer_wise_ffn":
                assert kv is None, (preset.id, member.params)
                continue
            assert kv["attention_shards"] >= 1, (preset.id, member.params)
            parts = kv["layout"]["parts"]
            assert parts and all(part["bytes_per_entry"] > 0 for part in parts), (
                preset.id,
                member.params,
            )
            # Each entry comes in three sizes the page reads as given: over the
            # partition, stored once, and on one of the partition's GPUs. Every
            # part says how it is stored, whose it is and where the engine
            # keeps it.
            for part in parts:
                assert part["overhead"]["stored_in"] in (
                    "shared_pool",
                    "own_pool",
                    "preallocated_slots",
                ), (preset.id, member.params, part["name"])
                assert part["precision"]["label"] and part["precision"]["tensors"], (
                    preset.id,
                    member.params,
                    part["name"],
                )
                assert part["model"] in ("target", "draft", "target_and_draft"), (
                    preset.id,
                    member.params,
                    part["name"],
                )
                placement = part["placement"]
                assert (
                    part["one_copy_bytes_per_entry"] * placement["replicas"]
                    == part["bytes_per_entry"]
                ), (preset.id, member.params, part["name"])
                assert part["per_gpu_bytes_per_entry"] * kv["attention_shards"] == pytest.approx(
                    part["bytes_per_entry"]
                ), (preset.id, member.params, part["name"])
