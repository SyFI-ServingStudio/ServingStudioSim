"""MiniMax-M4 presets build through the real binary: colocated DSpark smoke, recommended PD."""

import json

import pytest


@pytest.mark.usefixtures("debug_sim_bin")
def test_minimax_m4_dspark_preset_builds_its_cost_tree(tmp_path):
    from launcher.__main__ import main as launcher_main
    from launcher.exec import REPO_ROOT

    skeleton = tmp_path / "backends.yaml"
    preset = REPO_ROOT / "presets" / "minimax_m4_smoke.yaml"
    build = ["--build-type", "debug", "--no-analyze"]
    assert launcher_main([*build, "--emit-backends", str(skeleton), str(preset)]) == 0
    text = skeleton.read_text()
    for location in (
        "main/unified.moe.mega_moe",
        "main/unified.attn_decode",
        "main/unified.draft.lm_head",
    ):
        assert location in text, location


# The 11:1 pairing with a 32-GPU decode, as the preset's header gives it.
EP32 = [
    "pools.prefill.groups.0.replicas=11",
    "pools.decode.groups.0.arch.dp_size=32",
    "pools.decode.groups.0.arch.num_redundant_experts=32",
    "pools.decode.groups.0.worker.attn_gpu_memory_gb=155.0",
    "workload.max_concurrency=3313",
]


@pytest.mark.presets
@pytest.mark.needs_binary
@pytest.mark.needs_db
@pytest.mark.parametrize("overrides", [[], EP32], ids=["ep64", "ep32"])
def test_minimax_m4_pd_preset_builds_and_is_measured(tmp_path, overrides):
    """The recommended PD deployment builds, hand-off and write-back included, and profile.db
    holds every row it asks for. Its own trace is generated, so a tracked one stands in."""
    from launcher.__main__ import main as launcher_main
    from launcher.exec import REPO_ROOT

    preset = REPO_ROOT / "presets" / "minimax_m4_pd_b300.yaml"
    header = preset.read_text().split("deployment:")[0]
    for override in overrides:
        assert f"--override {override}" in header, override
    missing = tmp_path / "missing.json"
    args = [str(preset), "--export-missing", str(missing)]
    for override in [
        *overrides,
        f"io.log_dir={tmp_path / 'run'}",
        'workload.trace_files=["trace/glm53_flash_pd_pp_smoke.csv"]',
        'workload.input_file_tags=["speculative"]',
    ]:
        args += ["--override", override]
    assert launcher_main(args) == 0
    assert json.loads(missing.read_text())["units"] == []
