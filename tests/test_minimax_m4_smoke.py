"""MiniMax-M4 smoke: the preset's colocated DSpark deployment builds through the real binary."""

import pytest


@pytest.mark.needs_binary
def test_minimax_m4_dspark_preset_builds_its_cost_tree(tmp_path):
    from launcher.__main__ import main as launcher_main
    from launcher.exec import REPO_ROOT

    skeleton = tmp_path / "backends.yaml"
    preset = REPO_ROOT / "presets" / "minimax_m4_smoke.yaml"
    assert launcher_main(["--emit-backends", str(skeleton), str(preset)]) == 0
    text = skeleton.read_text()
    for location in (
        "main/unified.moe_layers.moe.mega_moe",
        "main/unified.moe_layers.attn.qk_norm_rope_fp8_kv_write_pooled_index",
        "main/unified.draft.lm_head",
    ):
        assert location in text, location
