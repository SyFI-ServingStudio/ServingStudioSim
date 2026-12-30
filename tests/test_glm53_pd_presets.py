"""The recommended GLM-5.3 and GLM-5.3-Flash PD presets build through the real binary."""

import json

import pytest


@pytest.mark.presets
@pytest.mark.needs_binary
@pytest.mark.needs_db
@pytest.mark.parametrize("name", ["glm53_pd_b200", "glm53_flash_pd_b200"])
def test_glm53_pd_preset_builds_and_is_measured(tmp_path, name):
    """The deployment builds and profile.db holds every row it asks for. Its own trace is
    generated, so a tracked one stands in."""
    from launcher.__main__ import main as launcher_main
    from launcher.exec import REPO_ROOT

    missing = tmp_path / "missing.json"
    args = [str(REPO_ROOT / "presets" / f"{name}.yaml"), "--export-missing", str(missing)]
    for override in [
        f"io.log_dir={tmp_path / 'run'}",
        'workload.trace_files=["trace/glm53_flash_pd_pp_smoke.csv"]',
        'workload.input_file_tags=["speculative"]',
    ]:
        args += ["--override", override]
    assert launcher_main(args) == 0
    assert json.loads(missing.read_text())["units"] == []
