"""Calibration tracks: the `calibration:` block, its multiplier, banner and metadata."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from launcher import calibration
from launcher import metadata
from public_api import sim_preset

SIM_DIR = Path(__file__).resolve().parents[1] / "presets" / "public_sim" / "Qwen4-35B-A3B-NVFP4"
LOR = SIM_DIR / "qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative_lor_b200vm.yaml"
CAYENNE = SIM_DIR / "qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative_cayenne.yaml"


def _block(path: Path = LOR) -> dict:
    return yaml.safe_load(path.read_text())["calibration"]


# ── the block validates ─────────────────────────────────────────────────────


@pytest.mark.parametrize("path", [LOR, CAYENNE], ids=["lor", "cayenne"])
def test_the_shipped_blocks_validate(path):
    parsed = calibration.parse(_block(path))
    assert parsed["recorded_on"]["gpu"] == "NVIDIA B200"
    assert parsed["gpu_time_multiplier"]["value"] > 0


def test_lor_calibrates_both_shapes_and_cayenne_only_chat():
    lor = calibration.parse(_block(LOR))
    assert {n: s["status"] for n, s in lor["shapes"].items()} == {
        "chat": "calibrated",
        "ctx8k": "calibrated",
    }
    assert lor["recorded_on"] == {
        "host": "lor-b200-vm",
        "gpu": "NVIDIA B200",
        "driver": "620.70.10",
    }
    cayenne = calibration.parse(_block(CAYENNE))
    assert cayenne["recorded_on"]["driver"] == "620.70.06"
    assert cayenne["shapes"]["chat"]["status"] == "calibrated"
    assert cayenne["shapes"]["ctx8k"]["status"] == "uncalibrated"
    assert "reference" not in cayenne["shapes"]["ctx8k"]


def _mutations():
    def drop(path):
        def run(block):
            node = block
            for key in path[:-1]:
                node = node[key]
            del node[path[-1]]

        return run

    def put(path, value):
        def run(block):
            node = block
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value

        return run

    return {
        "unknown top key": put(["gpu_time_multiplyer"], 1.0),
        "misspelled driver": put(["recorded_on", "drivr"], "1"),
        "missing fitted": drop(["fitted"]),
        "missing sim_commit": drop(["fitted", "sim_commit"]),
        "bad multiplier": put(["gpu_time_multiplier", "value"], -1),
        "string multiplier": put(["gpu_time_multiplier", "value"], "1.0"),
        "bad status": put(["gpu_time_multiplier", "status"], "guessed"),
        "no derived_from": drop(["gpu_time_multiplier", "derived_from"]),
        "bad shape status": put(["shapes", "chat", "status"], "done"),
        "calibrated without reference": drop(["shapes", "chat", "reference"]),
        "calibrated without tolerance": drop(["shapes", "chat", "tolerance"]),
        "unknown shape key": put(["shapes", "chat", "refrence"], {}),
        "unknown mode": put(["shapes", "chat", "tolerance", "off"], []),
        "bad band": put(["shapes", "chat", "tolerance", "replayssm_off", 0, "pct"], None),
        "band without basis": drop(["shapes", "chat", "tolerance", "replayssm_off", 0, "basis"]),
        "inverted range": put(
            ["shapes", "chat", "tolerance", "replayssm_off", 0, "concurrency"], [8, 4]
        ),
        "uncalibrated without reason": lambda b: b["shapes"].update(
            ctx8k={"status": "uncalibrated"}
        ),
    }


@pytest.mark.parametrize("name", sorted(_mutations()))
def test_a_malformed_block_fails(name):
    block = copy.deepcopy(_block(LOR))
    _mutations()[name](block)
    with pytest.raises(calibration.CalibrationError):
        calibration.parse(block)


def test_yaml_boolean_mode_keys_are_not_silently_accepted():
    """`off:` / `on:` load as booleans in YAML 1.1, which is why the modes are
    `replayssm_off` / `replayssm_on`."""
    block = yaml.safe_load("runs: {off: [a], on: [b]}")
    assert set(block["runs"]) == {False, True}


# ── the multiplier is taken from it ─────────────────────────────────────────


def _preset() -> dict:
    return {
        "deployment": "unified",
        "pools": {"main": {"groups": [{"replicas": 1, "worker": {"type": "speculative"}}]}},
    }


def test_the_multiplier_comes_from_the_block():
    block = _block(LOR)
    block["gpu_time_multiplier"]["value"] = 1.037
    preset = {**_preset(), "calibration": block}
    rest, parsed = calibration.split(preset)
    assert rest["pools"]["main"]["groups"][0]["worker"]["gpu_time_multiplier"] == 1.037
    assert "calibration" not in rest
    assert parsed["gpu_time_multiplier"]["value"] == 1.037
    assert "gpu_time_multiplier" not in preset["pools"]["main"]["groups"][0]["worker"]


def test_a_worker_that_sets_its_own_multiplier_is_refused():
    preset = {**_preset(), "calibration": _block(LOR)}
    preset["pools"]["main"]["groups"][0]["worker"]["gpu_time_multiplier"] = 1.0
    with pytest.raises(calibration.CalibrationError, match="owns it"):
        calibration.split(preset)


def test_a_preset_without_a_block_is_unchanged():
    preset = _preset()
    preset["pools"]["main"]["groups"][0]["worker"]["gpu_time_multiplier"] = 1.2
    rest, parsed = calibration.split(preset)
    assert rest is preset and parsed is None


@pytest.mark.parametrize("path", [LOR, CAYENNE], ids=["lor", "cayenne"])
def test_a_public_sim_member_carries_the_blocks_multiplier(path):
    loaded = sim_preset.load(path)
    value = calibration.parse(_block(path))["gpu_time_multiplier"]["value"]
    for member in sim_preset.members(loaded):
        assert member["pools"]["main"]["worker"]["gpu_time_multiplier"] == value
    assert loaded["calibration"]["gpu_time_multiplier"]["value"] == value


def test_a_public_sim_preset_without_a_block_loads_as_before():
    path = next(p for p in sim_preset.sim_preset_paths() if "Llama-3.1-8B" in str(p))
    assert "calibration" not in sim_preset.load(path)


def test_a_sim_preset_with_a_misspelled_block_key_fails(tmp_path):
    text = LOR.read_text().replace("fitted:", "fited:", 1)
    bad = tmp_path / LOR.parent.name / "bad.yaml"
    bad.parent.mkdir()
    bad.write_text(text)
    with pytest.raises(sim_preset.SimPresetError, match="fited"):
        sim_preset.load(bad)


def test_the_two_tracks_share_one_deployment_and_differ_in_the_block():
    lor, cayenne = (yaml.safe_load(p.read_text()) for p in (LOR, CAYENNE))
    assert lor["pools"] == cayenne["pools"] and lor["sweep"] == cayenne["sweep"]
    assert lor["calibration"]["recorded_on"]["host"] != cayenne["calibration"]["recorded_on"]["host"]


# ── the banner ──────────────────────────────────────────────────────────────


def test_the_banner_names_the_machine_and_the_tolerances():
    block = calibration.parse(_block(LOR))
    block["fitted"] = {"sim_commit": "09a3cf9e", "date": "2026-12-18"}
    block["gpu_time_multiplier"]["value"] = 1.0
    lines = calibration.banner(block)
    assert lines == [
        "Calibrated for: lor-b200-vm (NVIDIA B200, driver 620.70.10; ref T7 chat + T8 ctx8k; "
        "gpu_time_multiplier 1.000 fitted at 09a3cf9e on 2026-12-18; "
        "tol chat ±4.5% c<=32 / ±2.5% c>=64 (on tol not measured), "
        "ctx8k ±3.5% c<=64 / ±1% c>=128 (on tol not measured))"
    ]


def test_the_banner_names_the_uncalibrated_shapes():
    lines = calibration.banner(calibration.parse(_block(CAYENNE)))
    assert lines[0].startswith("Calibrated for: cayenne (NVIDIA B200, driver 620.70.06; ref 29777/29780 chat;")
    assert "tol chat ±6.5% c<=32 / ±5.5% c>=64" in lines[0] and "ctx8k" not in lines[0]
    assert len(lines) == 2 and lines[1].startswith("  UNCALIBRATED shapes: ctx8k (no prefix-hit-free")


def test_the_banner_without_a_block():
    assert calibration.banner(None) == ["UNCALIBRATED for this model"]


# ── run metadata ────────────────────────────────────────────────────────────


def test_shared_metadata_carries_the_full_block(tmp_path, monkeypatch):
    monkeypatch.setattr(metadata, "save_git_snapshot", lambda *a, **k: None)
    preset = {**_preset(), "calibration": _block(CAYENNE)}
    metadata.write_shared_metadata(tmp_path, preset)
    document = json.loads((tmp_path / "calibration.json").read_text())
    assert document["calibrated"] is True
    assert document["calibration"] == calibration.parse(_block(CAYENNE))
    assert document["calibration"]["shapes"]["ctx8k"]["status"] == "uncalibrated"
    assert json.loads((tmp_path / "preset.json").read_text())["calibration"]["recorded_on"]["host"] == "cayenne"


def test_shared_metadata_of_an_uncalibrated_preset_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(metadata, "save_git_snapshot", lambda *a, **k: None)
    metadata.write_shared_metadata(tmp_path, _preset())
    document = json.loads((tmp_path / "calibration.json").read_text())
    assert document == {"calibrated": False, "banner": ["UNCALIBRATED for this model"]}


def test_a_sweep_run_dir_records_the_track_in_its_manifest(tmp_path):
    parsed = calibration.parse(_block(LOR))
    params = {**_preset(), "io": {"log_dir": str(tmp_path)}, "_calibration": parsed}
    metadata.write_run_metadata(tmp_path, params, ["simulator", "run"])
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["calibration"]["calibration"] == parsed
    assert "_calibration" not in json.loads((tmp_path / "raw" / "params.json").read_text())


# ── the launcher prints it and does not leak it to the simulator ────────────


def _smoke_run_config(tmp_path: Path, block: dict | None) -> Path:
    preset = yaml.safe_load(Path("presets/unified_smoke.yaml").read_text())
    preset["io"]["log_dir"] = str(tmp_path / "run")
    if block is not None:
        preset["calibration"] = block
    path = tmp_path / "smoke.yaml"
    path.write_text(yaml.safe_dump(preset))
    return path


@pytest.mark.needs_binary
def test_the_launcher_prints_the_banner_and_applies_the_multiplier(tmp_path, capsys):
    from launcher.__main__ import main

    block = _block(LOR)
    block["gpu_time_multiplier"]["value"] = 1.05
    assert main([str(_smoke_run_config(tmp_path, block)), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Calibrated for: lor-b200-vm (NVIDIA B200, driver 620.70.10;" in out
    config = json.loads(out.strip().splitlines()[-1])
    assert config["pools"]["main"]["groups"][0]["worker"]["gpu_time_multiplier"] == 1.05
    assert "calibration" not in config and "_calibration" not in config


@pytest.mark.needs_binary
def test_the_launcher_says_when_a_preset_is_uncalibrated(tmp_path, capsys):
    from launcher.__main__ import main

    assert main([str(_smoke_run_config(tmp_path, None)), "--dry-run"]) == 0
    assert "UNCALIBRATED for this model" in capsys.readouterr().out


@pytest.mark.needs_binary
def test_the_launcher_refuses_a_misspelled_block(tmp_path, capsys):
    from launcher.__main__ import main

    block = _block(LOR)
    block["recorded_on"]["drivr"] = block["recorded_on"].pop("driver")
    assert main([str(_smoke_run_config(tmp_path, block)), "--dry-run"]) == 2
    assert "calibration.recorded_on: unknown key(s) ['drivr']" in capsys.readouterr().err
