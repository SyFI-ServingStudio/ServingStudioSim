"""Naming a recording by repository and revision instead of carrying it in git."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from launcher import corpus as corpus_module
from launcher.corpus import CorpusError, resolve_hf_references

SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A snapshot directory laid out the way the hub lays one out."""
    snapshot = tmp_path / "snapshot"
    (snapshot / "glm53").mkdir(parents=True)
    (snapshot / "glm53" / "manifest.json").write_text(json.dumps({"data_file": "routes.u16"}))
    (snapshot / "glm53" / "routes.u16").write_bytes(b"\x00\x01")
    requested: list[tuple[str, str, str]] = []

    def fake_download(repo, revision, path):
        requested.append((repo, revision, path))
        local = snapshot / path
        if not local.is_file():
            raise FileNotFoundError(path)
        return local

    monkeypatch.setattr(corpus_module, "_download", fake_download)
    return requested


def test_a_manifest_reference_also_fetches_the_payload_beside_it(hub):
    resolved = resolve_hf_references(
        {"arch": {"token_corpus_file": f"hf://datasets/uw/workload@{SHA}/glm53/manifest.json"}}
    )

    assert resolved["arch"]["token_corpus_file"].endswith("glm53/manifest.json")
    # The simulator resolves `data_file` relative to the manifest, so fetching
    # the manifest alone would leave it pointing at nothing.
    assert hub == [
        ("uw/workload", SHA, "glm53/manifest.json"),
        ("uw/workload", SHA, "glm53/routes.u16"),
    ]


def test_everything_that_is_not_a_reference_is_left_alone(hub):
    config = {
        "arch": {"expert_popularity_file": "presets/alignment/x/expert_popularity.json"},
        "workload": {"max_concurrency": 256, "tags": ["speculative"], "rate": None},
    }

    assert resolve_hf_references(config) == config
    assert hub == []


@pytest.mark.parametrize(
    "reference",
    [
        # A branch or tag can move, and a corpus that moved under a built config
        # reprices every profiled shape instead of failing.
        "hf://datasets/uw/workload@main/glm53/manifest.json",
        "hf://datasets/uw/workload@v1.0/glm53/manifest.json",
        f"hf://datasets/corpora@{SHA}/glm53/manifest.json",
        "hf://datasets/uw/workload/glm53/manifest.json",
        # Captures live in a dataset repo; a model-repo reference is refused.
        f"hf://uw/corpora@{SHA}/glm53/manifest.json",
    ],
)
def test_a_reference_without_a_pinned_commit_is_refused(hub, reference):
    with pytest.raises(CorpusError, match="commit sha"):
        resolve_hf_references({"token_corpus_file": reference})


def test_a_payload_that_cannot_be_fetched_is_a_corpus_error(hub, tmp_path):
    """Callers catch only CorpusError, so the payload's fetch must raise it as the
    manifest's does, not the hub's own exception."""
    snapshot = tmp_path / "snapshot" / "glm53"
    (snapshot / "routes.u16").unlink()

    with pytest.raises(CorpusError, match="glm53/routes.u16"):
        resolve_hf_references(
            {"token_corpus_file": f"hf://datasets/uw/workload@{SHA}/glm53/manifest.json"}
        )


def test_a_manifest_whose_payload_lands_elsewhere_is_refused(tmp_path, monkeypatch):
    def fake_download(repo, revision, path):
        local = tmp_path / Path(path).name if path.endswith(".u16") else tmp_path / "a" / "b.json"
        local.parent.mkdir(parents=True, exist_ok=True)
        if path.endswith(".json"):
            local.write_text(json.dumps({"data_file": "routes.u16"}))
        else:
            local.write_bytes(b"")
        return local

    monkeypatch.setattr(corpus_module, "_download", fake_download)

    with pytest.raises(CorpusError, match="not where its manifest"):
        resolve_hf_references(
            {"token_corpus_file": f"hf://datasets/uw/workload@{SHA}/glm53/manifest.json"}
        )


def test_a_payload_in_a_subdirectory_of_its_manifest_resolves(tmp_path, monkeypatch):
    """The loader reads `data_file` relative to the manifest, subdirectories included."""
    snapshot = tmp_path / "snapshot"

    def fake_download(repo, revision, path):
        local = snapshot / path
        local.parent.mkdir(parents=True, exist_ok=True)
        if path.endswith(".json"):
            local.write_text(json.dumps({"data_file": "data/routes.u16"}))
        else:
            local.write_bytes(b"")
        return local

    monkeypatch.setattr(corpus_module, "_download", fake_download)

    resolved = resolve_hf_references(
        {"token_corpus_file": f"hf://datasets/uw/workload@{SHA}/glm53/manifest.json"}
    )
    assert resolved == {"token_corpus_file": str(snapshot / "glm53" / "manifest.json")}


def _corpus_preset(tmp_path):
    """The shipped SGLang preset, pointed at a hub corpus instead of a marginal."""
    raw = yaml.safe_load(Path("presets/glm52_nvfp4_b200_sglang_tp4_diverse.yaml").read_text())
    arch = raw["pools"]["main"]["groups"][0]["arch"]
    arch.pop("expert_popularity_file")
    arch.update(
        routing="corpus", token_corpus_file=f"hf://datasets/uw/workload@{SHA}/glm53/manifest.json"
    )
    path = tmp_path / "preset.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_emit_backends_hands_the_builder_a_path_not_a_reference(hub, tmp_path, monkeypatch):
    """Every entry that reaches the binary resolves references, not only a run."""
    import launcher.backends as backends_module
    from launcher.__main__ import main as launcher_main

    seen = []

    def fake_emit_roles(configs, _build_type):
        seen.extend(configs)
        return {}

    monkeypatch.setattr(backends_module, "emit_roles", fake_emit_roles)
    monkeypatch.setattr(backends_module, "render_skeleton", lambda *_: "")

    build = ["--build-type", "debug", "--no-analyze"]
    assert launcher_main([*build, "--emit-backends", "-", str(_corpus_preset(tmp_path))]) == 0
    assert seen and "hf://" not in json.dumps(seen)


def test_timing_predict_reads_the_preset_with_references_resolved(hub, tmp_path):
    from launcher.alignment import _load_simulation_preset

    preset = _load_simulation_preset(_corpus_preset(tmp_path))
    assert "hf://" not in json.dumps(preset)


def _direct_prediction(tmp_path):
    config_dir = tmp_path / "presets"
    config_dir.mkdir()
    cfg = {
        "arch": {
            "iter": {"token_corpus_file": f"hf://datasets/uw/workload@{SHA}/glm53/manifest.json"}
        },
        "cases_file": "predict_cases.yaml",
    }
    return config_dir / "predict.yaml", cfg


def test_a_direct_prediction_hands_the_binary_resolved_paths(hub, tmp_path):
    """`python -m launcher timing-predict` reads the config the user wrote."""
    from launcher.timing_predict import _binary_config, _resolved_config

    config_path, cfg = _direct_prediction(tmp_path)
    log_dir = tmp_path / "logs" / "run"
    log_dir.mkdir(parents=True)

    copy = _binary_config(config_path, _resolved_config(config_path, cfg), log_dir)

    written = json.loads(copy.read_text())
    assert copy.parent == log_dir
    assert "hf://" not in json.dumps(written)
    # The binary resolves cases_file against the config it reads.
    assert written["cases_file"] == str((config_path.parent / "predict_cases.yaml").resolve())
    # A config with nothing to resolve is handed over untouched.
    plain = {"arch": {"iter": {"token_corpus_file": "local/manifest.json"}}}
    assert _resolved_config(config_path, plain) is None
    assert _binary_config(config_path, None, log_dir) == config_path


def test_the_resolved_copy_is_written_only_under_the_run_directory_lease(
    hub, tmp_path, monkeypatch
):
    """A rerun waiting on the lease must not overwrite the config a running job reads."""
    import asyncio

    import launcher.timing_predict as timing_predict

    config_path, cfg = _direct_prediction(tmp_path)
    log_dir = tmp_path / "logs" / "run"
    cfg["log_dir"] = str(log_dir)
    config_path.write_text(json.dumps(cfg))
    copy = log_dir / "timing_predict_config.resolved.json"
    seen_before_lease = []

    class Lease:
        async def acquire(self):
            seen_before_lease.append(copy.exists())

        def release(self):
            pass

    class Leases:
        def run_directory(self, _log_dir):
            return Lease()

    class Stop(Exception):
        pass

    def stop(_build_type):
        raise Stop

    monkeypatch.setattr(timing_predict, "_LAUNCHER_LEASES", Leases())
    monkeypatch.setattr(timing_predict, "prepare_managed_job", lambda *_, **__: None)
    monkeypatch.setattr(timing_predict, "binary_path", stop)

    with pytest.raises(Stop):
        asyncio.run(timing_predict.run_one(config_path, "release", analysis="none"))

    assert seen_before_lease == [False]
    assert copy.is_file()


def test_an_error_file_left_by_an_earlier_run_is_cleared_before_the_binary_starts(
    hub, tmp_path, monkeypatch
):
    """The binary writes raw/error.json only on failure, and a failed run prints it:
    one left in the log_dir by an earlier run must not be reported as this run's cause."""
    import asyncio
    import contextlib

    import launcher.timing_predict as timing_predict

    config_path, cfg = _direct_prediction(tmp_path)
    log_dir = tmp_path / "logs" / "run"
    cfg["log_dir"] = str(log_dir)
    config_path.write_text(json.dumps(cfg))
    stale = log_dir / "raw" / "error.json"
    stale.parent.mkdir(parents=True)
    stale.write_text(json.dumps({"error": "need 1 idle GPU(s), found 0"}))
    seen_at_start = []

    class Lease:
        async def acquire(self):
            pass

        def release(self):
            pass

    class Leases:
        def run_directory(self, _log_dir):
            return Lease()

        @contextlib.asynccontextmanager
        async def profile_database(self, write):
            yield

    class Stop(Exception):
        pass

    async def run_logged_process(argv, *_args, **_kwargs):
        seen_at_start.append(stale.exists())
        assert argv[argv.index("--error-json") + 1] == str(stale)
        raise Stop

    monkeypatch.setattr(timing_predict, "_LAUNCHER_LEASES", Leases())
    monkeypatch.setattr(timing_predict, "prepare_managed_job", lambda *_, **__: None)
    monkeypatch.setattr(timing_predict, "binary_path", lambda _build_type: Path("simulator"))
    monkeypatch.setattr(timing_predict, "run_logged_process", run_logged_process)

    with pytest.raises(Stop):
        asyncio.run(timing_predict.run_one(config_path, "release", analysis="none"))

    assert seen_at_start == [False]
