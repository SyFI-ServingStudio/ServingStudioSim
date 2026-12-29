"""`python -m launcher <preset> --weight-report[-json]`: one weight report per
distinct candidate, structure only, its totals checked against model.work."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from launcher import kv_report, weight_report
from launcher.__main__ import parse_simulation_args

REPO_ROOT = Path(__file__).resolve().parents[1]


def _config(log_dir: str, *, worker: str = "whole_prompt", arch_type: str = "llama3_dense") -> dict:
    return {
        "deployment": "unified",
        "workload": {"request_rate": 1.0},
        "io": {"log_dir": log_dir},
        "pools": {
            "main": {
                "groups": [
                    {"gpu": "NVIDIA H200", "arch": {"type": arch_type}, "worker": {"type": worker}}
                ]
            }
        },
    }


@pytest.fixture
def binary(monkeypatch):
    """The `weights` binary, answering from `outputs` keyed by arch type."""
    calls = SimpleNamespace(argv=[], outputs={})

    def run_sync(spec):
        calls.argv.append(list(spec.argv))
        config = yaml.safe_load(Path(spec.argv[2]).read_text())
        arch = config["pools"]["main"]["groups"][0]["arch"]["type"]
        return SimpleNamespace(output=calls.outputs[arch], stderr="", exit_code=0, succeeded=True)

    monkeypatch.setattr(kv_report._PROCESS_SUPERVISOR, "run_sync", run_sync)
    monkeypatch.setattr(kv_report, "_build_subprocess_env", lambda: {})
    return calls


def test_only_gpu_replicas_and_arch_split_a_report():
    groups = weight_report.group_by_weight_report(
        [
            _config("logs/a"),
            _config("logs/b", worker="other"),
            _config("logs/c", arch_type="llama3_dense_tp"),
        ]
    )
    assert [[c["io"]["log_dir"] for c in g] for g in groups] == [["logs/a", "logs/b"], ["logs/c"]]


def test_json_runs_the_weights_subcommand_once_per_distinct_config(binary, capsys):
    report = json.dumps({"schema_version": 1, "pools": []})
    binary.outputs = {"llama3_dense": report}

    configs = [_config("logs/a"), _config("logs/b", worker="other")]
    assert weight_report.report_weights(configs, "debug", as_json=True) == 0

    (argv,) = binary.argv
    assert argv[1] == "weights" and "--json" in argv
    assert json.loads(capsys.readouterr().out) == {
        "schema_version": kv_report.SCHEMA_VERSION,
        "reports": [{"log_dirs": ["logs/a", "logs/b"], "weights": json.loads(report)}],
    }


def test_flags_parse():
    args = parse_simulation_args(["p.yaml", "--weight-report-json"])
    assert args.weight_report_json and not args.weight_report and not args.kv_report_json


def _runnable(log_dir: Path, gpu: str, arch: dict) -> dict:
    return {
        "deployment": "unified",
        "workload": {
            "trace_files": ["trace/smoke.csv"],
            "input_file_format": "text-generation-independent",
            "arrival_mode": "trace_timed",
        },
        "io": {"log_dir": str(log_dir)},
        "pools": {
            "main": {
                "groups": [
                    {"gpu": gpu, "replicas": 1, "arch": arch, "worker": {"type": "whole_prompt"}}
                ]
            }
        },
    }


# (name, gpu, arch, model.work config, norms model.work leaves out of its total)
CASES = [
    (
        "dense",
        "NVIDIA H200",
        {"type": "llama3_dense_tp", "model_config": "model/config/llama3_8b.json", "tp_size": 2},
        "llama3_8b",
        False,
    ),
    (
        "moe",
        "NVIDIA B200",
        {
            "type": "qwen3_vllm_moe_dp_attn_ep_ffn",
            "routing": "uniform",
            "model_config": "model/config/qwen3_235b_fp8.json",
            "fp8": True,
            "attn_tp_size": 4,
            "ep_size": 4,
        },
        "qwen3_235b_fp8",
        True,
    ),
    (
        "hybrid_sparse",
        "NVIDIA B200",
        {
            "type": "glm53_flash_vllm_nvfp4_dp_attn_ep_moe",
            "routing": "uniform",
            "model_config": "model/config/glm53_flash_nvfp4.json",
            "ep_size": 8,
            "cudagraph_capture_sizes": [],
        },
        "glm53_flash_nvfp4",
        False,
    ),
    (
        "shared_kv_sparse",
        "NVIDIA B300",
        {
            "type": "minimax_m4_dp_attn_ep_moe_dspark",
            "routing": "uniform",
            "model_config": "model/config/minimax_m4.json",
            "dp_size": 8,
            "draft_tokens": 0,
            "fp8": True,
            "cudagraph_capture_sizes": [],
        },
        "minimax_m4",
        False,
    ),
]


@pytest.mark.usefixtures("debug_build")
@pytest.mark.parametrize(
    "name,gpu,arch,work_config,work_skips_norms", CASES, ids=[c[0] for c in CASES]
)
def test_totals_match_model_work(
    tmp_path, monkeypatch, capsys, name, gpu, arch, work_config, work_skips_norms
):
    import launcher.exec as exec_module
    from launcher import __main__ as main_module
    from model.work import Workload, load_model

    preset_path = tmp_path / f"{name}.yaml"
    preset_path.write_text(yaml.safe_dump(_runnable(tmp_path / name, gpu, arch)))
    monkeypatch.setattr(exec_module, "cargo_build", lambda build_type, **kwargs: True)
    monkeypatch.setenv("VIBESIM_PROFILE_DB", str(tmp_path / "absent.db"))

    assert (
        main_module.main([str(preset_path), "--weight-report-json", "--build-type", "release"]) == 0
    )
    (report,) = json.loads(capsys.readouterr().out)["reports"]
    (pool,) = report["weights"]["pools"]
    (model,) = pool["weights"]["models"]
    summary = model["summary"]
    by_role = {row["role"]: row for row in model["by_role"]}

    work = load_model(REPO_ROOT / f"model/config/{work_config}.json").label(
        Workload.causal_lm(decode=[1024], sampled=1)
    )
    norms = by_role["norms"]["params"] if work_skips_norms else 0
    assert summary["params"] - norms == work.params["total"]
    assert summary["active_params_per_token"] - norms == work.params["activated"]["with_embed_head"]
    assert sum(row["params"] for row in model["by_role"]) == summary["params"]
    assert by_role["embedding"]["params"] == work.params["breakdown"]["embedding"]
    assert by_role["lm_head"]["params"] == work.params["breakdown"]["lm_head"]

    # Every GPU of the replica holds its share; the per-GPU bytes sum to at
    # least one copy of the model.
    gpus = report["weights"]["pools"][0]["weights"]["gpus_per_replica"]
    assert sum(summary["per_gpu_bytes_by_stage"]) * gpus >= summary["bytes"] * 0.999
    if "routed_experts" in by_role:
        (bank, *_) = model["decode_reads"]["expert_banks"]
        assert bank["experts_per_gpu"] * gpus >= bank["experts"]


def _checkpoint_params(repo: str, num_layers: int) -> int | None:
    """Parameters of a locally cached HF checkpoint's language model, summed
    from its safetensors headers: no vision tower, no layer at or past
    `num_layers` (the MTP layer), no quantization scales; packed NVFP4 bytes
    count two parameters. `None` when the snapshot is not cached."""
    import math
    import os
    import re
    import struct

    from huggingface_hub.constants import HF_HUB_CACHE

    snapshots = sorted(
        Path(
            os.environ.get("HF_HUB_CACHE", HF_HUB_CACHE),
            f"models--{repo.replace('/', '--')}",
            "snapshots",
        ).glob("*")
    )
    files = sorted(snapshots[-1].glob("*.safetensors")) if snapshots else []
    if not files:
        return None
    total = 0
    for path in files:
        with path.open("rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(size))
        for name, tensor in header.items():
            layer = re.search(r"\.layers\.(\d+)\.", name)
            if (
                name == "__metadata__"
                or "visual" in name
                or re.search(r"(weight_scale(_inv|_2)?|input_scale)$", name)
                or (layer and int(layer.group(1)) >= num_layers)
            ):
                continue
            total += math.prod(tensor["shape"]) * (2 if tensor["dtype"] == "U8" else 1)
    return total


# (checkpoint, decoder layers, the CASES entry whose report it should match)
CHECKPOINTS = [
    ("meta-llama/Llama-3.1-8B", 32, "dense"),
    ("Qwen/Qwen3-235B-A22B-Instruct-2507-FP8", 94, "moe"),
    ("nvidia/GLM-5.3-Flash-NVFP4", 45, "hybrid_sparse"),
    ("zai-org/GLM-5.3-Flash", 45, "hybrid_sparse"),
]


@pytest.mark.usefixtures("debug_build")
@pytest.mark.parametrize("repo,num_layers,case", CHECKPOINTS, ids=[c[0] for c in CHECKPOINTS])
def test_totals_match_the_cached_checkpoint(tmp_path, monkeypatch, capsys, repo, num_layers, case):
    import launcher.exec as exec_module
    from launcher import __main__ as main_module

    expected = _checkpoint_params(repo, num_layers)
    if expected is None:
        pytest.skip(f"{repo} is not in the local Hugging Face cache")
    name, gpu, arch, _, _ = next(c for c in CASES if c[0] == case)
    preset_path = tmp_path / f"{name}.yaml"
    preset_path.write_text(yaml.safe_dump(_runnable(tmp_path / name, gpu, arch)))
    monkeypatch.setattr(exec_module, "cargo_build", lambda build_type, **kwargs: True)
    monkeypatch.setenv("VIBESIM_PROFILE_DB", str(tmp_path / "absent.db"))

    assert (
        main_module.main([str(preset_path), "--weight-report-json", "--build-type", "release"]) == 0
    )
    (report,) = json.loads(capsys.readouterr().out)["reports"]
    assert report["weights"]["pools"][0]["weights"]["models"][0]["summary"]["params"] == expected
