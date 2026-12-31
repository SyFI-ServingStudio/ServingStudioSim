"""A small simulation of every arch: it finishes its requests, and the analyzer
attributes its kernels to the semantic rows of the model."""

from __future__ import annotations

import copy
import csv
import json
import subprocess
from datetime import datetime
from functools import cache
from pathlib import Path

import pytest
import yaml

from launcher.__main__ import expand_preset
from launcher.exec import (
    REPO_ROOT,
    _build_subprocess_env,
    analyzer_binary_path,
    binary_path,
)
from launcher.metadata import save_params_json
from launcher.schema import build_cli_command
from launcher.schema.loader import Registry, schema_from_dict
from public_api import preset as public_preset
from public_api import sim_preset
from public_api.sources import introspect

pytestmark = [pytest.mark.presets, pytest.mark.needs_binary, pytest.mark.needs_db]

# Requests of trace/diverse_100.csv: enough for prefill chunks to mix with
# decode batches of several sizes.
REQUESTS = 24
MAX_REQUEST_TOKENS = 8000
MAX_OUTPUT_TOKENS = 200
ACCEPT_RATE = "0.6"

PUBLIC = [
    "DeepSeek-V4-Flash-0731/deepseek_v4_vllm_chunked_prefill",
    "DeepSeek-V4-Flash-0731/deepseek_v4_vllm_serial_streams_chunked_prefill",
    "DeepSeek-V4.1-Flash/deepseek_v41_vllm_chunked_prefill",
    "DeepSeek-V4.1-Flash/deepseek_v41_vllm_serial_streams_chunked_prefill",
    "DeepSeek-V4.1-Flash-1017/deepseek_v41_vllm_dp_attn_ep_moe_chunked_prefill",
    "DeepSeek-V4.1-Flash-1017/deepseek_v41_vllm_dp_attn_ep_moe_dspark_speculative",
    "DeepSeek-V4.1-Flash-1017/deepseek_v41_vllm_dspark_speculative",
    "Ergo/ergo_vllm_mxfp4_tp_attn_ep_moe_dspark_speculative",
    "Ergo/ergo_vllm_mxfp4_tp_attn_ep_moe_dspark_replicated_paged_fp8",
    "GLM-5.2-FP8/glm52_vllm_dsa_moe_whole_prompt",
    "GLM-5.2-NVFP4/glm52_sglang_nvfp4_tp_dsa_moe_chunked_prefill",
    "GLM-5.2-NVFP4/glm52_vllm_nvfp4_dp_attn_dsa_moe_chunked_prefill",
    "GLM-5.2-NVFP4/glm52_vllm_nvfp4_dsa_moe_chunked_prefill",
    "GLM-5.2-NVFP4/glm52_vllm_nvfp4_dsa_moe_speculative",
    "GLM-5.2-NVFP4/glm52_vllm_nvfp4_pp_dsa_moe_pipeline_chunked_prefill",
    "GLM-5.3-Flash/glm53_flash_vllm_fp8_dp_attn_ep_moe_chunked_prefill",
    "GLM-5.3-Flash/glm53_flash_vllm_fp8_kda_dsa_moe_chunked_prefill",
    "GLM-5.3-Flash/glm53_flash_vllm_fp8_pp_kda_dsa_moe_pipeline_chunked_prefill",
    "GLM-5.3-Flash-NVFP4/glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2_speculative",
    "GLM-5.3-Flash-NVFP4/glm53_flash_vllm_nvfp4_dp_attn_ep_moe_chunked_prefill",
    "GLM-5.3-Flash-NVFP4/glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2_speculative",
    "GLM-5.3-Flash-NVFP4/glm53_flash_vllm_nvfp4_kda_dsa_moe_chunked_prefill",
    "GLM-5.3-Flash-NVFP4/glm53_flash_vllm_nvfp4_pp_kda_dsa_moe_pipeline_chunked_prefill",
    "GLM-5.3-NVFP4/glm53_vllm_nvfp4_dsa_moe_dflash2_speculative",
    "GLM-5.4-NVFP4/glm54_vllm_nvfp4_dp_attn_ep_moe_chunked_prefill",
    "GLM-5.4-NVFP4/glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2_speculative",
    "Inkling-NVFP4/inkling_vllm_nvfp4_rel_attn_moe_chunked_prefill",
    "Kimi-K3.1-Pro-NVFP4/kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark_speculative",
    "Llama-3.1-8B/llama3_dense_tp_whole_prompt",
    "Llama-3.1-8B/llama3_dense_tp_pd",
    "MiMo-V2.6-Flash-RL/mimo_v2_vllm_fp8_swa_moe_chunked_prefill",
    "Qwen3-235B-A22B/qwen3_moe_dp_attn_ep_ffn_whole_prompt",
    "Qwen3-235B-A22B-FP8/qwen3_moe_fp8_dp_attn_ep_ffn_whole_prompt",
    "Qwen3-235B-A22B-FP8/qwen3_vllm_moe_dp_attn_ep_ffn_whole_prompt",
    "Qwen3.6-35B-A3B-FP8/qwen36_local_whole_prompt",
    "Qwen3.8-27B-NVFP4/qwen35_vllm_nvfp4_gdn_dense_chunked_prefill",
    "Qwen3.8-Flash-Next-NVFP4/qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative",
]

# Deployments the public site does not offer: the tracked presets that run them.
TRACKED = [
    "afd_smoke.yaml",
    "afd_smoke_fp8.json",
    "glm53_flash_b200_dflash2_colocated_smoke.yaml",
    "glm53_flash_b200_pd_pp4_dflash2_smoke.yaml",
    "unified_smoke.yaml",
    "minimax_m4_study/prefill/v31w300_cp2.yaml",
    "minimax_m4_study/prefill/v31w300_dp8.yaml",
    "minimax_m4_study/prefill/v31w300_pp2dp4.yaml",
    "minimax_m4_study/decode/v31_owner_g8_k7.yaml",
    "minimax_m4_study/decode/v31_dcp8_batch_k7.yaml",
    "minimax_m4_study/decode/v31_tp8_k7.yaml",
    "minimax_m4_study/decode_official/v31_dcp8_k7.yaml",
    "minimax_m4_study/decode_official/v31_tp7_batch_k7.yaml",
    "minimax_m4_study/pd/v31w300_pp2dp4_dp8_fixed.yaml",
]


DEEPSEEK_V41_DP = "DeepSeek-V4.1-Flash-1017/deepseek_v41_vllm_dp_attn_ep_moe_chunked_prefill"
DEEPSEEK_V41_DP_DSPARK = (
    "DeepSeek-V4.1-Flash-1017/deepseek_v41_vllm_dp_attn_ep_moe_dspark_speculative"
)
ERGO_DSPARK = "Ergo/ergo_vllm_mxfp4_tp_attn_ep_moe_dspark_speculative"
GLM52_DP = "GLM-5.2-NVFP4/glm52_vllm_nvfp4_dp_attn_dsa_moe_chunked_prefill"
HISPARSE = {
    "hisparse_buffer_tokens": 65536,
    "hisparse_miss_table": "model/hisparse/glm53_swe_rebench_ring_warm.json",
}
GLM52_MTP = "GLM-5.2-NVFP4/glm52_vllm_nvfp4_dsa_moe_speculative"
GLM53_DFLASH2 = "GLM-5.3-NVFP4/glm53_vllm_nvfp4_dsa_moe_dflash2_speculative"
GLM53_FLASH_DESIGN = (
    "GLM-5.3-Flash-NVFP4/glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2_speculative"
)
GLM53_FLASH_FORK = "GLM-5.3-Flash-NVFP4/glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2_speculative"


@cache
def _schema() -> Registry:
    return schema_from_dict(introspect(binary_path("release"), ["list-params"]))


def _tracked(name: str) -> dict:
    return yaml.safe_load((REPO_ROOT / "presets" / name).read_text())


def _public_pools(preset_id: str, **swept) -> dict:
    """The first member of a public sim preset with these swept values, on its
    arch preset's first capture's routing."""
    path = sim_preset.SIM_PRESET_ROOT / f"{preset_id}.yaml"
    member = next(
        member
        for member in sim_preset.members(sim_preset.load(path))
        if all(member["labels"][name] == value for name, value in swept.items())
    )
    pools = {}
    for role, pool in member["pools"].items():
        arch_path = public_preset.PRESET_ROOT / path.parent.name / f"{pool['arch_preset']}.yaml"
        arch = next(
            arch
            for arch in public_preset.members(public_preset.load(arch_path))
            if all(arch["labels"][name] == value for name, value in pool["arch_params"].items())
        )
        pools[role] = {
            "groups": [
                {
                    "gpu": arch["gpu"],
                    "replicas": pool["replicas"],
                    "arch": _schema().run_arch(arch["arch"]),
                    "worker": pool["worker"],
                }
            ]
        }
    return {"deployment": member["deployment"], "pools": pools}


def _ergo(arch_type: str, deployment: str, role: str, worker: dict, **arch_params) -> dict:
    """The public Ergo deployment without its draft, on uniform routes: the
    capture's routes are measured only for the verify batches."""
    (pool,) = _public_pools(ERGO_DSPARK, gpu="NVIDIA B200")["pools"].values()
    (group,) = pool["groups"]
    kept = (
        "model_config", "max_model_len",
        "prefill_cudagraph_capture_token_sizes", "decode_cudagraph_capture_request_sizes",
    )  # fmt: skip
    arch = {
        "type": arch_type,
        "routing": "uniform",
        **{key: group["arch"][key] for key in kept},
        **arch_params,
    }
    return {
        "deployment": deployment,
        "pools": {role: {"groups": [{**group, "arch": arch, "worker": worker}]}},
    }


def _public_variant(preset_id: str, arch: dict, worker: dict | None = None, **swept) -> dict:
    """A public deployment with arch (and worker) params the site does not offer."""
    tree = _public_pools(preset_id, **swept)
    (pool,) = tree["pools"].values()
    (group,) = pool["groups"]
    group["arch"].update(arch)
    group["worker"].update(worker or {})
    return tree


def _deepseek_v41_pp(arch_params: dict | None = None, **worker) -> dict:
    """The public DP4 vLLM deployment's checkpoint and routes on one-GPU stages,
    four unless told otherwise."""
    tree = _public_pools(DEEPSEEK_V41_DP, member="vllm")
    (group,) = tree["pools"]["main"]["groups"]
    kept = (
        "model_config", "fp8", "routing", "token_corpus_file", "max_model_len",
        "cudagraph_capture_sizes",
    )  # fmt: skip
    arch = {key: group["arch"][key] for key in kept if key in group["arch"]}
    group["arch"] = {"type": "deepseek_v41_vllm_pp", "pp_size": 4, **arch, **(arch_params or {})}
    group["worker"] = {
        "type": "pipeline_chunked_prefill",
        "max_batch_tokens": 2048,
        "max_num_seqs": group["worker"]["max_num_seqs"],
        "attn_gpu_memory_gb": group["worker"]["attn_gpu_memory_gb"],
        **worker,
    }
    return {"deployment": "pp", "pools": {"stage": {"groups": [group]}}}


def _glm53_dp_dflash2(**arch_params) -> dict:
    """The public GLM-5.3 + DFlash2 deployment with DP attention."""
    tree = _public_pools(GLM53_DFLASH2)
    (group,) = tree["pools"]["main"]["groups"]
    group["arch"] |= {"type": "glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2", **arch_params}
    # The public worker's bounded-future admission serves one attention rank.
    kept = ("type", "max_batch_tokens", "batch_policy", "draft_tokens", "attn_gpu_memory_gb")
    group["worker"] = {key: group["worker"][key] for key in kept}
    return tree


def _glm53_pd() -> dict:
    """The public GLM-5.2 four-stage pipeline prefilling for GLM-5.3 + DFlash2 with
    DP attention, on HiSparse: without it the draft's KV would grow with a context
    the prefill sends none of."""
    prefill = _public_pools("GLM-5.2-NVFP4/glm52_vllm_nvfp4_pp_dsa_moe_pipeline_chunked_prefill")
    decode = _glm53_dp_dflash2(**HISPARSE)
    (prefill_group,) = prefill["pools"]["stage"]["groups"]
    (decode_group,) = decode["pools"]["main"]["groups"]
    prefill_group["worker"]["pd_release"] = "retain"
    prefill_group["arch"]["max_model_len"] = decode_group["arch"]["max_model_len"]
    return {
        "deployment": "pd",
        "network": {"inter_fabric": "infiniband"},
        "pools": {"prefill": prefill["pools"]["stage"], "decode": decode["pools"]["main"]},
    }


def _llama_dp_decode() -> dict:
    """The tracked PD smoke with an attention-DP decode."""
    tree = _tracked("pd_smoke.yaml")
    (group,) = tree["pools"]["decode"]["groups"]
    group["arch"] = {
        "type": "llama3_dp_attn_tp_ffn",
        "model_config": group["arch"]["model_config"],
        "attn_tp_size": 1,
        "ffn_tp_size": 2,
    }
    return tree


# Wired, but not run here: profile.db lacks some of the rows the build asks for:
# - deepseek_v41_vllm_pp with engine=deepinfer (EP1 mega MoE);
# - deepseek_v41_vllm_dp_attn_ep_moe_dspark with engine=deepinfer and
#   force_load_balance=false (EPLB placement on the measured routes);
# - glm53_vllm_nvfp4_dsa_moe_dflash2 at ep_size=8;
# - glm52_vllm_nvfp4_dp_attn_dsa_moe with expert_exchange=mega_moe;
# - qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative with a BF16 KV or indexer cache,
#   uniform routes, or draft_tokens other than 3.
CASES = {
    **{preset_id: lambda preset_id=preset_id: _public_pools(preset_id) for preset_id in PUBLIC},
    **{name: lambda name=name: _tracked(name) for name in TRACKED},
    "deepseek_v41_dp_deepinfer": lambda: _public_pools(DEEPSEEK_V41_DP, member="deepinfer"),
    "deepseek_v41_dp_deepinfer_best": lambda: _public_pools(
        DEEPSEEK_V41_DP, member="deepinfer_best"
    ),
    "deepseek_v41_dp_dspark_deepinfer": lambda: _public_pools(
        DEEPSEEK_V41_DP_DSPARK, member="deepinfer"
    ),
    "deepseek_v41_dp_dspark_mega_moe": lambda: _public_pools(
        DEEPSEEK_V41_DP_DSPARK, member="vllm_mega_moe"
    ),
    "deepseek_v41_dp_dspark_prefill_every_3": lambda: _public_pools(
        DEEPSEEK_V41_DP_DSPARK, member="vllm_prefill_every_3"
    ),
    "deepseek_v41_pp4": _deepseek_v41_pp,
    "deepseek_v41_pp4_back_pass": lambda: _deepseek_v41_pp(back_flush="knee", back_cap="knee"),
    "deepseek_v41_pp2_folded": lambda: _deepseek_v41_pp(
        {"pp_size": 2, "stage_layers": "0-10,20-30;10-20,30-40"}, back_flush="every-step"
    ),
    "glm53_pd_pp4_dp_dflash2_hisparse": _glm53_pd,
    "glm52_mtp_index_share": lambda: _public_variant(GLM52_MTP, {"mtp_mode": "index_share"}),
    "glm52_mtp_ep8": lambda: _public_variant(
        GLM52_MTP, {"ep_size": 8, "nvl_num_gpu": 8, "max_model_len": 131072}
    ),
    "glm52_dp_hisparse": lambda: _public_variant(GLM52_DP, HISPARSE),
    "glm52_dp_hisparse_load_once": lambda: _public_variant(
        GLM52_DP, {**HISPARSE, "hisparse_prefill": "load_once"}
    ),
    "glm53_dp_dflash2": _glm53_dp_dflash2,
    "glm53_dp_dflash2_mega_moe": lambda: _glm53_dp_dflash2(expert_exchange="mega_moe"),
    "glm53_dp_dflash2_hisparse": lambda: _glm53_dp_dflash2(**HISPARSE),
    "glm53_flash_design_kda_tp8": lambda: _public_pools(GLM53_FLASH_DESIGN, kda_tp_gpus=8),
    "glm53_flash_design_mega_moe": lambda: _public_variant(
        GLM53_FLASH_DESIGN, {"expert_exchange": "mega_moe"}
    ),
    "glm53_flash_design_context_parallel": lambda: _public_variant(
        GLM53_FLASH_DESIGN, {"dsa_context_parallel": True}
    ),
    "ergo_tp8": lambda: _ergo(
        "ergo_vllm_mxfp4_tp_attn_ep_moe",
        "unified",
        "main",
        {"type": "chunked_prefill", "max_batch_tokens": 8192},
        tp_size=8,
        dp_size=1,
    ),
    "ergo_pp1": lambda: _ergo(
        "ergo_vllm_mxfp4_pp",
        "pp",
        "stage",
        {"type": "pipeline_chunked_prefill", "max_batch_tokens": 4096},
        pp_size=1,
    ),
    "llama_dp_decode": _llama_dp_decode,
}


def _write_trace(path: Path, speculative: bool, decode_only: bool) -> None:
    with (REPO_ROOT / "trace/diverse_100.csv").open(newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if int(row["input_len"]) + MAX_OUTPUT_TOKENS <= MAX_REQUEST_TOKENS
        ][:REQUESTS]
    for index, row in enumerate(rows):
        row["id"] = str(index)
        row["output_len"] = str(min(int(row["output_len"]), MAX_OUTPUT_TOKENS))
        if decode_only:
            # The whole prompt but its last token is resident.
            row["prefix_len"] = str(int(row["input_len"]) - 1)
            row["input_len"] = "1"
        if speculative:
            row["accept_rate"] = ACCEPT_RATE
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _config(deployment: dict, directory: Path) -> dict:
    tree = {
        "deployment": deployment["deployment"],
        "pools": copy.deepcopy(deployment["pools"]),
    }
    if "network" in deployment:
        tree["network"] = deployment["network"]
    groups = [group for pool in tree["pools"].values() for group in pool["groups"]]
    speculative = any("speculative" in group["worker"]["type"] for group in groups)
    trace = directory / "trace.csv"
    # These graphs run no prefill chunk.
    decode_only = any(
        "official" in group["arch"]["type"] or group["arch"].get("attention_placement") == "dcp"
        for group in groups
    )
    _write_trace(trace, speculative, decode_only)
    tree["workload"] = {
        "trace_files": [str(trace)],
        "input_file_format": "text-generation-independent",
        "input_file_tags": ["speculative"] if speculative else [],
        "arrival_mode": "trace_timed",
        "run_to_end": True,
    }
    tree["io"] = {"log_dir": str(directory / "run"), "log_output_token_times": True}
    (config,) = expand_preset(tree, _schema(), "the simulation")
    return config


def _simulator(config: dict, directory: Path, subcommand: str) -> subprocess.CompletedProcess:
    argv = build_cli_command(
        config, binary_path("release"), directory / "run_config.yaml", subcommand
    )
    env = {**_build_subprocess_env(), "RUST_LOG": "warn", "CUDA_VISIBLE_DEVICES": ""}
    return subprocess.run(argv, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)


def _run(tree: dict, directory: Path) -> Path:
    config = _config(tree, directory)
    result = _simulator(config, directory, "run")
    assert result.returncode == 0, result.stderr[-4000:]
    log_dir = Path(config["io"]["log_dir"])
    # The deployment as the launcher records it, which the analyzer reads.
    save_params_json(log_dir, config, datetime.now())
    return log_dir


# Cases whose workers no location map covers: all of them, or the pools named. Every
# other worker must be attributed.
UNATTRIBUTED: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(
        [
            *(name for name in PUBLIC if name.startswith("DeepSeek-V4-")),
            "Kimi-K3.1-Pro-NVFP4/kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark_speculative",
            GLM53_FLASH_DESIGN,
            GLM53_FLASH_FORK,
            "Qwen3-235B-A22B/qwen3_moe_dp_attn_ep_ffn_whole_prompt",
            "Qwen3-235B-A22B-FP8/qwen3_moe_fp8_dp_attn_ep_ffn_whole_prompt",
            "afd_smoke.yaml",
            "afd_smoke_fp8.json",
            "glm53_flash_b200_dflash2_colocated_smoke.yaml",
            "minimax_m4_study/decode_official/v31_dcp8_k7.yaml",
            "minimax_m4_study/decode_official/v31_tp7_batch_k7.yaml",
            # DeepInfer's kernels are other calls.
            "deepseek_v41_dp_deepinfer",
            "deepseek_v41_dp_deepinfer_best",
            "deepseek_v41_dp_dspark_deepinfer",
            # A stage of two layer ranges.
            "deepseek_v41_pp2_folded",
            "glm52_dp_hisparse",
            *(name for name in CASES if name.startswith(("glm53_dp_", "glm53_flash_design_"))),
            "ergo_tp8",
            "ergo_pp1",
            "glm52_dp_hisparse_load_once",
        ],
        (),
    ),
    "glm53_flash_b200_pd_pp4_dflash2_smoke.yaml": ("decode",),
    "glm53_pd_pp4_dp_dflash2_hisparse": ("decode",),
    "llama_dp_decode": ("decode",),
}


@pytest.fixture(scope="module")
def analyzer() -> Path:
    path = analyzer_binary_path("release")
    assert path.is_file(), "no release analyzer: run with `-m presets`, which builds it"
    return path


def _worker_ladders(analyzer: Path, run: Path) -> dict[str, list[dict]]:
    """Each optimality mode's worker ladders."""
    command = [str(analyzer), "run", str(run), "optimality", "kernel-time-share"]
    env = {**_build_subprocess_env(), "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    output = result.stdout + result.stderr
    assert result.returncode == 0 and " failed: " not in output, output[-4000:]
    return {
        mode: json.loads((run / "payloads" / f"{mode}_waterfall.json").read_text())[
            "worker_kernel_ladders"
        ]
        for mode in ("optimality", "optimality_batch_locked")
    }


@pytest.mark.parametrize("name", CASES)
def test_a_small_simulation_runs_and_is_attributed(name, sim_bin, analyzer, tmp_path):
    run = _run(CASES[name](), tmp_path)

    assert json.loads((run / "summary.json").read_text())["requests_finished"] == REQUESTS
    unattributed = UNATTRIBUTED.get(name)
    for mode, ladders in _worker_ladders(analyzer, run).items():
        assert ladders, mode
        for ladder in ladders:
            pool = ladder["key"].split("/")[0]
            covered = unattributed is None or (unattributed != () and pool not in unattributed)
            attributed = any(
                (kernel.get("necessary_work") or {}).get("semantics")
                for kernel in ladder["kernels"]
            )
            assert attributed == covered, (mode, ladder["key"])


def _on_worker(tree: dict, deployment: str, worker: dict) -> dict:
    """The arch of `tree`'s only pool, on another deployment and worker."""
    ((group,),) = (pool["groups"] for pool in tree["pools"].values())
    return {
        "deployment": deployment,
        "pools": {"main": {"groups": [{**group, "worker": worker}]}},
    }


@pytest.mark.parametrize(
    ("name", "worker", "error"),
    [
        ("glm52_dp_hisparse_load_once", {"type": "whole_prompt"}, "split with host memory"),
        ("ergo_pp1", {"type": "whole_prompt"}, "deployment `pp`"),
        ("ergo_pp1", {"type": "chunked_prefill", "max_batch_tokens": 4096}, "deployment `pp`"),
    ],
)
def test_a_worker_refuses_an_arch_it_does_not_serve(name, worker, error, sim_bin, tmp_path):
    config = _config(_on_worker(CASES[name](), "unified", worker), tmp_path)
    result = _simulator(config, tmp_path, "kv-cache")

    assert result.returncode != 0
    assert error in result.stderr


def test_a_run_whose_log_cannot_be_written_fails(sim_bin, tmp_path):
    """It also publishes no summary, not even the one an earlier run left."""
    config = _config(CASES["ergo_tp8"](), tmp_path)
    log_dir = Path(config["io"]["log_dir"])
    # A directory where the parquet goes, with a file in it: neither replaced nor removed.
    (log_dir / "raw/request_slo.parquet/x").mkdir(parents=True)
    (log_dir / "summary.json").write_text("{}")
    result = _simulator(config, tmp_path, "run")

    assert result.returncode != 0
    assert "request_slo" in result.stderr
    assert not (log_dir / "summary.json").exists()


def test_a_run_leaves_a_timing_prediction_alone(sim_bin, tmp_path):
    config = _config(CASES["ergo_tp8"](), tmp_path)
    raw = Path(config["io"]["log_dir"]) / "raw"
    (raw / "cost_log").mkdir(parents=True)
    prediction = [raw / "prediction_provenance.json", raw / "cost_log/worker_predict_0.parquet"]
    for path in prediction:
        path.write_text("{}")
    result = _simulator(config, tmp_path, "run")

    assert result.returncode != 0
    assert "holds a timing prediction" in result.stderr
    assert sorted(path for path in raw.rglob("*") if path.is_file()) == sorted(prediction)


@pytest.mark.parametrize("name", ["glm53_dp_dflash2", GLM53_FLASH_FORK])
def test_a_speculative_decode_runs_up_to_the_context_limit(name, sim_bin, tmp_path):
    """Requests that fill their context: their last verifies are clipped at max_model_len."""
    config = _config(CASES[name](), tmp_path)
    ((group,),) = (pool["groups"] for pool in config["pools"].values())
    (trace,) = config["workload"]["trace_files"]
    with Path(trace).open(newline="") as stream:
        rows = list(csv.DictReader(stream))[:8]
    for row in rows:
        row["input_len"] = str(group["arch"]["max_model_len"] - int(row["output_len"]))
    with Path(trace).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = _simulator(config, tmp_path, "run")

    assert result.returncode == 0, result.stderr[-4000:]
    summary = json.loads((Path(config["io"]["log_dir"]) / "summary.json").read_text())
    assert summary["requests_finished"] == len(rows)
