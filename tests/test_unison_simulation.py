"""A small simulation of every arch that has a Unison program, priced both ways.

``arch.unison`` only changes how an iteration is priced, so the hand-written and
the Unison run must schedule alike: the same iterations, and the same time for
every request up to the float order of the per-iteration sums. The analyzer must
give both the same optimality ladder, and attribute both to the same semantic rows.
"""

from __future__ import annotations

import copy
import csv
import json
import subprocess
from datetime import datetime
from functools import cache
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from launcher.__main__ import expand_preset
from launcher.exec import (
    REPO_ROOT,
    _build_subprocess_env,
    analyzer_binary_path,
    binary_path,
    cargo_build,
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

# Relative difference allowed in a request's times: the Unison program adds an
# iteration's slot times in another order.
RELATIVE_TOLERANCE = 1e-6
# `logging_time` is the simulation tick a finished request is written in: a last
# digit across a tick's edge moves it by one (`workload.tick_dt_us`).
TICK_MS = 0.1

PUBLIC = [
    "DeepSeek-V4-Flash-0731/deepseek_v4_vllm_chunked_prefill",
    "DeepSeek-V4-Flash-0731/deepseek_v4_vllm_serial_streams_chunked_prefill",
    "DeepSeek-V4.1-Flash/deepseek_v41_vllm_chunked_prefill",
    "DeepSeek-V4.1-Flash/deepseek_v41_vllm_serial_streams_chunked_prefill",
    "DeepSeek-V4.1-Flash-1017/deepseek_v41_vllm_dp_attn_ep_moe_chunked_prefill",
    "DeepSeek-V4.1-Flash-1017/deepseek_v41_vllm_dp_attn_ep_moe_dspark_speculative",
    "DeepSeek-V4.1-Flash-1017/deepseek_v41_vllm_dspark_speculative",
    "Ergo/ergo_vllm_mxfp4_tp_attn_ep_moe_dspark_speculative",
    "GLM-5.2-FP8/glm52_vllm_dsa_moe_hp_unified",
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
    "Inkling-NVFP4/inkling_vllm_nvfp4_rel_attn_moe_chunked_prefill",
    "Kimi-K3.1-Pro-NVFP4/kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark_speculative",
    "Llama-3.1-8B/llama3_dense_tp_barebone",
    "Llama-3.1-8B/llama3_dense_tp_pd",
    "MiMo-V2.6-Flash-RL/mimo_v2_vllm_fp8_swa_moe_chunked_prefill",
    "Qwen3-235B-A22B/qwen3_moe_dp_attn_ep_ffn_hp_unified",
    "Qwen3-235B-A22B-FP8/qwen3_moe_fp8_dp_attn_ep_ffn_hp_unified",
    "Qwen3-235B-A22B-FP8/qwen3_vllm_moe_dp_attn_ep_ffn_hp_unified",
    "Qwen3.6-35B-A3B-FP8/qwen36_local_barebone",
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
GLM52_TP = "GLM-5.2-NVFP4/glm52_vllm_nvfp4_dsa_moe_chunked_prefill"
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
                    "arch": arch["arch"],
                    "worker": pool["worker"],
                }
            ]
        }
    return {"deployment": member["deployment"], "pools": pools}


def _ergo(arch_type: str, deployment: str, role: str, worker: dict, **arch_params) -> dict:
    """The public Ergo deployment without its draft, on uniform routes: the
    capture's routes are measured only for the verify batches."""
    (pool,) = _public_pools(ERGO_DSPARK)["pools"].values()
    (group,) = pool["groups"]
    kept = ("model_config", "max_model_len")
    arch = {"type": arch_type, **{key: group["arch"][key] for key in kept}, **arch_params}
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
    kept = ("model_config", "fp8", "routing", "token_corpus_file", "max_model_len")
    arch = {key: group["arch"][key] for key in kept if key in group["arch"]}
    group["arch"] = {"type": "deepseek_v41_vllm_pp", "pp_size": 4, **arch, **(arch_params or {})}
    group["worker"] = {
        "type": "pipeline_chunked_prefill",
        "max_batch_tokens": 2048,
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
    decode = _glm53_dp_dflash2(hisparse_buffer_tokens=65536)
    (prefill_group,) = prefill["pools"]["stage"]["groups"]
    (decode_group,) = decode["pools"]["main"]["groups"]
    prefill_group["worker"]["pd_release"] = "retain"
    prefill_group["arch"]["max_model_len"] = decode_group["arch"]["max_model_len"]
    return {
        "deployment": "pd",
        "network": {"inter_fabric": "infiniband"},
        "pools": {"prefill": prefill["pools"]["stage"], "decode": decode["pools"]["main"]},
    }


def _minimax_m4_hisparse(**arch_params) -> dict:
    """The tracked MiniMax-M4 decode with its KV cache in host memory. The buffer is
    shorter than most prompts and the misses are made up: the repository has no
    table for this model."""
    tree = _tracked("minimax_m4_study/decode/v31_owner_g8_k7.yaml")
    pool = tree["pools"]["main"]
    (group,) = pool["groups"]
    group["arch"] |= {
        "hisparse_buffer_tokens": 2048,
        "hisparse_gpus_per_node": 8,
        "hisparse_miss_table": {
            "source": "synthetic, for tests",
            "top_k": 2048,
            "widths": [1, 8],
            "ctx_points": [2048.0, 8192.0],
            "buffers": [
                {
                    "buffer_tokens": 2048,
                    "misses_per_layer": [[101.3, 307.9], [399.7, 1203.1]],
                    "prefetchable_fraction": [[0.0, 0.0], [0.0, 0.0]],
                }
            ],
        },
        **arch_params,
    }
    group["arch"] = {key: value for key, value in group["arch"].items() if value is not None}
    return {"deployment": tree["deployment"], "pools": {"main": pool}}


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


# Wired, but not run here: profile.db lacks some of the rows either build asks for
# (the same count of specs for both, by `--cache-report`):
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
    "glm52_dp_hisparse": lambda: _public_variant(GLM52_DP, {"hisparse_buffer_tokens": 65536}),
    "glm53_dp_dflash2": _glm53_dp_dflash2,
    "glm53_dp_dflash2_mega_moe": lambda: _glm53_dp_dflash2(expert_exchange="mega_moe"),
    "glm53_dp_dflash2_hisparse": lambda: _glm53_dp_dflash2(hisparse_buffer_tokens=65536),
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
        ep_fabric="nvlink",
    ),
    # One stage: between stages the Unison program sends the residual in FP32 (6
    # bytes per hidden element), the hand-written arch counts it as BF16 (4).
    "ergo_pp1": lambda: _ergo(
        "ergo_vllm_mxfp4_pp",
        "pp",
        "stage",
        {"type": "pipeline_chunked_prefill", "max_batch_tokens": 4096},
        pp_size=1,
    ),
    "minimax_m4_owner_hisparse": _minimax_m4_hisparse,
    "minimax_m4_dp8_hisparse_load_once": lambda: _minimax_m4_hisparse(
        type="minimax_m4_dp_attn_ep_moe_dspark",
        dp_size=8,
        tp_size=None,
        attention_prologue=None,
        hisparse_prefill="load_once",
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


def _config(deployment: dict, directory: Path, unison: bool) -> dict:
    tree = {
        "deployment": deployment["deployment"],
        "pools": copy.deepcopy(deployment["pools"]),
    }
    if "network" in deployment:
        tree["network"] = deployment["network"]
    groups = [group for pool in tree["pools"].values() for group in pool["groups"]]
    for group in groups:
        group["arch"]["unison"] = unison
        # A miss table written out in the deployment becomes the file the param names.
        if isinstance(table := group["arch"].get("hisparse_miss_table"), dict):
            path = directory / "hisparse_miss_table.json"
            path.write_text(json.dumps(table))
            group["arch"]["hisparse_miss_table"] = str(path)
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
    tree["io"] = {"log_dir": str(directory / "run"), "log_output_token_times": True, "quiet": True}
    (config,) = expand_preset(tree, _schema(), "the comparison")
    return config


def _simulator(config: dict, directory: Path, subcommand: str) -> subprocess.CompletedProcess:
    argv = build_cli_command(
        config, binary_path("release"), directory / "run_config.yaml", subcommand
    )
    env = {**_build_subprocess_env(), "RUST_LOG": "warn", "CUDA_VISIBLE_DEVICES": ""}
    return subprocess.run(argv, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)


def _run(tree: dict, directory: Path, unison: bool) -> Path:
    directory.mkdir()
    config = _config(tree, directory, unison)
    result = _simulator(config, directory, "run")
    assert result.returncode == 0, result.stderr[-4000:]
    log_dir = Path(config["io"]["log_dir"])
    # The deployment as the launcher records it, which the analyzer reads.
    save_params_json(log_dir, config, datetime.now())
    return log_dir


def _iterations(run: Path) -> dict[str, int]:
    logs = sorted((run / "raw" / "cost_log").glob("*.parquet"))
    assert logs
    return {log.stem: pq.read_metadata(log).num_rows for log in logs}


# Cases whose workers no location map covers, hand-written or Unison: all of them, or
# the pools named. Every other Unison worker must be attributed.
UNATTRIBUTED: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(
        [
            *(name for name in PUBLIC if name.startswith("DeepSeek-")),
            "Kimi-K3.1-Pro-NVFP4/kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark_speculative",
            GLM53_FLASH_DESIGN,
            GLM53_FLASH_FORK,
            "Qwen3-235B-A22B/qwen3_moe_dp_attn_ep_ffn_hp_unified",
            "Qwen3-235B-A22B-FP8/qwen3_moe_fp8_dp_attn_ep_ffn_hp_unified",
            "afd_smoke.yaml",
            "afd_smoke_fp8.json",
            "glm53_flash_b200_dflash2_colocated_smoke.yaml",
            "minimax_m4_study/decode/v31_tp8_k7.yaml",
            "minimax_m4_study/decode_official/v31_dcp8_k7.yaml",
            "minimax_m4_study/decode_official/v31_tp7_batch_k7.yaml",
            *(name for name in CASES if name.startswith("deepseek_v41_")),
            "glm52_dp_hisparse",
            *(name for name in CASES if name.startswith(("glm53_dp_", "glm53_flash_design_"))),
            "ergo_tp8",
            "ergo_pp1",
            "minimax_m4_owner_hisparse",
            "minimax_m4_dp8_hisparse_load_once",
        ],
        (),
    ),
    "glm53_flash_b200_pd_pp4_dflash2_smoke.yaml": ("decode",),
    "glm53_pd_pp4_dp_dflash2_hisparse": ("decode",),
    "llama_dp_decode": ("decode",),
}
# Cases whose hand-written ladder is not the reference, and why.
LADDER_DIFFERS = {
    # The concurrent shared and routed experts are a rank `Max`, whose balanced time
    # is their mean; they are two streams of one GPU (`Parallel`).
    "Kimi-K3.1-Pro-NVFP4/kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark_speculative",
    # Some zero-row launches of the idle ranks are free by hand and priced by Unison.
    "deepseek_v41_dp_deepinfer",
    "deepseek_v41_dp_deepinfer_best",
    "deepseek_v41_dp_dspark_deepinfer",
}
# The hand-written arch lists the shared experts a second time, off the auxiliary
# stream, as locations without rows: their time is not at the rows' location.
SECOND_LOCATION = {
    "Qwen3.8-Flash-Next-NVFP4/qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative": (
        ".shared_serial.",
        ".shared.",
    )
}
LADDER_TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def analyzer() -> Path:
    assert cargo_build("release"), "the release build failed"
    return analyzer_binary_path("release")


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


def _locations(ladder: dict, second: tuple[str, str] = (" ", " ")) -> list[tuple]:
    """(names without the model's, semantic rows, rungs and necessary work) of each kernel."""
    locations = []
    for kernel in ladder["kernels"]:
        work = kernel.get("necessary_work") or {}
        names = {name.split(".", 1)[1].replace(*second) for name in kernel["name"].split(" + ")}
        values = {
            rung: value or 0.0
            for rung, value in kernel["rungs"].items()
            if rung != "necessary_limit"
        }
        values |= {field: work.get(field, 0.0) for field in ("min_flops", "min_bytes")}
        values["necessary_gpu_s"] = work.get("necessary_gpu_s", 0.0)
        locations.append((names, frozenset(work.get("semantics", ())), values))
    return locations


def _assert_same_attribution(name: str, by_hand: dict, unison: dict) -> None:
    for mode, ladders in by_hand.items():
        for expected, found in zip(ladders, unison[mode], strict=True):
            worker = (name, mode, found["key"])
            assert found["key"] == expected["key"]
            if name not in LADDER_DIFFERS:
                for rung, value in expected["rungs"].items():
                    if value is not None:
                        close = pytest.approx(value, rel=LADDER_TOLERANCE)
                        assert found["rungs"][rung] == close, (*worker, rung)
            attributed = [location for location in _locations(found) if location[1]]
            unattributed = UNATTRIBUTED.get(name)
            pool = found["key"].split("/")[0]
            covered = unattributed is None or (unattributed != () and pool not in unattributed)
            assert bool(attributed) == covered, worker
            hand_locations = _locations(expected, *filter(None, [SECOND_LOCATION.get(name)]))
            if not any(rows for _, rows, _ in hand_locations):
                continue  # only the Unison build is attributed
            rows = [
                frozenset().union(*(row[1] for row in side))
                for side in (attributed, hand_locations)
            ]
            assert rows[0] == rows[1], worker
            for names, semantics, values in attributed:
                # A Unison location can be several of the hand-written ones; the smoke
                # model's two maps name the same rows differently.
                parts = [part for part in hand_locations if part[0] <= names]
                parts = parts or [
                    part for part in hand_locations if part[1] and part[1] <= semantics
                ]
                for field, value in values.items():
                    total = sum(part[2][field] for part in parts)
                    close = pytest.approx(total, rel=LADDER_TOLERANCE, abs=1e-12)
                    assert value == close, (*worker, sorted(names), field)


@pytest.mark.parametrize("name", CASES)
def test_a_unison_run_equals_the_hand_written_one(name, sim_bin, analyzer, tmp_path):
    tree = CASES[name]()
    before = _run(tree, tmp_path / "hand_written", False)
    after = _run(tree, tmp_path / "unison", True)

    summaries = [json.loads((run / "summary.json").read_text()) for run in (before, after)]
    assert summaries[0]["requests_finished"] == REQUESTS
    assert summaries[1]["requests_finished"] == REQUESTS
    assert _iterations(before) == _iterations(after)
    tables = [
        pq.read_table(run / "raw" / "request_slo.parquet").sort_by("request_id")
        for run in (before, after)
    ]
    # Times are stored in f32 and intervals are differences of them.
    timestamp_step = max(tables[0]["finish_decode_time_ms"].to_pylist()) * 2**-23
    for column in tables[0].column_names:
        absolute = 1.001 * TICK_MS if column == "logging_time" else 2 * timestamp_step
        for expected, found in zip(*(table[column].to_pylist() for table in tables), strict=True):
            assert found == pytest.approx(expected, rel=RELATIVE_TOLERANCE, abs=absolute), column

    _assert_same_attribution(name, *(_worker_ladders(analyzer, run) for run in (before, after)))


# Options of a wired arch that only the hand-written build prices.
UNSUPPORTED = {
    "glm52_plain_decode_with_mtp": (
        lambda: _public_variant(GLM52_TP, {"mtp_mode": "index_share"}),
        "mtp_mode",
    ),
    "glm53_flash_placeholder_glue": (
        lambda: _public_variant(GLM53_FLASH_FORK, {"dsa_glue": "placeholder"}),
        "dsa_glue",
    ),
    "glm53_flash_mhc_saving": (
        lambda: _public_variant(GLM53_FLASH_FORK, {"mhc_fused_saving_us": 1.0}),
        "mhc_fused_saving_us",
    ),
}


@pytest.mark.parametrize("name", UNSUPPORTED)
def test_an_option_without_a_unison_program_is_an_error(name, sim_bin, tmp_path):
    build, option = UNSUPPORTED[name]
    config = _config(build(), tmp_path, unison=True)

    result = _simulator(config, tmp_path, "dry-run")

    assert result.returncode != 0
    assert "没有 Unison 程序" in result.stderr
    assert option in result.stderr
