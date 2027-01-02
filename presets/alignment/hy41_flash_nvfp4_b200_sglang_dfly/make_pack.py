"""Write campaign.yaml for Tencent Hy4.1-flash NVFP4 with its DFly drafter, SGLang on two B200s (TP2).

The engine is SGLang's own image for the model (`engine_build: sglang-hy41`). Serving flags are the SGLang
cookbook's for NVFP4 on Blackwell, high-throughput strategy: `--quantization modelopt_fp4`, `--speculative-algorithm
DFLY` (seven drafts and one bonus token, read from the checkpoint), `--max-running-requests 128`. The Engram tables
(127 GB) are split over the two GPUs, as in the cookbook's recipes. One GPU would need them in host memory, where a
lookup's time depends on how many huge pages the host can give at that moment.
DFly turns off mixed chunks, so a step is a prefill chunk or a verify, never both, and it refuses attention DP.

Text only (`--language-model-only`): the vision tower is not loaded.

Run from the repo root: uv run python presets/alignment/hy41_flash_nvfp4_b200_sglang_dfly/make_pack.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # the repo root, for `launcher`
from launcher.alignment_campaign.packfile import write_campaign  # noqa: E402

# --context-length. SGLang takes prompts up to 6 tokens short of it; the longest in diverse_100 has 131070.
L = 131072 + 64
CHUNK = 8192  # --chunked-prefill-size, SGLang's own default on this GPU
MAX_RUNNING = 128
DRAFT_TOKENS = 7
SNAPSHOT = "models--RadixArk--Hy4.1-flash-NVFP4/snapshots/1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9"
FROM_CAPTURE = {"status": "from_capture"}


def variant() -> dict:
    return {
        "deployment": "unified",
        "gpu": "NVIDIA B200",
        "replicas": 1,
        "checkpoint": "hy41_flash_nvfp4",
        "engine": "sglang",
        "engine_build": "sglang-hy41",
        "backend": "openai",
        "run_name_prefix": "hy41_flash_b200_tp2_dfly",
        "python_runtime": {
            "packages": [{"name": "nvtx", "version": "0.2.16", "index_url": "https://pypi.org/simple"}],
            "environment": {"HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "8"},
        },
        "server": {
            "tp_size": 2,
            "dp_size": 1,
            "expert_parallel_size": 1,  # SGLang's default: each expert's width is split over the ranks
            "expert_count_reduction_group_size": 2,  # the routes are recorded once per TP rank
            "chunk_size": CHUNK,
            "served_model_name": "hy41-flash",
            "extra_args": [
                "--trust-remote-code", "--language-model-only",
                "--quantization", "modelopt_fp4",
                "--speculative-algorithm", "DFLY",
                "--max-running-requests", str(MAX_RUNNING),
                "--random-seed", "0",
            ],
        },
        "arch": {
            "type": "hy41_flash_sglang_nvfp4_dfly",
            "model_config": "model/config/hy41_flash_nvfp4.json",
            "fp8": False,
            "tp_size": 2,
            "draft_tokens": DRAFT_TOKENS,
            "routing": "corpus",
            "token_corpus_file": None,  # this pack's own profile_corpus pass
        },
        "worker": {
            "type": "speculative",
            "max_batch_tokens": CHUNK,
            "max_num_seqs": MAX_RUNNING,
            "batch_policy": "separate-prefill-priority",
            "draft_tokens": DRAFT_TOKENS,
            "acceptance_seed": 73,
            # SGLang's defaults (`srt/environ.py`): it admits against part of each running request's remaining
            # output, and takes requests back when the pool runs out.
            "kv_admission_policy": "bounded-future",
            "kv_page_size": 1,
            "kv_max_future_tokens": 4096,
            "kv_initial_new_token_ratio": 0.7,
            "kv_minimum_new_token_ratio": 0.098,
            "kv_new_token_ratio_decay_steps": 600,
            "kv_retract_decode_steps": 20,
            "decode_retraction_policy": "length",
        },
        "profile_passes": [
            {"kind": "workload_metrics", "name": "profile_workload", "trace": "workload"},
            {"kind": "nsys", "name": "profile_nsys", "trace": "workload"},
            {"kind": "token_corpus", "name": "profile_corpus", "trace": "workload"},
        ],
        "input_builder": {
            "type": "speculative_engine_text",
            "draft_tokens": DRAFT_TOKENS,
            "measured_phase": "forward",
            "group_assignment": "per_dp_rank",
        },
        "label_rules": "label_rules/manifest.json",
    }


def phase1_case() -> dict:
    return {
        "index": 1,
        "name": "tp2_diverse_100",
        "variant": "tp2_c8192_s128",
        "phase": 1,
        "purpose": "alignment Phase 1: the tracked diverse_100 trace at its recorded arrival times.",
        "coverage": ["diverse_100"],
        "max_model_len": L,
        "max_concurrency": 64,
        "chunk_size": CHUNK,
        "speculative_acceptance": FROM_CAPTURE,
        "speculative_acceptance_by_output_position": FROM_CAPTURE,
        "profile_arrival_mode": "trace-timed",
        "simulation_arrival_mode": "trace_timed",
        "gpu_memory_utilization": 0.85,
        "capture_seconds": 60.0,
        "device_role": "primary",
        "workload_trace": {"path": "trace/diverse_100.csv"},
        "attn_gpu_memory_gb": {
            "value": 45.48,
            "status": "measured",
            "derived_from": "`KV Cache is allocated. ... #tokens: 843328, KV size: 42.37 GB` (GiB) in the workload "
                            "pass's server log, the same on both ranks.",
            "evidence": "logs/20270101_2_hy41_phase1/01_tp2_diverse_100/profile_workload",
        },
    }


def main() -> None:
    write_campaign(HERE / "campaign.yaml", {
        "schema_version": 1,
        "pack": HERE.name,
        "description": "Tencent Hy4.1-flash NVFP4 with its DFly drafter (7 drafts) under SGLang's Hy4.1-flash image on "
                       "two B200s (TP2), chunk 8192, 128 running requests. alignment Phase 1 "
                       "(diverse_100) only.",
        "recorded_on": {
            "host": "b200_cayenne",
            "gpu": "NVIDIA B200",
            "checkpoint_snapshots": {"hy41_flash_nvfp4": SNAPSHOT},
            "nsys_version": "2025.5.2",
            "device_roles": {"primary": "0,1"},
        },
        "variants": {"tp2_c8192_s128": variant()},
        "cases": [phase1_case()],
    })


if __name__ == "__main__":
    main()
