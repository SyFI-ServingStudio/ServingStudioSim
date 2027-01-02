"""Write campaign.yaml for Tencent Hy4.1-flash NVFP4 with its DFly drafter, SGLang on two B200s (TP2).

The engine is SGLang's own image for the model (`engine_build: sglang-hy41`). Serving flags are the SGLang
cookbook's for NVFP4 on Blackwell, high-throughput strategy: `--quantization modelopt_fp4`, `--speculative-algorithm
DFLY` (seven drafts and one bonus token, read from the checkpoint), `--max-running-requests 128`. The Engram tables
(127 GB) are split over the two GPUs, as in the cookbook's recipes. One GPU would need them in host memory, where a
lookup's time depends on how many huge pages the host can give at that moment.
alignment Phase 2 repeats the server at chunks of 2048 and 4096 tokens and varies the number of requests in flight and their context.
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
CORPUS = "hf://datasets/UW-SyFI/servingstudio-workload@4a54dc1630312f07df8a9bd951d236fd7ef41cc8/hy41_flash_nvfp4/sglang_dfly_k7/diverse_100/capture/20270101/manifest.json"
SNAPSHOT = "models--RadixArk--Hy4.1-flash-NVFP4/snapshots/1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9"
FROM_CAPTURE = {"status": "from_capture"}


def variant(chunk: int) -> dict:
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
            "chunk_size": chunk,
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
            "token_corpus_file": CORPUS,
        },
        "worker": {
            "type": "speculative",
            "max_batch_tokens": chunk,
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


def variant_name(chunk: int) -> str:
    return f"tp2_c{chunk}_s{MAX_RUNNING}"


# The pool follows from --mem-fraction-static, the weights and the context length, and every case has the same ones. Only case 1 has run.
KV_POOL = {
    "value": 45.48,
    "derived_from": "`KV Cache is allocated. ... #tokens: 843328, KV size: 42.37 GB` (GiB) in case 1's workload pass's server log, the "
                    "same on both ranks.",
    "evidence": "logs/20270101_2_hy41_phase1/01_tp2_diverse_100/profile_workload",
}


def phase1_case() -> dict:
    return {
        "index": 1,
        "name": "tp2_diverse_100",
        "variant": variant_name(CHUNK),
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
        "attn_gpu_memory_gb": {**KV_POOL, "status": "measured"},
    }


# The shapes are those of the DeepSeek V4.1 DSpark pack.
PREFILL_HEAVY = [(1024, 32), (2047, 32), (2048, 64), (3000, 32), (4096, 64), (6000, 32), (8192, 64), (12288, 32), (16384, 128),
                 (32768, 64), (65536, 32)]
QUADRANT = [(128, 128), (128, 4096), (4096, 128), (3072, 3072)]
CHURN = [(16, 64), (64, 128), (256, 64), (512, 256), (1024, 32), (128, 512), (2048, 128), (32, 1024)]
LONG_C1 = [(65536, 4096), (122880, 2048), (16384, 4096), (98304, 3072)]
LONG_C4 = [(32768, 2048), (65536, 2048), (98304, 1024), (122880, 1024), (49152, 4096), (81920, 512)]
LONG_C8 = [(16384, 1024), (49152, 512), (81920, 2048), (110592, 1024), (24576, 4096), (65536, 1024), (8192, 2048), (122880, 512)]

# (index, name, chunk, purpose, coverage, shapes, repeats, requests in flight, capture seconds)
PHASE2 = [
    (2, "tp2_prefill_heavy_c16_k2048", 2048, "Prefill time over prompt length, in chunks of 2048.",
     ["prefill_scaling", "chunk_boundary"], PREFILL_HEAVY, 3, 16, 20.0),
    (3, "tp2_prefill_heavy_c16_k8192", 8192, "Prefill time over prompt length, in chunks of 8192.",
     ["prefill_scaling", "chunk_boundary"], PREFILL_HEAVY, 3, 16, 20.0),
    (4, "tp2_quadrant_c48_k4096", 4096, "Short and long prompts with short and long outputs, in chunks of 4096.",
     ["io_quadrants", "continuous_batching"], QUADRANT, 12, 48, 30.0),
    (5, "tp2_churn_c128_k8192", 8192, "Short requests at the running-request limit.",
     ["completion_churn", "request_cap", "batching"], CHURN, 32, 128, 20.0),
    (6, "tp2_agent_long_c1_k8192", 8192, "One long-context request at a time.",
     ["long_context", "long_decode", "low_concurrency"], LONG_C1, 1, 1, 30.0),
    (7, "tp2_agent_long_c4_k2048", 2048, "Four long-context requests at a time, in chunks of 2048.",
     ["long_context", "long_decode", "low_concurrency"], LONG_C4, 2, 4, 30.0),
    (8, "tp2_agent_long_c8_k4096", 4096, "Eight requests of 8k to 123k context at a time, in chunks of 4096.",
     ["long_context", "long_decode", "mixed"], LONG_C8, 2, 8, 30.0),
]


def phase2_case(spec: tuple) -> dict:
    index, name, chunk, purpose, coverage, shapes, repeats, concurrency, capture_seconds = spec
    return {
        "index": index,
        "name": name,
        "variant": variant_name(chunk),
        "purpose": purpose,
        "coverage": coverage,
        "max_model_len": L,
        "max_concurrency": concurrency,
        "chunk_size": chunk,
        "speculative_acceptance": FROM_CAPTURE,
        "speculative_acceptance_by_output_position": FROM_CAPTURE,
        "profile_arrival_mode": "saturated",
        "simulation_arrival_mode": "saturated",
        "gpu_memory_utilization": 0.85,
        "capture_seconds": capture_seconds,
        "device_role": "primary",
        "workload_trace": {"file": f"traces/{index:02d}_{name}.csv", "shapes": [list(shape) for shape in shapes], "repeats": repeats},
        "attn_gpu_memory_gb": {**KV_POOL, "status": "provisional"},
    }


def main() -> None:
    write_campaign(HERE / "campaign.yaml", {
        "schema_version": 1,
        "pack": HERE.name,
        "description": "Tencent Hy4.1-flash NVFP4 with its DFly drafter (7 drafts) under SGLang's Hy4.1-flash image on "
                       "two B200s (TP2), 128 running requests. alignment Phase 1 is diverse_100 at chunk 8192.",
        "recorded_on": {
            "host": "b200_cayenne",
            "gpu": "NVIDIA B200",
            "checkpoint_snapshots": {"hy41_flash_nvfp4": SNAPSHOT},
            "nsys_version": "2025.5.2",
            "device_roles": {"primary": "0,1"},
        },
        "variants": {variant_name(chunk): variant(chunk) for chunk in (2048, 4096, CHUNK)},
        "cases": [phase1_case(), *(phase2_case(spec) for spec in PHASE2)],
    })


if __name__ == "__main__":
    main()
