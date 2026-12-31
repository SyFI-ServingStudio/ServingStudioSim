"""Write campaign.yaml for GLM-5.4 NVFP4 without speculative decoding, vLLM DP8/EP8 on 8x B200.

Data-parallel attention (eight engine cores, TP1 each) and the routed experts over the same eight ranks. The
engine is vLLM's nightly c314ea5e (`engine_build: vllm-nightly`): no release serves GLM-5.4. With DP + EP it runs
the stock decode and puts the routed experts on DeepGEMM MegaMoE; the specialized decode needs plain TP.

Serving flags are the vLLM recipe's for Blackwell (recipes/models/zai-org/GLM-5.4.yaml): FLASHINFER_MLA_SPARSE,
NVFP4 KV (`nvfp4_ds_mla`), the `flashinfer_gvr2` indexer top-k. Text only (`--language-model-only`).

The CUDA graph list is vLLM's up to the chunk. The routing corpus and the KV pool come from this pack's own passes;
until the token_corpus pass has run, CORPUS is None and only capture passes run.

Run from the repo root: uv run python presets/alignment/glm54_nvfp4_b200_dp8_ep8/make_pack.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # the repo root, for `launcher`
from launcher.alignment_campaign.packfile import write_campaign  # noqa: E402

L = 131072  # --max-model-len
CHUNK = 2048  # --max-num-batched-tokens per DP rank
MAX_NUM_SEQS = 64
SNAPSHOT = "models--Inferact--GLM-5.4-NVFP4/snapshots/4f25c919c6d9465c592683b95c01ca1befa288b7"
CORPUS = "hf://datasets/UW-SyFI/servingstudio-workload@8029263771d1dbe32dacf0845359f32f379700aa/glm54_nvfp4/vllm/diverse_100/capture/20261231/manifest.json"


def capture_sizes(chunk: int) -> list[int]:
    """vLLM's explicit list up to 2048: [1, 2, 4], every 8 to 248, every 16 from 256."""
    sizes = [1, 2, 4] + list(range(8, 256, 8)) + list(range(256, chunk + 1, 16))
    assert sizes[-1] == chunk
    return sizes


PYTHON_RUNTIME = {
    "packages": [{"name": "nvtx", "version": "0.2.15", "index_url": "https://pypi.org/simple"}],
    "environment": {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "8",
        "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
    },
}

FROM_CAPTURE = {"status": "from_capture"}


def variant() -> dict:
    sizes = capture_sizes(CHUNK)
    server = {
        "tp_size": 1,
        "dp_size": 8,
        "expert_parallel_size": 8,
        "expert_count_reduction_group_size": 8,
        "chunk_size": CHUNK,
        "max_cudagraph_capture_size": CHUNK,
        "enable_server_load_tracking": True,
        "api_server_count": 4,
        "served_model_name": "glm-5.4",
        "extra_args": [
            "--enable-expert-parallel", "--language-model-only",
            "--max-num-seqs", str(MAX_NUM_SEQS),
            "--attention-backend", "FLASHINFER_MLA_SPARSE",
            "--kv-cache-dtype", "nvfp4_ds_mla",
            "--kernel-config", '{"sparse_indexer_topk_backend":"flashinfer_gvr2"}',
            "--seed", "0",
            "--generation-config", "vllm",
            "--jit-monitor-verbose",
            "--cudagraph-capture-sizes", *[str(s) for s in sizes],
        ],
    }
    arch = {
        "type": "glm54_vllm_nvfp4_dp_attn_ep_moe",
        "model_config": "model/config/glm54_nvfp4.json",
        "fp8": False,
        "ep_size": 8,
        "cudagraph_capture_sizes": sizes,
    }
    if CORPUS is None:
        arch["routing"] = "uniform"
    else:
        arch["routing"] = "corpus"
        arch["token_corpus_file"] = CORPUS
    worker = {
        "type": "chunked_prefill",
        "max_batch_tokens": CHUNK,
        "max_num_seqs": MAX_NUM_SEQS,
        "batch_policy": "mix",
        "dp_placement": "vllm-least-loaded",
    }
    return {
        "deployment": "unified",
        "gpu": "NVIDIA B200",
        "replicas": 1,
        "checkpoint": "glm54_nvfp4",
        "engine": "vllm",
        "engine_build": "vllm-nightly",
        "backend": "openai",
        "run_name_prefix": "glm54_b200_dp8",
        "python_runtime": PYTHON_RUNTIME,
        "server": server,
        "arch": arch,
        "worker": worker,
        "profile_passes": [
            {"kind": "workload_metrics", "name": "profile_workload", "trace": "workload", "warmup": True},
            {"kind": "nsys", "name": "profile_nsys", "trace": "workload", "warmup": True},
            {"kind": "token_corpus", "name": "profile_corpus", "trace": "workload"},
        ],
        "input_builder": {"type": "engine_text", "measured_phase": "forward", "group_assignment": "per_dp_rank"},
        "label_rules": "label_rules/manifest.json",
    }


def phase1_case() -> dict:
    return {
        "index": 1,
        "name": "dp8_diverse_100",
        "variant": "dp8_c2048_s64",
        "phase": 1,
        "purpose": "alignment Phase 1: the tracked diverse_100 trace at its recorded arrival times.",
        "coverage": ["diverse_100"],
        "max_model_len": L,
        "max_concurrency": 64,
        "chunk_size": CHUNK,
        "profile_arrival_mode": "trace-timed",
        "simulation_arrival_mode": "trace_timed",
        "gpu_memory_utilization": 0.9,
        "capture_seconds": 90.0,
        "device_role": "primary",
        "workload_trace": {"path": "trace/diverse_100.csv"},
        "attn_gpu_memory_gb": FROM_CAPTURE,
    }


def main() -> None:
    pack = {
        "schema_version": 1,
        "pack": "glm54_nvfp4_b200_dp8_ep8",
        "description": "GLM-5.4 NVFP4 without speculative decoding on vLLM nightly c314ea5e, 8x B200, DP8 attention / "
                       "EP8 experts, chunk 2048, max_num_seqs 64. alignment Phase 1 (diverse_100) only.",
        "recorded_on": {
            "host": "b200_cayenne",
            "gpu": "NVIDIA B200",
            "checkpoint_snapshots": {
                "glm54_nvfp4": SNAPSHOT,
            },
            "nsys_version": "2025.5.2",
            "device_roles": {"primary": "0,1,2,3,4,5,6,7"},
        },
        "variants": {"dp8_c2048_s64": variant()},
        "cases": [phase1_case()],
    }
    write_campaign(HERE / "campaign.yaml", pack)


if __name__ == "__main__":
    main()
