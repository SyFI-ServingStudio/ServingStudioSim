"""Hand-derived golden tests for Amazon-FMR/Ergo (``ErgoForCausalLM``) work & nsys labeling.

Every expected FLOP, weight-byte, and KV-byte value below is derived independently from
``model/config/ergo_mxfp4.json`` and the live 8xB200 server configuration:

- 64 layers: 1 SWA-512 dense (L0) + 47 SWA-512 MoE + 16 Global NoPE MoE (indices 3, 7, ..., 63)
- SWA-512 KV cache: BF16 (2.0 B/elem, ``--kv-cache-dtype-skip-layers sliding_window``)
- Global NoPE KV cache: FP8 (1.0 B/elem)
- Non-gated 2-matrix ReLU² FFN (``up_proj`` + ``down_proj``) across L0 dense (I=32768, BF16),
  L1..63 routed experts (E=256, K=8, I=4096, MXFP4 0.53125 B/elem), and L1..63 shared expert
  (I=8192, BF16)
- FP32 embedding (4.0 B/elem), BF16 lm_head (2.0 B/elem), FP32 norms & residual scales
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alignment.nsys.evidence import kernel_category
from model.work import Workload, floors, load_model
from model.work.registry import REGISTRY

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "model" / "config" / "ergo_mxfp4.json"
LOCATION_MAP = ROOT / "model" / "work" / "location_maps" / "ergo.json"
REAL_NSYS_DIR = (
    ROOT
    / "logs"
    / "20261202_ergo_phase0_c8192_pw"
    / "01_tp8_ep8_diverse_100"
    / "profile_nsys"
)

H = 8192
L_TOTAL = 64
L_SWA_DENSE = 1
L_SWA_MOE = 47
L_GLOBAL_MOE = 16
L_MOE = L_SWA_MOE + L_GLOBAL_MOE  # 63
Q_HEADS = 64
KV_HEADS = 8
HEAD_DIM = 128
SWA_WINDOW = 512
VOCAB = 262144
I_DENSE = 32768
I_ROUTED = 4096
I_SHARED = 8192
E_ROUTED = 256
K_TOP = 8
MXFP4_BYTES_PER_ELEM = 0.5 + 1.0 / 32.0  # 0.53125 B/elem


@pytest.fixture(scope="module")
def ergo_model():
    return load_model(CONFIG)


def test_registry_and_layer_partition(ergo_model):
    assert "ErgoForCausalLM" in REGISTRY
    assert ergo_model.name == "ErgoForCausalLM"
    assert ergo_model.num_layers == L_TOTAL
    by_tag = {s.tag: s for s in ergo_model.layers}
    assert set(by_tag) == {"swa_dense", "swa_moe", "global_moe"}
    assert by_tag["swa_dense"].count == L_SWA_DENSE
    assert by_tag["swa_dense"].layers == (0,)
    assert by_tag["swa_moe"].count == L_SWA_MOE
    assert by_tag["global_moe"].count == L_GLOBAL_MOE
    assert by_tag["global_moe"].layers == tuple(range(3, 64, 4))


def test_non_gated_relu2_flops_and_params(ergo_model):
    tokens = 16
    wl = Workload.causal_lm(decode=[1024] * tokens, sampled=tokens)
    label = ergo_model.label(wl)
    segs = {s.name: s for s in label.segments}

    # L0 dense: non-gated 2-matrix (up + down), 2/3 of SwiGLU
    assert "swa_dense.up" in segs and "swa_dense.down" in segs
    assert "swa_dense.gate_up" not in segs
    assert segs["swa_dense.up"].flops == 2 * tokens * I_DENSE * H
    assert segs["swa_dense.down"].flops == 2 * tokens * H * I_DENSE
    assert segs["swa_dense.up"].compute_dtype == "bf16"

    # L1..63 MoE: non-gated 2-matrix routed (MXFP4 -> fp8 compute) + shared (BF16)
    for tag, count in (("swa_moe", L_SWA_MOE), ("global_moe", L_GLOBAL_MOE)):
        assert f"{tag}.expert_up" in segs and f"{tag}.expert_down" in segs
        assert f"{tag}.expert_gate_up" not in segs
        assert f"{tag}.shared_up" in segs and f"{tag}.shared_down" in segs
        assert f"{tag}.shared_gate_up" not in segs
        assert segs[f"{tag}.expert_up"].count == count
        assert segs[f"{tag}.expert_up"].flops == 2 * tokens * K_TOP * I_ROUTED * H
        assert segs[f"{tag}.expert_down"].flops == 2 * tokens * K_TOP * H * I_ROUTED
        assert segs[f"{tag}.expert_up"].compute_dtype == "fp8"
        assert segs[f"{tag}.expert_down"].compute_dtype == "fp8"
        assert segs[f"{tag}.shared_up"].flops == 2 * tokens * I_SHARED * H
        assert segs[f"{tag}.shared_down"].flops == 2 * tokens * H * I_SHARED
        assert segs[f"{tag}.shared_up"].compute_dtype == "bf16"
        assert segs[f"{tag}.router"].flops == 2 * tokens * E_ROUTED * H
        assert segs[f"{tag}.router"].compute_dtype == "bf16"

    # Parameter breakdown check
    breakdown = label.params["breakdown"]
    assert breakdown["embedding"] == VOCAB * H
    assert breakdown["lm_head"] == VOCAB * H
    assert breakdown["ffn"] == 2 * I_DENSE * H
    assert breakdown["experts"] == L_MOE * E_ROUTED * 2 * I_ROUTED * H
    assert breakdown["shared"] == L_MOE * 2 * I_SHARED * H
    assert breakdown["attn"] == L_TOTAL * ((Q_HEADS + 2 * KV_HEADS) * HEAD_DIM * H + H * H)


def test_weight_bytes_and_tp8_ep8_target_footprint(ergo_model):
    # Use enough tokens that embedding saturates full vocab table and all routed experts are hit
    # (check per-group weight_bytes_per_instance directly for exact checkpoint footprint).
    stack_by_tag = {s.tag: s for s in ergo_model.layers}

    # Routed expert MXFP4: 0.53125 B/elem (0.5 packed E2M1 + 1/32 UE8M0 scale)
    moe_groups = {g.name: g for g in stack_by_tag["swa_moe"].ffn.matmul_groups()}
    expected_expert_mat_bytes = I_ROUTED * H * MXFP4_BYTES_PER_ELEM
    assert ergo_model.weight_bytes_per_instance(moe_groups["expert_up"]) == expected_expert_mat_bytes
    assert (
        ergo_model.weight_bytes_per_instance(moe_groups["expert_down"]) == expected_expert_mat_bytes
    )

    # Shared expert BF16: 2.0 B/elem (not quantized)
    expected_shared_mat_bytes = I_SHARED * H * 2.0
    assert ergo_model.weight_bytes_per_instance(moe_groups["shared_up"]) == expected_shared_mat_bytes
    assert (
        ergo_model.weight_bytes_per_instance(moe_groups["shared_down"]) == expected_shared_mat_bytes
    )

    # Full-model TP8 x EP8 per-GPU weight footprint (~86.88 GiB/GPU verified from live log)
    # Sharded by 8: embed (FP32), lm_head (BF16), attn (BF16), L0 dense (BF16),
    #               routed experts (MXFP4), routed expert output norms (FP32)
    # Replicated: shared experts (BF16), router (BF16), shared expert output norms & layer norms (FP32)
    embed_bytes = VOCAB * H * 4.0
    lm_head_bytes = VOCAB * H * 2.0
    attn_bytes = L_TOTAL * ((Q_HEADS + 2 * KV_HEADS) * HEAD_DIM * H + H * H) * 2.0
    dense_bytes = 2 * I_DENSE * H * 2.0
    routed_bytes = L_MOE * E_ROUTED * 2 * expected_expert_mat_bytes
    shared_bytes = L_MOE * 2 * expected_shared_mat_bytes
    router_bytes = L_MOE * E_ROUTED * H * 2.0
    norm_routed_bytes = L_MOE * E_ROUTED * H * 4.0
    norm_replicated_bytes = (
        L_TOTAL * (6 * H + 2 * HEAD_DIM) + L_MOE * (H + E_ROUTED) + H
    ) * 4.0

    per_gpu_gib = (
        (embed_bytes + lm_head_bytes + attn_bytes + dense_bytes + routed_bytes + norm_routed_bytes)
        / 8.0
        + shared_bytes
        + router_bytes
        + norm_replicated_bytes
    ) / (1024**3)
    assert abs(per_gpu_gib - 86.88) < 0.05, f"expected ~86.88 GiB/GPU, got {per_gpu_gib:.4f}"

    # Verify FP32 embedding read bytes on a small batch
    wl_small = Workload.causal_lm(decode=[128] * 4, sampled=4)
    segs_small = {s.name: s for s in ergo_model.label(wl_small).segments}
    assert segs_small["embedding"].bytes == 4 * H * 4.0


def test_kv_cache_dtypes_swa_bf16_and_global_fp8(ergo_model):
    # Single decode token at kv_len = 2048 (cached = 2047 > SWA window 512)
    wl = Workload.causal_lm(decode=[2048], sampled=1)
    segs = {s.name: s for s in ergo_model.label(wl).segments}

    # SWA-512 layers: BF16 KV (2.0 B/elem); a decode token attends to itself plus
    # window - 1 = 511 cached keys from HBM.
    swa_entry_bytes = KV_HEADS * (2 * HEAD_DIM) * 2.0  # 4096 B/tok/layer
    assert segs["swa_dense.kv_cache_append"].bytes == swa_entry_bytes
    assert segs["swa_moe.kv_cache_append"].bytes == swa_entry_bytes
    assert segs["swa_dense.attn.decode"].bytes == (SWA_WINDOW - 1) * swa_entry_bytes
    assert segs["swa_moe.attn.decode"].bytes == (SWA_WINDOW - 1) * swa_entry_bytes

    # Global NoPE layers: FP8 KV (1.0 B/elem), full 2047 cached keys
    global_entry_bytes = KV_HEADS * (2 * HEAD_DIM) * 1.0  # 2048 B/tok/layer
    assert segs["global_moe.kv_cache_append"].bytes == global_entry_bytes
    assert segs["global_moe.attn.decode"].bytes == 2047 * global_entry_bytes


@pytest.mark.parametrize(
    "arch_type",
    ["ergo_vllm_mxfp4_tp_attn_ep_moe", "ergo_vllm_mxfp4_tp_attn_ep_moe_dspark"],
)
def test_target_attention_selects_compulsory_kv_traffic(tmp_path, arch_type, ergo_model):
    def pool(**options):
        arch = {"type": arch_type, "model_config": str(CONFIG), **options}
        return {"groups": [{"gpu": "NVIDIA B200", "arch": arch}]}

    pools = {
        "old": pool(),
        "default": pool(attention="mixed_kv"),
        "fp8": pool(attention="paged_fp8"),
    }
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "params.json").write_text(json.dumps({"pools": pools}))
    specs = floors._pool_specs(tmp_path)
    wl = Workload.causal_lm(prefill=[(16, 0)], decode=[2048], sampled=2)
    baseline = ergo_model.label(wl).segments
    for key in ("old", "default"):
        assert floors._model_for_spec(specs[key]).label(wl).segments == baseline
    served = floors._model_for_spec(specs["fp8"])
    floors._check_precision(served, specs["fp8"])
    rows = {r.name: r for r in served.label(wl).segments}
    for stack in ("swa_dense", "swa_moe", "global_moe"):
        entry = KV_HEADS * HEAD_DIM * 2
        cached = 2047 if stack == "global_moe" else SWA_WINDOW - 1
        assert rows[f"{stack}.kv_cache_append"].bytes == 17 * entry
        assert rows[f"{stack}.attn.decode"].bytes == cached * entry
        assert rows[f"{stack}.attn.prefill"].compute_dtype == "fp8"
    for row in baseline:
        if ".attn." not in row.name and not row.name.endswith(".kv_cache_append"):
            assert rows[row.name] == row
    with pytest.raises(ValueError, match="one shared model"):
        floors._spec_for_level("cluster", specs)


def test_location_map_covers_every_semantic_segment_once(ergo_model):
    wl = Workload.causal_lm(prefill=[(128, 0)], decode=[1024], sampled=2)
    label = ergo_model.label(wl)
    expected_semantics = {s.name for s in label.segments}

    mapping = json.loads(LOCATION_MAP.read_text())
    assert mapping["arch_types"] == ["ergo_vllm_mxfp4_tp_attn_ep_moe_dspark"]
    mapped_list = [sem for row in mapping["locations"] for sem in row["semantics"]]
    # Every semantic row mapped at most once, and the full set matches the model exactly
    assert len(mapped_list) == len(set(mapped_list))
    assert set(mapped_list) == expected_semantics


def test_ergo_nsys_kernel_categories_unit():
    assert (
        kernel_category("void deep_gemm::sm100_fp8_fp4_mega_moe_impl<1920, 8192>")
        == "fused_moe"
    )
    assert (
        kernel_category("fmhaSm100aKernel_QBfloat16KvE4m3OBfloat16H128PagedKvCausalP64")
        == "attention"
    )
    assert (
        kernel_category("fmhaSm100fKernel_QkvBfloat16OBfloat16H128PagedKvSlidingOrChunkedCausal")
        == "attention"
    )
    assert kernel_category("_trtllm_prefill_attn_kvfp8_dequant") == "attention"
    assert kernel_category("_residual_norm_kernel") == "norm_reduce"
    assert kernel_category("_qk_norm_rope_kernel") == "norm_reduce"
    assert kernel_category("void vllm::mnnvl_lamport_all_gather<__nv_bfloat16, 8>") == (
        "nvlink_collective"
    )
    assert kernel_category("void vllm::mnnvl_lamport_reduce_scatter_kernel<__nv_bfloat16, 8>") == (
        "nvlink_collective"
    )
    assert kernel_category("c10d::symmetric_memory::barrier_kernel") == "nvlink_collective"
    assert kernel_category("_prepare_megamoe_inputs_kernel") == "moe_dispatch"
    assert kernel_category("_gumbel_sample_kernel") == "sampling"
    assert kernel_category("_rejection_kernel") == "sampling"


@pytest.mark.skipif(
    not (REAL_NSYS_DIR / "parsed.kernels.parquet").exists(),
    reason="Phase 0 Ergo nsys parquet not present in this environment",
)
def test_real_ergo_nsys_parquet_label_coverage_over_98_percent():
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    meta = json.loads((REAL_NSYS_DIR / "parsed.json").read_text())
    names = meta["kernel_names"]
    table = pq.read_table(
        REAL_NSYS_DIR / "parsed.kernels.parquet",
        columns=["name_id", "start_ns", "end_ns"],
    )
    table = table.append_column("duration_ns", pc.subtract(table["end_ns"], table["start_ns"]))
    agg = table.group_by("name_id").aggregate([("duration_ns", "sum")])

    total_ns = 0
    classified_ns = 0
    for row in agg.to_pylist():
        dur = int(row["duration_ns_sum"])
        name = names[str(row["name_id"])]
        cat = kernel_category(name)
        total_ns += dur
        if cat not in ("other", "unlabeled", ""):
            classified_ns += dur

    coverage = classified_ns / total_ns
    assert coverage > 0.98, f"expected >98% classified GPU time, got {coverage * 100:.2f}%"
