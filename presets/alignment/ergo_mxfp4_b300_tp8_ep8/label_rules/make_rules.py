"""Generate the Amazon Ergo MXFP4 + DSpark label rules for TP8 attention / EP8 MoE (B300; cuBLAS nvjet kernels are nvjet_sm103_*).

Usage:
  uv run python presets/alignment/ergo_mxfp4_b300_tp8_ep8/label_rules/make_rules.py \
      > presets/alignment/ergo_mxfp4_b300_tp8_ep8/label_rules/rules.json

The rules map every Ergo / DSpark nsys kernel from the Phase 0 capture
(logs/20261202_2_ergo_b300_vllm_diverse100/profile_nsys) to the exact
CostTree leaf locations emitted by simulator/src/arch/ergo_vllm_mxfp4_tp_attn_ep_moe_dspark.rs.

Every rule set is order-independent: ambiguous kernel families (nvjet_sm103_tst_*,
splitKreduce_kernel) are disambiguated by stream_role and immediate neighbours so no
position is claimed by two different operations and subsumptions() is empty.
"""

from __future__ import annotations

import json
import sys

SRC = "20261202_2_ergo_b300_vllm_diverse100/profile_nsys"
TARGET_EXCL = ["unified.draft."]

DRAFT_COMPUTE_SLOTS = [
    "draft.fc",
    "draft.hidden_norm",
    "draft.mask_embedding",
    "draft.layers.input_norm",
    "draft.layers.context_kv",
    "draft.layers.context_kv_store",
    "draft.layers.qkv_proj",
    "draft.layers.qk_norm_rope",
    "draft.layers.attention",
    "draft.layers.o_proj",
    "draft.layers.post_norm",
    "draft.layers.gate_up",
    "draft.layers.silu_and_mul",
    "draft.layers.down",
    "draft.final_norm",
    "draft.lm_head",
    "draft.markov.markov_w1_gather",
    "draft.markov.markov_w2",
    "draft.markov.bias_add",
    "draft.markov.greedy_argmax",
]

DRAFT_COLLECTIVE_SLOTS = [
    "draft.embedding_all_reduce",
    "draft.embedding_all_reduce_large",
    "draft.layers.attn_all_reduce",
    "draft.layers.attn_all_reduce_large",
    "draft.layers.mlp_all_reduce",
    "draft.layers.mlp_all_reduce_large",
]


def build_rules() -> list[dict]:
    rules: list[dict] = []

    def R(
        name: str,
        op: str,
        slots: list[str],
        typ: str,
        role: str,
        *,
        excl: list[str] | None = TARGET_EXCL,
        phase: str = "forward",
        sync: bool = False,
        note: str = "",
        **matchers,
    ) -> None:
        rec: dict = {
            "name": name,
            "operation": op,
            "type": typ,
            "role": role,
            "slot_suffixes": slots,
            "phase": phase,
            "cross_rank": "synchronizing" if sync else "independent",
            "source_experiment": SRC,
        }
        if excl:
            rec["excluded_slot_prefixes"] = list(excl)
        rec.update(matchers)
        if note:
            rec["note"] = note
        rules.append(rec)

    # ---------------- Prologue (forward) ----------------
    R(
        "embedding_ergo_sp_reduce_scatter",
        "prologue.embed_lookup",
        ["prologue.embed_lookup"],
        "model",
        "vocab-parallel token embedding lookup (fused Triton SP prep)",
    )
    for frag in (
        "mnnvl_lamport_reduce_scatter_kernel<float,",
        "ncclDevKernel_ReduceScatter_f32",
    ):
        R(
            frag,
            "prologue.embed_rs",
            ["prologue.embed_rs"],
            "collective",
            "embedding FP32 TP reduce-scatter into sequence-parallel layout",
            sync=True,
        )
    R(
        "triton_red_fused__fused_rms_norm__to_copy_ergo_sp_all_gather_linear",
        "prologue.l0_in_norm",
        ["prologue.l0_in_norm"],
        "model",
        "layer-0 input RMSNorm before first attention projection",
    )

    # ---------------- Sequence-parallel collectives (forward) ----------------
    for frag in ("mnnvl_lamport_all_gather", "ncclDevKernel_AllGather"):
        R(
            frag,
            "sp.all_gather",
            ["wqkv_ag", "up_ag", "aux_gather.row_all_gather", "epilogue.final_ag"],
            "collective",
            "sequence-parallel BF16 row all-gather (wqkv_ag, layer-0 up_ag, aux_gather, final_ag)",
            sync=True,
        )
    for frag in (
        "mnnvl_lamport_reduce_scatter_kernel<__nv_bfloat16",
        "ncclDevKernel_ReduceScatter_bf16",
    ):
        R(
            frag,
            "sp.reduce_scatter",
            ["attn.wo_rs", "layer_0.dense_mlp.down_rs"],
            "collective",
            "sequence-parallel BF16 reduce-scatter after attention o_proj and layer-0 dense down_proj",
            sync=True,
        )

    # ---------------- Attention fused-AG QKV (forward) ----------------
    # When M >= VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS (2048), QKV runs chunked GEMMs
    # overlapped with symmetric-memory peer reads bracketed by barrier_kernel on primary +
    # concurrent streams. Marked independent because chunked GEMMs and splitK reduces
    # are local launches (not per-launch cross-rank barriers).
    R(
        "c10d::symmetric_memory::barrier_kernel",
        "attn.wqkv_fused_ag",
        ["attn.wqkv_fused_ag"],
        "attention",
        "fused symmetric-memory all-gather + QKV GEMM (barrier + chunked nvjet_sm103_tst)",
    )
    for frag in ("nvjet_sm103_tst_", "cublasLt::splitKreduce_kernel<"):
        R(
            frag,
            "attn.wqkv_fused_ag",
            ["attn.wqkv_fused_ag"],
            "attention",
            "fused symmetric-memory all-gather + QKV GEMM (barrier + chunked nvjet_sm103_tst)",
            stream_role="concurrent",
        )
    for m in (
        {"after_name": "symmetric_memory::barrier_kernel"},
        {"before_name": "symmetric_memory::barrier_kernel"},
        {"after_name": "nvjet_sm103_tst_"},
        {"before_name": "nvjet_sm103_tst_"},
        {"after_name": "<none>", "before_name": "<none>"},
        {"after_name": "<none>", "before_name": "cublasLt::splitKreduce_kernel<"},
        {"after_name": "cublasLt::splitKreduce_kernel<", "before_name": "cublasLt::splitKreduce_kernel<"},
        {"after_name": "cublasLt::splitKreduce_kernel<", "before_name": "<none>"},
    ):
        R(
            "nvjet_sm103_tst_",
            "attn.wqkv_fused_ag",
            ["attn.wqkv_fused_ag"],
            "attention",
            "fused symmetric-memory all-gather + QKV GEMM (barrier + chunked nvjet_sm103_tst)",
            stream_role="primary",
            **m,
        )
    for nxt in ("nvjet_sm103_tst_", "symmetric_memory::barrier_kernel", "<none>"):
        R(
            "cublasLt::splitKreduce_kernel<(int)32, (int)16, int, float, __nv_bfloat16",
            "attn.wqkv_fused_ag",
            ["attn.wqkv_fused_ag"],
            "attention",
            "fused symmetric-memory all-gather + QKV GEMM (barrier + chunked nvjet_sm103_tst)",
            stream_role="primary",
            before_name=nxt,
        )

    # ---------------- Attention unfused QKV GEMM (forward) ----------------
    WQKV_ROLE = "unfused attention QKV BF16 GEMM (following SP all-gather)"
    for prev, nxt in (
        ("mnnvl_lamport_all_gather", "_qk_norm_rope_kernel"),
        ("mnnvl_lamport_all_gather", "triton_red_fused_0"),
        ("mnnvl_lamport_all_gather", "cublasLt::splitKreduce_kernel<"),
        ("ncclDevKernel_AllGather", "_qk_norm_rope_kernel"),
        ("ncclDevKernel_AllGather", "triton_red_fused_0"),
    ):
        R(
            "nvjet_sm103_tst_",
            "attn.wqkv_gemm",
            ["attn.wqkv_gemm"],
            "attention",
            WQKV_ROLE,
            stream_role="primary",
            after_name=prev,
            before_name=nxt,
        )
    for nxt in ("_qk_norm_rope_kernel", "triton_red_fused_0"):
        R(
            "cublasLt::splitKreduce_kernel<(int)32, (int)16, int, float, __nv_bfloat16",
            "attn.wqkv_gemm",
            ["attn.wqkv_gemm"],
            "attention",
            WQKV_ROLE,
            stream_role="primary",
            before_name=nxt,
        )

    # ---------------- Attention QK-Norm+RoPE, KV append, prefill & decode (forward) ----------------
    for frag in ("_qk_norm_rope_kernel", "triton_red_fused_0"):
        R(
            frag,
            "attn.qk_norm_rope",
            ["attn.qk_norm_rope"],
            "attention",
            "QK RMSNorm + RoPE (fused SWA kernel and global-layer Triton reduction)",
        )
    R(
        "reshape_and_cache_flash_kernel",
        "attn.kv_append",
        ["attn.kv_append"],
        "attention",
        "KV cache append (BF16 on SWA layers, FP8 E4M3 on global layers)",
    )
    R(
        "_trtllm_prefill_attn_kvfp8_dequant",
        "attn.prefill_kv_dequant",
        ["attn.prefill_kv_dequant"],
        "attention",
        "global-layer FP8 KV cache dequantization ahead of BF16 prefill attention",
    )
    R(
        "PersistentContext",
        "attn.prefill",
        ["attn.attn_prefill"],
        "attention",
        "TRT-LLM SM100 persistent-context prefill attention (global P64 and SWA P32)",
    )
    for frag in (
        "ForGen",
        "indexSelectSmallIndex",
        "_balanced_decode_scatter_kernel",
        "_balanced_decode_plan_kernel",
    ):
        R(
            frag,
            "attn.decode",
            ["attn.attn_decode", "attn.attn_decode_tier0", "attn.attn_decode_tier1"],
            "attention",
            "TRT-LLM SM100 decode attention (SWA SwapsAbForGen + global balanced-decode Tier 0/1 KeepsAbForGen)",
        )

    # ---------------- Attention O-proj & fused GEMM+RS (forward) ----------------
    R(
        "Sm100GemmRsAr",
        "attn.wo_fused_rs",
        ["attn.wo_fused_rs"],
        "attention",
        "fused CuTe-DSL SM100 attention o_proj GEMM + reduce-scatter",
        sync=True,
    )
    WO_ROLE = "unfused attention o_proj BF16 GEMM (followed by SP reduce-scatter)"
    for prev in ("PersistentContext", "ForGen", "_balanced_decode_scatter_kernel"):
        R(
            "nvjet_sm103_tst_",
            "attn.wo_gemm",
            ["attn.wo_gemm"],
            "attention",
            WO_ROLE,
            stream_role="primary",
            after_name=prev,
        )

    # ---------------- Layer-0 Dense ReLU^2 MLP (forward) ----------------
    R(
        "nvjet_sm103_tst_",
        "layer_0.dense_mlp.up_proj",
        ["layer_0.dense_mlp.up_proj"],
        "ffn",
        "layer-0 dense non-gated MLP up_proj BF16 GEMM",
        stream_role="primary",
        before_name="triton_poi_fused__to_copy_pow_relu_0",
    )
    R(
        "triton_poi_fused__to_copy_pow_relu_0",
        "layer_0.dense_mlp.relu2",
        ["layer_0.dense_mlp.relu2"],
        "ffn",
        "layer-0 dense MLP ReLU^2 activation",
    )
    R(
        "nvjet_sm103_tst_",
        "layer_0.dense_mlp.down_proj",
        ["layer_0.dense_mlp.down_proj"],
        "ffn",
        "layer-0 dense non-gated MLP down_proj BF16 GEMM",
        stream_role="primary",
        after_name="triton_poi_fused__to_copy_pow_relu_0",
    )

    # ---------------- Sandwich Post-Attn / Post-FFN Norms (forward) ----------------
    R(
        "_residual_norm_kernel",
        "layer.post_norm",
        ["post_attn_norm", "post_ffn_norm"],
        "model",
        "sandwich gated residual + RMSNorm after attention and FFN/MoE",
    )

    # ---------------- MoE Router, TopK, Mega-MoE (forward) ----------------
    for frag in (
        "nvjet_sm103_tss_",
        "cublasLt::splitKreduce_kernel<(int)32, (int)16, int, float, float, float, float,",
    ):
        R(
            frag,
            "mega_moe.router",
            ["mega_moe.router"],
            "ffn",
            "MoE router FP32-output GEMM (nvjet_sm103_tss + FP32 splitKreduce)",
            stream_role="primary",
        )
    for frag in ("vllm::moe::topkGating", "_prepare_megamoe_inputs_kernel"):
        R(
            frag,
            "mega_moe.topk",
            ["mega_moe.topk"],
            "ffn",
            "MoE top-8 routing + Mega-MoE input preparation",
        )
    R(
        "sm100_fp8_fp4_mega_moe_impl",
        "mega_moe.fused",
        ["mega_moe.mega_moe"],
        "ffn",
        "DeepGEMM SM100 FP8/MXFP4 Mega-MoE (NVLink dispatch + non-gated ReLU^2 FC1/FC2 + combine)",
        sync=True,
    )

    # ---------------- Epilogue & Batch-Sharded Sampling (sample) ----------------
    for frag in ("nvjet_sm103_", "cublasLt::splitKreduce_kernel<"):
        R(
            frag,
            "epilogue.lm_head",
            ["epilogue.lm_head"],
            "model",
            "target lm_head vocab-parallel logits GEMM",
            phase="sample",
        )
    for frag in ("ncclDevKernel_AllGather", "ncclDevKernel_SendRecv"):
        R(
            frag,
            "epilogue.batch_sharded_comm",
            ["epilogue.batch_sharded_all_to_all", "epilogue.batch_sharded_gather"],
            "collective",
            "batch-sharded sampling logits all-gather / all-to-all redistribution",
            phase="sample",
            sync=True,
        )
    for frag in (
        "_compute_local_logits_stats_kernel",
        "_compute_cumulative_log_p_kernel",
        "_resample_kernel",
        "_compute_local_residual_mass_kernel",
        "_gumbel_sample_kernel",
        "_gumbel_combine_kernel",
        "_rejection_kernel",
        "_insert_resampled_kernel",
        "_get_num_sampled_and_rejected_kernel",
        "_gather_draft_sampled_kernel",
        "index_elementwise_kernel",
        "gpu_kernel_impl_nocast<at::native::direct_copy",
        "BinaryFunctor<bool, bool, bool",
    ):
        R(
            frag,
            "epilogue.batch_sharded_sample",
            ["epilogue.batch_sharded_sample"],
            "model",
            "batch-sharded speculative verification and Gumbel/rejection sampling",
            phase="sample",
        )

    # ---------------- DSpark Draft (draft: one compute op + one collective op) ----------------
    DRAFT_ROLE = "DSpark draft: FC + norm, 5-layer FlashAttn/SwiGLU proposer, lm_head and 8-step Markov"
    for frag in (
        "vocab_parallel_embedding_kernel",
        "nvjet_sm103_",
        "cublasLt::splitKreduce_kernel<",
        "vllm::rms_norm_kernel",
        "vllm::rotary_embedding_kernel",
        "reshape_and_cache_flash_kernel",
        "FlashPrepareScheduler",
        "FlashAttentionForwardSm100",
        "FlashAttentionForwardCombine",
        "triton_red_fused_",
        "triton_per_fused_",
        "triton_poi_fused_",
        "_gumbel_sample_kernel",
        "_gumbel_combine_kernel",
        "indexSelectSmallIndex",
        "CatArrayBatchedCopy",
        "vectorized_gather_kernel",
        "_prepare_dflash_inputs_kernel",
        "_assign_rows_kernel",
        "gpu_kernel_impl_nocast<at::native::direct_copy",
        "gpu_kernel_impl_nocast<at::native::CUDAFunctor",
        "index_elementwise_kernel",
        "CUDAFunctorOnSelf_add<long>",
    ):
        R(
            frag,
            "dspark.draft",
            DRAFT_COMPUTE_SLOTS,
            "model",
            DRAFT_ROLE,
            excl=None,
            phase="draft",
        )
    for frag in (
        "twoshotAllreduceKernel",
        "oneshotAllreduceFusionKernel",
        "ncclDevKernel_AllGather",
        "ncclDevKernel_SendRecv",
    ):
        R(
            frag,
            "dspark.collectives",
            DRAFT_COLLECTIVE_SLOTS,
            "collective",
            "DSpark draft TP all-reduces and logits all-gather",
            excl=None,
            phase="draft",
            sync=True,
        )

    return rules


def main() -> None:
    doc = {
        "schema_version": 2,
        "note": (__doc__ or "").strip(),
        "rules": build_rules(),
    }
    json.dump(doc, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
