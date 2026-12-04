"""Generate the Amazon Ergo MXFP4 + DSpark label rules for SGLang (TP8 attention / MegaMoE EP8, B300).

Usage:
  uv run python presets/alignment/ergo_mxfp4_b300_sglang_tp8_ep8/label_rules/make_rules.py \
      > presets/alignment/ergo_mxfp4_b300_sglang_tp8_ep8/label_rules/rules.json

The rules map the kernels of the SGLang Ergo capture
(logs/20261202_0_ergo_b300_sglang_diverse100/profile_nsys_v2, image lmsysorg/sglang:ergo) to the
CostTree slots of simulator/src/arch/ergo_sglang_mxfp4_tp_attn_ep_moe_dspark.rs.

SGLang runs the whole verify iteration -- DSpark draft block, target forward, sampling, the draft's
context-KV update -- under one `forward` range on one stream, so draft and target kernels are told
apart by what surrounds them, never by phase. One target layer is

  wqkv GEMM [+ splitK reduce] -> (elementwise + fused_rmsnorm) x2 (q/k norm) -> fused_rope (SWA
  layers) -> fused_fp8_qkv_kv_cache -> trtllm-gen FMHA -> wo GEMM -> TP all-reduce ->
  _ergo_norm_residual_norm -> FFN up GEMM -> act_kernel (relu2) -> FFN down GEMM -> TP all-reduce
  -> [MoE: router GEMM -> route_warp + mask_topk -> mega_moe_pre_dispatch -> DeepGEMM MegaMoE
  (repeated per 1920-row chunk, with a chunk copy) -> fused_rmsnorm] -> _ergo_norm_residual_norm.

Layer 0's dense MLP and the MoE layers' shared expert run the same up / relu2 / down / all-reduce
chain, so those four operations claim both slots. The GEMM tiles differ with the row count, so
every GEMM is identified by its neighbours: a mapped predecessor (`after`), a mapped successor
(`before`) or the kernel next to it (`after_name` / `before_name`).
"""

from __future__ import annotations

import json
import sys

SRC = "20261202_0_ergo_b300_sglang_diverse100/profile_nsys_v2"
TARGET_EXCL = ["unified.draft."]

# Kernel-name fragments.
NVJET = "nvjet_sm103_"
TGV = "TgvGemmCuteExtKernel"
FI_BF16 = "dense_bf16_gemm_warp_splitk"
GEMMS = (NVJET, TGV)
SPLITK = "cublasLt::splitKreduce_kernel<"
AR_BF16 = ("push_kernel<__nv_bfloat16", "ncclDevKernel_AllReduce_bf16")
AR_F32 = ("push_kernel<float", "ncclDevKernel_AllReduce_f32")
ELEMWISE = "at::native::elementwise_kernel<"
VEC = "at::native::vectorized_elementwise_kernel<"
RMS_TILE = "sglang::rmsnorm_kernel<sglang::RMSNormTile"
EMBED = "_vocab_parallel_embedding_kernel"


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
            "phase": "forward",
            "cross_rank": "synchronizing" if sync else "independent",
            "source_experiment": SRC,
        }
        if excl:
            rec["excluded_slot_prefixes"] = list(excl)
        rec.update(matchers)
        if note:
            rec["note"] = note
        rules.append(rec)

    def gemm(op: str, slots: list[str], typ: str, role: str, *, excl=TARGET_EXCL, frags=GEMMS, **m):
        """A GEMM and the split-K reduce that may follow it."""
        for frag in frags:
            R(frag, op, slots, typ, role, excl=excl, **m)
        R(SPLITK, op, slots, typ, role, excl=excl, after=op)

    # ---------------- Target prologue ----------------
    R(EMBED, "prologue.embed_lookup", ["prologue.embed_lookup"], "model",
      "vocab-parallel token embedding lookup", before="prologue.embed_all_reduce")
    for frag in AR_F32:
        R(frag, "prologue.embed_all_reduce", ["prologue.embed_all_reduce_fp32"], "collective",
          "FP32 TP all-reduce of the embedding", sync=True,
          after_name=EMBED, before_name="vectorized_layer_norm_kernel")
    R("vectorized_layer_norm_kernel", "prologue.l0_norm", ["prologue.l0_attention_norm"], "model",
      "layer-0 input norm (FP32 layer_norm path)")
    R(VEC, "prologue.embed_copies", ["prologue.embed_all_reduce_fp32_copies"], "model",
      "FP32 -> BF16 copy after the embedding all-reduce", after="prologue.l0_norm")

    # ---------------- Target attention ----------------
    QKV_ROLE = "attention QKV projection (BF16, TP-sharded)"
    # The hidden state of each layer DSpark taps is copied out (a vectorized copy, left
    # unmapped: the `aux_capture` slot is the final concat) before the next layer's QKV.
    R(NVJET, "attn.wqkv", ["attn.wqkv"], "attention", "attention QKV projection (BF16, TP-sharded)",
      after_name=VEC, before_name=SPLITK)
    for prev in ("prologue.l0_norm", "prologue.embed_copies", "moe.norm_residual_norm",
                 "dense_mlp.norm_residual_norm"):
        gemm("attn.wqkv", ["attn.wqkv"], "attention", QKV_ROLE, after=prev)
    # A folded body can start at the QKV GEMM: then its successor names it.
    for frag in GEMMS:
        R(frag, "attn.wqkv", ["attn.wqkv"], "attention", QKV_ROLE, before_name=ELEMWISE)
        R(frag, "attn.wqkv", ["attn.wqkv"], "attention", QKV_ROLE, before="attn.wqkv")
    R(SPLITK, "attn.wqkv", ["attn.wqkv"], "attention", QKV_ROLE, before_name=ELEMWISE)
    QK_ROLE = "per-head q / k RMSNorm (fused_rmsnorm with its strided copy)"
    for prev in ("attn.wqkv", "attn.qk_norm"):
        R(ELEMWISE, "attn.qk_norm", ["attn.qk_norm"], "attention", QK_ROLE,
          after=prev, before_name="fused_rmsnorm_kernel")
        R("fused_rmsnorm_kernel", "attn.qk_norm", ["attn.qk_norm"], "attention", QK_ROLE, after=prev)
    R(ELEMWISE, "attn.qk_norm", ["attn.qk_norm"], "attention", QK_ROLE,
      after_name="<none>", before_name="fused_rmsnorm_kernel")
    R("fused_rmsnorm_kernel", "attn.qk_norm", ["attn.qk_norm"], "attention", QK_ROLE,
      after_name=ELEMWISE, before_name="fused_rope_kernel")
    R("fused_rmsnorm_kernel", "attn.qk_norm", ["attn.qk_norm"], "attention", QK_ROLE,
      after_name=ELEMWISE, before_name="fused_fp8_qkv_kv_cache_kernel")
    R("fused_rmsnorm_kernel", "attn.qk_norm", ["attn.qk_norm"], "attention", QK_ROLE,
      after_name=ELEMWISE, before_name=ELEMWISE)
    R("sglang::fused_rope_kernel", "attn.rope", ["attn.rope"], "attention",
      "RoPE on q / k (sliding-window layers)")
    R("fused_fp8_qkv_kv_cache_kernel", "attn.qkv_quant_store", ["attn.qkv_quant_store"],
      "attention", "FP8 quantization of q / k / v and the KV-cache write")
    for frag in ("QkvE4m3OBfloat16H128PagedKvCausalP64MultiCtas",
                 "QkvE4m3OBfloat16H128PagedKvSlidingOrChunkedCausalP64MultiCtas"):
        R(frag, "attn.decode", ["attn.attn_decode"], "attention",
          "trtllm-gen FMHA, FP8 KV, decode / target-verify rows")
    R("PersistentContext", "attn.prefill", ["attn.attn_prefill"], "attention",
      "trtllm-gen FMHA, FP8 KV, prefill (context) rows")
    R(VEC, "attn.prefill", ["attn.attn_prefill"], "attention",
      "output copy of the prefill FMHA", after="attn.prefill")
    for prev in ("attn.decode", "attn.prefill"):
        gemm("attn.wo", ["attn.wo"], "attention", "attention output projection", after=prev)
    for frag in AR_BF16:
        R(frag, "attn.all_reduce", ["attn.all_reduce"], "collective",
          "TP all-reduce after the attention output projection", sync=True, after="attn.wo")
    R("_ergo_norm_residual_norm_kernel", "attn.norm_residual_norm", ["attn.norm_residual_norm"],
      "model", "post-attention norm + residual add + pre-FFN norm", after="attn.all_reduce")
    # Where a folded body cuts the chain, the successors name the norm and the all-reduce.
    R("_ergo_norm_residual_norm_kernel", "attn.norm_residual_norm", ["attn.norm_residual_norm"],
      "model", "post-attention norm + residual add + pre-FFN norm", before="ffn.up")
    for frag in AR_BF16:
        R(frag, "attn.all_reduce", ["attn.all_reduce"], "collective",
          "TP all-reduce after the attention output projection", sync=True,
          before="attn.norm_residual_norm")

    # ---------------- Dense MLP (layer 0) / shared expert (MoE layers) ----------------
    gemm("ffn.up", ["dense_mlp.up", "moe.shared_up"], "ffn",
         "layer-0 dense MLP / shared-expert up projection", after="attn.norm_residual_norm")
    for frag in GEMMS:
        R(frag, "ffn.up", ["dense_mlp.up", "moe.shared_up"], "ffn",
          "layer-0 dense MLP / shared-expert up projection", before_name="sglang::act_kernel<")
        R(frag, "ffn.up", ["dense_mlp.up", "moe.shared_up"], "ffn",
          "layer-0 dense MLP / shared-expert up projection", before="ffn.up")
    R(SPLITK, "ffn.up", ["dense_mlp.up", "moe.shared_up"], "ffn",
      "layer-0 dense MLP / shared-expert up projection", before_name="sglang::act_kernel<")
    R("sglang::act_kernel<", "ffn.relu2", ["dense_mlp.relu2", "moe.shared_relu2"], "ffn",
      "ReLU^2 of the dense MLP / shared expert")
    gemm("ffn.down", ["dense_mlp.down", "moe.shared_down"], "ffn",
         "layer-0 dense MLP / shared-expert down projection", after="ffn.relu2")
    for frag in AR_BF16:
        R(frag, "ffn.all_reduce", ["dense_mlp.all_reduce", "moe.shared_all_reduce"], "collective",
          "TP all-reduce after the dense MLP / shared-expert down projection",
          sync=True, after="ffn.down")
    R("_ergo_norm_residual_norm_kernel", "dense_mlp.norm_residual_norm",
      ["dense_mlp.norm_residual_norm"], "model", "layer-0 post-MLP norm + residual",
      after="ffn.all_reduce")
    for frag in AR_BF16:
        R(frag, "ffn.all_reduce", ["dense_mlp.all_reduce", "moe.shared_all_reduce"], "collective",
          "TP all-reduce after the dense MLP / shared-expert down projection",
          sync=True, before="dense_mlp.norm_residual_norm")
        R(frag, "ffn.all_reduce", ["dense_mlp.all_reduce", "moe.shared_all_reduce"], "collective",
          "TP all-reduce after the dense MLP / shared-expert down projection",
          sync=True, before="moe.router")

    # ---------------- MoE ----------------
    ROUTER = "MoE router GEMM (FP32 logits)"
    gemm("moe.router", ["moe.router"], "ffn", ROUTER, after="ffn.all_reduce")
    gemm("moe.router", ["moe.router"], "ffn", ROUTER, after="moe.chunk_copy")
    for frag in ("route_warp_kernel", "mask_topk_ids_padded_region"):
        R(frag, "moe.route_topk", ["moe.route_topk"], "ffn", "top-8 routing")
    R("mega_moe_pre_dispatch_kernel", "moe.pre_dispatch", ["moe.pre_dispatch"], "ffn",
      "MegaMoE dispatch preparation")
    R("sm100_fp8_fp4_mega_moe_impl", "moe.mega_moe", ["moe.mega_moe_full", "moe.mega_moe"], "ffn",
      "DeepGEMM MegaMoE (NVLink dispatch + MXFP4 ReLU^2 experts + post-expert norm + combine), "
      "one launch per 1920-row chunk", sync=True)
    R(ELEMWISE, "moe.chunk_copy", ["moe.mega_moe_chunk_copy"], "ffn",
      "copy of one MegaMoE chunk's output", after="moe.mega_moe")
    for prev in ("moe.mega_moe", "moe.chunk_copy"):
        R("fused_rmsnorm_kernel", "moe.shared_norm", ["moe.shared_norm"], "ffn",
          "norm of the shared-expert + routed output", after=prev)
    R("_ergo_norm_residual_norm_kernel", "moe.norm_residual_norm", ["moe.norm_residual_norm"],
      "model", "post-FFN norm + residual add + next layer's input norm", after="moe.shared_norm")

    # ---------------- Target epilogue ----------------
    R("CatArrayBatchedCopy_vectorized", "aux_capture", ["aux_capture"], "model",
      "DSpark auxiliary hidden-state capture (concat of the tapped layers)",
      after="moe.norm_residual_norm")
    gemm("epilogue.lm_head", ["epilogue.lm_head"], "model", "target lm_head", after="aux_capture")
    R("ncclDevKernel_AllGather", "epilogue.logits_all_gather", ["epilogue.logits_all_gather"],
      "collective", "vocab-parallel logits all-gather", sync=True, after="epilogue.lm_head")
    R(ELEMWISE, "epilogue.logits_process", ["epilogue.logits_process"], "model",
      "logits post-processing", after="epilogue.logits_all_gather")
    R("apply_token_bitmask_inplace_kernel", "epilogue.grammar_bitmask",
      ["epilogue.grammar_bitmask"], "model", "grammar token bitmask")
    for frag in ("sglang::argmax_kernel", "sglang::argmax_finalize_kernel",
                 "_fused_correct_drafts_and_bonus_kernel", "_finalize_accept_lens_kernel",
                 "_build_out_tokens_kernel"):
        R(frag, "epilogue.argmax_verify", ["epilogue.argmax_verify"], "model",
          "greedy verify: argmax, accepted-draft count, output tokens")

    # ---------------- DSpark draft: context KV of the accepted tokens ----------------
    DX = None  # draft rules claim draft slots only
    for frag in (NVJET,):
        R(frag, "draft.fc", ["draft.fc"], "model",
          "DSpark fc over the captured target hidden states", excl=DX,
          before_name=SPLITK, after_name="index_elementwise_kernel")
        R(frag, "draft.fc", ["draft.fc"], "model",
          "DSpark fc over the captured target hidden states", excl=DX,
          before_name=RMS_TILE, after_name="index_elementwise_kernel")
    R(SPLITK, "draft.fc", ["draft.fc"], "model", "DSpark fc split-K reduce", excl=DX,
      after="draft.fc")
    R(RMS_TILE, "draft.hidden_norm", ["draft.hidden_norm"], "model", "DSpark hidden norm",
      excl=DX, after="draft.fc")
    gemm("draft.context_kv", ["draft.layers.context_kv"], "model",
         "DSpark context K/V projection of the accepted tokens", excl=DX, frags=(NVJET,),
         after="draft.hidden_norm")
    R("_fused_kv_norm_rope_write_kernel", "draft.context_kv_store",
      ["draft.layers.context_kv_norm_rope_store"], "model",
      "DSpark context K/V norm + RoPE + cache write", excl=DX)

    # ---------------- DSpark draft block ----------------
    R(EMBED, "draft.mask_embedding", ["draft.mask_embedding"], "model",
      "DSpark mask-token embedding", excl=DX, before="draft.embedding_all_reduce")
    for frag in AR_F32:
        R(frag, "draft.embedding_all_reduce", ["draft.embedding_all_reduce"], "collective",
          "DSpark embedding FP32 all-reduce", excl=DX, sync=True,
          after_name=EMBED, before_name=VEC)
    R(VEC, "draft.embedding_copies", ["draft.embedding_all_reduce_copies"], "model",
      "FP32 -> BF16 copy after the draft embedding all-reduce", excl=DX,
      after="draft.embedding_all_reduce")
    QKV = "DSpark layer QKV projection (FlashInfer BF16 split-K GEMM or cuBLAS)"
    for frag in (FI_BF16, NVJET, SPLITK):
        R(frag, "draft.qkv_proj", ["draft.layers.qkv_proj"], "model", QKV, excl=DX,
          before_name="_table_qk_norm_rope_kernel")
    for frag in (FI_BF16, NVJET):
        R(frag, "draft.qkv_proj", ["draft.layers.qkv_proj"], "model", QKV, excl=DX,
          before="draft.qkv_proj")
    R("_table_qk_norm_rope_kernel", "draft.qk_norm_rope", ["draft.layers.qk_norm_rope"], "model",
      "DSpark q/k norm + RoPE", excl=DX)
    R("sglang::store_kvcache_kernel", "draft.kv_store", ["draft.layers.kv_store"], "model",
      "DSpark KV-cache write", excl=DX)
    R("QkvBfloat16OBfloat16", "draft.attention", ["draft.layers.attention"], "model",
      "DSpark attention (trtllm-gen, BF16 KV)", excl=DX)
    gemm("draft.o_proj", ["draft.layers.o_proj"], "model", "DSpark o_proj", excl=DX,
         frags=(*GEMMS, FI_BF16), after="draft.attention")
    for frag in AR_BF16:
        R(frag, "draft.attn_all_reduce", ["draft.layers.attn_all_reduce"], "collective",
          "DSpark attention TP all-reduce", excl=DX, sync=True, after="draft.o_proj")
    R(RMS_TILE, "draft.post_norm", ["draft.layers.post_norm"], "model",
      "DSpark post-attention norm", excl=DX, after="draft.attn_all_reduce")
    gemm("draft.gate_up", ["draft.layers.gate_up"], "model", "DSpark gate/up projection",
         excl=DX, frags=(*GEMMS, FI_BF16), after="draft.post_norm")
    R("sglang::act_and_mul_kernel", "draft.silu_and_mul", ["draft.layers.silu_and_mul"], "model",
      "DSpark SiLU-and-mul", excl=DX)
    gemm("draft.down", ["draft.layers.down"], "model", "DSpark down projection", excl=DX,
         after="draft.silu_and_mul")
    for frag in AR_BF16:
        R(frag, "draft.mlp_all_reduce", ["draft.layers.mlp_all_reduce"], "collective",
          "DSpark MLP TP all-reduce", excl=DX, sync=True, after="draft.down")
    for prev in ("draft.mlp_all_reduce", "draft.embedding_copies"):
        R(RMS_TILE, "draft.mlp_norm", ["draft.layers.mlp_norm"], "model",
          "DSpark layer-end norm (and the block's input norm)", excl=DX, after=prev)
    R(NVJET, "draft.lm_head", ["draft.lm_head"], "model", "DSpark lm_head", excl=DX,
      after_name=ELEMWISE, before_name="ncclDevKernel_AllGather")
    R("ncclDevKernel_AllGather", "draft.logits_all_gather", ["draft.logits_all_gather"],
      "collective", "DSpark logits all-gather", excl=DX, sync=True, after="draft.lm_head")
    R("indexSelectSmallIndex<c10::BFloat16", "draft.markov_w1_gather",
      ["draft.markov.markov_w1_gather"], "model", "DSpark Markov head: W1 row gather", excl=DX)
    R(NVJET, "draft.markov_w2", ["draft.markov.markov_w2"], "model",
      "DSpark Markov head: W2 GEMM", excl=DX, after="draft.markov_w1_gather")
    R(NVJET, "draft.markov_w2", ["draft.markov.markov_w2"], "model",
      "DSpark Markov head: W2 GEMM", excl=DX, before_name="_markov_sample_partial_kernel")
    for frag in ("_markov_sample_partial_kernel", "_markov_sample_finish_kernel"):
        R(frag, "draft.markov_sample", ["draft.markov.bias_add", "draft.markov.greedy_argmax"],
          "model", "DSpark Markov head: bias + greedy argmax", excl=DX)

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
