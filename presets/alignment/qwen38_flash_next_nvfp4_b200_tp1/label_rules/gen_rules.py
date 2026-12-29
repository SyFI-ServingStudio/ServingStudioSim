"""Label rules for Qwen3.8-Flash-Next-NVFP4 (MTP k=3) on one B200 (vLLM fork 892da082 / e1423a4d) against the
qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative CostTree. Writes rules.json beside this file.

The kernel side is the diverse_100 capture at this pack's chunk-2048 serving config (Slurm job 6613,
logs/20261013_1_qf_diverse100/profile_nsys), checked against the folded inventories of the 20 campaign cases. The slot
side is the arch's cost manifest (`alignment label slots`).

There is no torch.compile here (breakable CUDA graphs, compile mode NONE), so every eager torch op is its own launch and
every dense linear is a BF16 cuBLAS GEMM (nvjet, a CUTLASS sm80 tile, or a gemv for the N=1 shared-expert gate, with an
optional split-K reduce). GEMMs are told apart by their neighbours only.

forward (one step, FULL graph for a pure verify step, breakable piecewise otherwise):
  prologue   input-id cast, embedding gather, hidden.repeat, PLE n-gram ids (+ the UVA lookup on a side stream)
  HC module  entry norm (hc_combine_norm, or grouped Gemma RMSNorm for layer 0 / after PLE) -> hc_down_silu
             -> hc_up_gate_mix; two per layer plus the final mixer, whose down GEMM and hc_silu are separate
  GDN        qkvz GEMM -> ba GEMM (+ reduce) ->
               pure verify: causal_conv1d_update -> fused post-conv MTP recurrence + gated norm
               otherwise:   (mixed: row index_selects of spec qkv/a/b and non-spec qkv/a/b, spec causal_conv1d_update)
                            -> gdn_prefill_conv -> (mixed: spec rearrange copies + cat, sigmoid-gating recurrence) ->
                            fill + where of the state rows -> FlashInfer chunked delta rule on the state pool ->
                            (mixed: index_copy_ x2) -> gated RMSNorm
             -> out_proj GEMM
  QSA        one q/k/v/gate/index GEMM -> prepare (norms, RoPE, both cache appends) -> indexer logits and top-k of the
             decode rows, then of the prefill rows -> sparse split-K attention (+ merge) of the decode rows ->
             block-sparse attention of the prefill rows -> o_proj GEMM
  PLE        (layer 1) hc_combine, finalize copy, fp8->bf16 cast, scale mul, kv_proj GEMM, ple_gate, ple_conv
             (+ writeback; twice in a mixed step)
  MoE        router GEMM (+ reduce) -> NVFP4 quant -> trtllm routing / FC1 / FC2 / finalize; BF16 shared expert
             (gate_up, SiluAndMul, down, gate GEMM or gemv; on the aux stream when T <= 256); the gate's sigmoid, its
             product and the shared + routed sum are part of the next module's hc_combine_norm (or hc_combine)
draft: MTP step 0 then 2 endpoint passes: input prep (unmodeled), embed, Gemma RMSNorm (native launches) -> fc_embedding,
  Gemma RMSNorm over the 4 streams -> fc_hidden, then an HC + QSA + HC + FP8-block MoE layer, the final mixer and the
  greedy head (row gather, lm_head, argmax). The MTP layer has its own `mtp.` slots and operations.
sample: logits row gather, lm_head, rejection sampler.
preprocess: the PyTorch launches of the input build, the recurrent state copy, and small launches without a price.

Run from the repo root:
  uv run python presets/alignment/qwen38_flash_next_nvfp4_b200_tp1/label_rules/gen_rules.py
"""
import json
from pathlib import Path

SRC = "20261013_1_qf_diverse100/profile_nsys (Slurm job 6613) + 20261013_2_qf_cases 01-20"
QSA_SRC = "01_micro_throughput_c256/profile_nsys (Slurm job 33817, vLLM v0.36.0)"
NONE = "<none>"
rules: list[dict] = []
bodies: dict[str, tuple] = {}

GEMMS = ("nvjet_sm100_tst_", "cutlass_80_tensorop_s16816gemm_bf16", "cute_dsl_skinny_gemm")
SPLITK = "cublasLt::splitKreduce_kernel"
GEMV = "dot_kernel<float, (int)128, (int)0, cublasDotParams<cublasGemvTensorStridedBatched<const __nv_bfloat16>"
GEMV_REDUCE = "reduce_1Block_kernel<float, (int)128, (int)7, cublasGemvTensorStridedBatched<float>"
COMBINE_NORM = "_hc_combine_norm_kernel"
GROUPED_NORM = "_grouped_gemma_rmsnorm_kernel"
HC_SILU = "_hc_silu_kernel"
DOWN_SILU = ("HcDownSiluFma", "HcDownSiluMma", "::hc_down_silu_kernel<")
UP_GATE_MIX = ("HcUpGateMixSmallM", "::hc_up_gate_mix_kernel<")
FP4_QUANT = "vllm::cvt_fp16_to_fp4"
FP8_QUANT = "per_token_group_quant_8bit_register_kernel"
ACT_MUL = "vllm::act_and_mul_kernel"
MUL_BF16 = "BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, at::native::binary_internal::MulFunctor"
BF16_COPY = "at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda"
LONG_COPY = "lambda() (instance 4)]::operator ()() const::[lambda(long) (instance 1)]"
UNROLLED_COPY = "at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda"
SCALE_COPY = "at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda"
GATHER = "vectorized_gather_kernel"
ISEL = "indexSelectSmallIndex"
CAT = "CatArrayBatchedCopy"
PREPARE = "_qsa_prepare_kernel"
GVR2 = "gvr2_topk_decode"
BLOCK_SPARSE_BITMAP = "QTokenKvBlockSparseBitmapMetadataKernel"
BLOCK_SPARSE = "kernel_cutlass_decode_gen_kernel_"
PHYSICAL_SLOTS = "_qsa_physical_slots_kernel"
ZERO_TAIL = "_zero_partial_tail_kernel"
GATE_MUL = "_sigmoid_gate_mul_kernel"
ATTN = "_qsa_sparse_paged_decode_kernel"
MERGE = "_qsa_merge_splitk_kernel"
POST_CONV_MTP = "gdn_decode_post_conv_mtp_kernel"
GATED_NORM = "layer_norm_fwd_kernel"
ROUTING = "moe::dev::routing::"
FINALIZE = "moe::dev::finalize::"
ARGMAX = "_argmax_partial"
ARGMAX_FINISH = "_argmax_finish"
PRE_FC_NORMS = "_fused_pre_fc_norms_split_kernel"


def op(operation, type_, role, slots, phase="forward", exclude_mtp=True):
    key = (type_, role, tuple(slots))  # one operation may run in several phases
    assert bodies.setdefault(operation, key) == key, operation

    def rule(name, **evidence):
        r = {"operation": operation, "name": name, "type": type_, "role": role, "slot_suffixes": list(slots),
             "phase": phase}
        if exclude_mtp:
            r["excluded_slot_prefixes"] = ["unified.mtp."]
        r.update(evidence)
        r["source_experiment"] = QSA_SRC if ".qsa." in f".{operation}" else SRC
        rules.append(r)
    return rule


def gemm(rule, operation, **evidence):
    """A GEMM identified by what precedes it: the GEMM, then its split-K reduce (if any) right after it."""
    for g in GEMMS:
        rule(g, **evidence)
    rule(SPLITK, after=operation)


def gemm_before(rule, operation, before_name=None, before=None):
    """A GEMM identified by what follows it, with or without a split-K reduce in between."""
    ev = {"before_name": before_name} if before_name else {"before": before}
    for g in GEMMS:
        rule(g, **ev)
        rule(g, before=operation, before_name=SPLITK)
    rule(SPLITK, **ev)


# ======================================================================================== forward + draft (shared)
def layer(phase):
    """The HC / QSA / MoE kernels both the target layers and the MTP layer launch."""
    draft = phase == "draft"
    P = "mtp." if draft else ""

    def o(name, type_, role, suffixes):
        if draft:
            return op(P + name, type_, role, ["mtp." + x for x in suffixes], phase=phase, exclude_mtp=False)
        return op(name, type_, role, suffixes, phase=phase)

    # HC module
    o("hc.combine_norm", "model", "hc_combine_norm: residual + injected block output, grouped norm",
      ["attn_hc.combine_norm", "mlp_hc.combine_norm", "final_mixer.combine_norm"])(COMBINE_NORM)
    down_silu = o("hc.down_silu", "model", "HC down projection (10240 -> 324) with SiLU, one launch",
                  ["attn_hc.down_silu", "mlp_hc.down_silu"])
    for kernel in DOWN_SILU:
        down_silu(kernel)
    down = o("hc.final_down", "model", "final mixer's down BF16 GEMM (10240 -> 320)", ["final_mixer.down"])
    gemm(down, P + "hc.final_down", after_name=COMBINE_NORM)
    gemm_before(down, P + "hc.final_down", before_name=HC_SILU)
    o("hc.final_silu", "model", "final mixer's hc_silu (x/4 then SiLU)", ["final_mixer.silu"])(HC_SILU)
    up_gate_mix = o("hc.up_gate_mix", "model", "HC up projection (320 -> 10240) with the gated mean over the 4 streams",
                    ["attn_hc.up_gate_mix", "mlp_hc.up_gate_mix", "final_mixer.up_gate_mix"])
    for kernel in UP_GATE_MIX:
        up_gate_mix(kernel)

    # QSA
    qkv = o("qsa.qkv_index_proj", "attention", "q/k/v + gate + indexer q/k BF16 GEMM (2560 -> 13952)",
            ["qsa.qkv_index_proj"])
    gemm_before(qkv, P + "qsa.qkv_index_proj", before_name=PREPARE)
    o("qsa.prepare", "attention", "norms, partial RoPE, gate split, KV append and compressed index keys in one kernel",
      ["qsa.prepare"])(PREPARE)
    o("qsa.indexer.logits_decode", "attention", "indexer ReLU-sum logits of the decode / verify rows",
      ["qsa.indexer.logits_decode"])("_qsa_mqa_paged_uniform_kernel")
    o("qsa.indexer.logits_prefill", "attention", "indexer logits of the prefill rows",
      ["qsa.indexer.logits_prefill"])("_qsa_mqa_paged_prefill_kernel")
    o("qsa.indexer.topk_decode", "attention", "top-512 of the decode / verify rows",
      ["qsa.indexer.topk_decode"])(GVR2, after=P + "qsa.indexer.logits_decode")
    o("qsa.indexer.topk_prefill", "attention", "top-512 of the prefill rows",
      ["qsa.indexer.topk_prefill"])(GVR2, after=P + "qsa.indexer.logits_prefill")
    attn = o("qsa.attention.decode", "attention", "sparse GQA paged split-K attention of the decode rows (+ split merge)",
             ["qsa.attention.attn_decode"])
    attn(PHYSICAL_SLOTS)
    attn(ATTN)
    attn(MERGE)
    prefill_attn = o("qsa.attention.prefill", "attention",
                     "prefill rows: clear the partial tail blocks, FlashInfer block-sparse attention, sigmoid gate",
                     ["qsa.attention.attn_prefill"])
    for kernel in (ZERO_TAIL, BLOCK_SPARSE_BITMAP, BLOCK_SPARSE, GATE_MUL):
        prefill_attn(kernel)
    o_proj = o("qsa.o_proj", "attention", "o_proj BF16 GEMM (6144 -> 2560)", ["qsa.o_proj"])
    gemm(o_proj, P + "qsa.o_proj", after_name=MERGE)
    gemm(o_proj, P + "qsa.o_proj", after_name=ATTN)
    gemm(o_proj, P + "qsa.o_proj", after_name=GATE_MUL)

    # MoE: router, routed experts, BF16 gated shared expert
    quant = FP8_QUANT if draft else FP4_QUANT
    router = o("moe.router", "ffn", "router BF16 GEMM (2560 -> 512)", ["moe.router"])
    gemm_before(router, P + "moe.router", before_name=quant)
    for g in GEMMS:
        router(g, before=P + "moe.shared.gate_up", before_name=g)
    o("moe.routed.input_quant", "ffn",
      "FP8 block-128 activation quant" if draft else "NVFP4 activation quant (swizzled scales)",
      ["moe.input_quant"])(quant)
    fused = o("moe.routed.fused_moe", "ffn",
              "trtllm-gen " + ("FP8 block-scale" if draft else "NVFP4") + " MoE: routing, FC1, (activation,) FC2, finalize",
              ["moe.routed"])
    fused(ROUTING)
    fused("bmm_")
    fused(FINALIZE)
    if draft:
        fused("moe::dev::activation::")
        o("moe.routed_scale_transpose", "ffn", "FP8 activation-scale transpose copy",
          ["moe.scale_transpose"])(SCALE_COPY, after_name=FP8_QUANT)
    gate_up = o("moe.shared.gate_up", "ffn", "shared expert gate_up BF16 GEMM (2560 -> 1280)", ["moe.shared.gate_up"])
    gemm_before(gate_up, P + "moe.shared.gate_up", before_name=ACT_MUL)
    o("moe.shared.act_and_mul", "ffn", "shared expert SiluAndMul (CUDA op)", ["moe.shared.silu_and_mul"])(ACT_MUL)
    sdown = o("moe.shared.down", "ffn", "shared expert down BF16 GEMM (640 -> 2560)", ["moe.shared.down"])
    gemm(sdown, P + "moe.shared.down", after_name=ACT_MUL)
    sgate = o("moe.shared.gate", "ffn", "shared_expert_gate BF16 GEMM / gemv (2560 -> 1)", ["moe.shared.gate"])
    gemm(sgate, P + "moe.shared.gate", after=P + "moe.shared.down")
    sgate(GEMV, after=P + "moe.shared.down")
    sgate(GEMV_REDUCE, after=P + "moe.shared.gate")
    return o


# ---------------------------------------------------------------- forward-only
fw = layer("forward")

# prologue
emb = op("model.embedding", "model", "embed_tokens row gather (BF16 vocabulary)", ["embedding"])
emb(GATHER, before_name=BF16_COPY)
emb(ISEL, before_name=BF16_COPY)
emb(UNROLLED_COPY, after_name=NONE, before_name=GATHER, note="the token ids, copied just before the gather")
emb(GATHER, before_name=CAT)
op("model.hidden_repeat", "model", "hidden.repeat(1, hc_count)", ["hidden_repeat"])(
    BF16_COPY, before_name="_ple_ngram_ids_kernel")
op("model.hidden_repeat", "model", "hidden.repeat(1, hc_count)", ["hidden_repeat"])(CAT, before_name="_ple_ngram_ids_kernel")
fw("hc.grouped_norm", "model", "grouped Gemma RMSNorm entry of layer 0 and of the layer after PLE",
   ["attn_hc.grouped_norm"])(GROUPED_NORM)

# PLE (layer 1)
op("ple.ngram_ids", "model", "PLE n-gram ids", ["ple.ngram_ids"])("_ple_ngram_ids_kernel")
op("ple.lookup", "model", "PLE FP8 row lookup from the pinned host table (UVA, side stream)",
   ["ple.lookup"])("_lookup_ple_embedding_from_pinned_kernel")
op("ple.hc_combine", "model", "standalone hc_combine before the PLE block", ["ple.combine"])("_hc_combine_kernel")
fin = op("ple.finalize_copy", "model", "_finalize_prefetch copy of the looked-up rows", ["ple.finalize_copy"])
fin(UNROLLED_COPY, before_name="bfloat16_copy_kernel_cuda")
op("ple.dequant_cast", "model", "PLE dequant .to(bf16)", ["ple.dequant_cast"])("bfloat16_copy_kernel_cuda")
op("ple.dequant_scale", "model", "PLE dequant * scale", ["ple.dequant_scale"])(
    MUL_BF16, after_name="bfloat16_copy_kernel_cuda")
kvp = op("ple.kv_proj", "model", "PLE key/value BF16 GEMM (2560 -> 12800)", ["ple.kv_proj"])
gemm_before(kvp, "ple.kv_proj", before_name="_ple_gate_kernel")
op("ple.gate", "model", "PLE grouped norms + sign-sqrt-sigmoid gate", ["ple.gate"])("_ple_gate_kernel")
conv = op("ple.conv", "model", "PLE dilated depthwise short conv (+ state writeback); spec and prefill calls",
          ["ple.conv_decode", "ple.conv_spec", "ple.conv_prefill"])
conv("_ple_conv_kernel")
conv("_ple_conv_writeback_kernel")

# GDN
qkvz = op("gdn.qkvz", "attention", "in_proj_qkvz BF16 GEMM (2560 -> 16384)", ["gdn.qkvz_proj"])
for g in GEMMS:
    for g2 in GEMMS:
        qkvz(g, before="gdn.ba", before_name=g2)
        # In a CUDA graph it runs next to in_proj_ba, on the stream of the MoE before it, once per layer between two MoEs.
        for before_it in (FINALIZE, "_hc_combine_kernel"):
            qkvz(g, after_name=before_it, before_name=g2)
        qkvz(g, after="gdn.qkvz", before_name=g2)
        qkvz(g, after_name=NONE, before="moe.router", before_name=g2)
        qkvz(g, after="hc.up_gate_mix", before_name=g2)
    qkvz(g, after_name=NONE, before_name=NONE, stream_role="concurrent",
         note="a lone GEMM of the MoE stream; with it a step has its 36")
ba = op("gdn.ba", "attention", "in_proj_ba BF16 GEMM (2560 -> 96), with its split-K reduce", ["gdn.ba_proj"])
CONV_UPDATE = "_causal_conv1d_update_kernel"
PREFILL_CONV = "gdn_prefill_conv_kernel"
# Next comes a mixed step's first row select, a verify step's conv or a prefill step's conv.
for follower in (GATHER, ISEL, CONV_UPDATE, PREFILL_CONV):
    gemm_before(ba, "gdn.ba", before_name=follower)
for g in GEMMS:  # the row selects behind it are the next folded body
    ba(g, after="gdn.qkvz", before_name=NONE)
sel = op("gdn.row_select", "attention",
         "index_select of the spec rows (qkv, a, b) and the non-spec rows (qkv, a, b) of a mixed step",
         [f"gdn.{rows}_{tensor}_select" for rows in ("verify", "prefill") for tensor in ("qkv", "beta", "gate")])
for k in (GATHER, ISEL):
    sel(k, after="gdn.ba")
    sel(k, after="gdn.row_select")
    sel(k, after="gdn.spec_decode.causal_conv")
    sel(k, before="gdn.row_select")
    sel(k, before_name=CONV_UPDATE)
    sel(k, before_name=PREFILL_CONV)
    sel(k, after_name=NONE, before_name=NONE,
        note="a lone folded gather body in the forward is always a run of GDN row selects")
op("gdn.verify_conv", "attention", "causal_conv1d_update of a pure verify step (fused path)",
   ["gdn.fused_verify.causal_conv"])(CONV_UPDATE, before_name=POST_CONV_MTP)
sc = op("gdn.spec_decode.causal_conv", "attention", "causal_conv1d_update of a mixed step's spec rows",
        ["gdn.verify.causal_conv"])
for k in (GATHER, ISEL, PREFILL_CONV):
    sc(CONV_UPDATE, before_name=k)
op("gdn.verify_recurrent_norm", "attention", "fused_gdn_decode_post_conv_mtp (recurrence + gated norm)",
   ["gdn.fused_verify.recurrent_norm"])(POST_CONV_MTP)
op("gdn.prefill.conv_prep", "attention", "prefill rows: varlen causal conv with its split and gating, one launch",
   ["gdn.prefill.conv_prep"])(PREFILL_CONV)
rea = op("gdn.spec_rearrange", "attention", "rearrange_mixed_qkv of the spec rows: q / k / v copies and their cat",
         ["gdn.verify.query_copy", "gdn.verify.key_copy", "gdn.verify.value_copy", "gdn.verify.qkv_cat"])
rea(BF16_COPY, after_name=PREFILL_CONV)
rea(BF16_COPY, after="gdn.spec_rearrange")
rea(BF16_COPY, after_name=NONE, before_name=NONE,
    note="a lone folded copy body in the forward is always the spec q/k/v rearrange")
for k in (BF16_COPY, CAT):
    rea(CAT, after_name=k)
rea(CAT, before="gdn.spec_decode.recurrent")
op("gdn.spec_decode.recurrent", "attention", "sigmoid-gating delta-rule update of the spec rows",
   ["gdn.verify.recurrent"])("fused_sigmoid_gating_delta_rule_update_kernel")
state_rows = op("gdn.prefill.state_rows", "attention", "torch.where(has_initial_state, state row, -1): a fill and the select",
                ["gdn.prefill.no_state_row", "gdn.prefill.state_row_select"])
state_rows("at::native::FillFunctor<int>", before_name="where_kernel_impl")
state_rows(SCALE_COPY, after="gdn.prefill.conv_prep")
state_rows("where_kernel_impl", before_name="GatedDeltaNetChunkedKernel")
op("gdn.prefill.chunk_delta_rule", "attention", "FlashInfer Blackwell chunked gated delta rule",
   ["gdn.prefill.chunk_delta_rule"])("GatedDeltaNetChunkedKernel")
op("gdn.output_index_copy", "attention", "core_attn_out.index_copy_ of the spec and non-spec outputs",
   ["gdn.verify_output_index_copy", "gdn.prefill_output_index_copy"])("index_copy_kernel_impl")
op("gdn.gated_norm", "attention", "gated RMSNorm (sigmoid gate)", ["gdn.gated_norm"])(GATED_NORM)
outp = op("gdn.out_proj", "attention", "out_proj BF16 GEMM (6144 -> 2560)", ["gdn.out_proj"])
gemm(outp, "gdn.out_proj", after_name=GATED_NORM)
gemm(outp, "gdn.out_proj", after_name=POST_CONV_MTP)

# ---------------------------------------------------------------- draft-only
dr = layer("draft")
tok = op("mtp.prelude.token_embedding", "model", "MTP embed_tokens row gather", ["mtp.token_embedding"],
         phase="draft", exclude_mtp=False)
tok(GATHER, before_name=PRE_FC_NORMS)
tok(ISEL, before_name=PRE_FC_NORMS)
op("mtp.prelude.norms", "model", "pre_fc_norm_embedding and pre_fc_norm_hidden: one Triton launch for both Gemma RMSNorms",
   ["mtp.input_norms"], phase="draft", exclude_mtp=False)(PRE_FC_NORMS)
fce = op("mtp.prelude.fc_embedding", "model", "fc_embedding BF16 GEMM (2560 -> 2560)", ["mtp.embedding_proj"],
         phase="draft", exclude_mtp=False)
gemm(fce, "mtp.prelude.fc_embedding", after_name=PRE_FC_NORMS)
fch = op("mtp.prelude.fc_hidden", "model", "fc_hidden BF16 GEMM (2560 -> 2560 per stream)", ["mtp.streams_proj"],
         phase="draft", exclude_mtp=False)
gemm(fch, "mtp.prelude.fc_hidden", after="mtp.prelude.fc_embedding")
lg = op("mtp.head.logits_gather", "model", "endpoint row gather before the draft lm_head", ["mtp.head.logits_gather"],
        phase="draft", exclude_mtp=False)
for g in GEMMS:
    lg(GATHER, before_name=g)
    lg(ISEL, before_name=g)
dlm = op("mtp.head.lm_head", "model", "draft lm_head BF16 GEMM (2560 -> 248320)", ["mtp.head.lm_head"], phase="draft",
         exclude_mtp=False)
gemm_before(dlm, "mtp.head.lm_head", before_name=ARGMAX)
reduce = op("mtp.head.logits_reduce", "model", "greedy argmax over the draft logits", ["mtp.head.logits_reduce"],
            phase="draft", exclude_mtp=False)
reduce(ARGMAX)
reduce(ARGMAX_FINISH)

# ---------------------------------------------------------------- sample (target head + rejection sampler)
sel_rows = op("head.logits_gather", "model", "hidden[logits_indices] row gather", ["head.logits_gather"],
              phase="sample")
for g in GEMMS:
    sel_rows(GATHER, before_name=g)
    sel_rows("index_kernel_impl", before_name=g)
lm = op("head.lm_head", "model", "target lm_head BF16 GEMM (2560 -> 248320)", ["head.lm_head"], phase="sample")
for g in GEMMS:
    lm(g)
lm(SPLITK, after="head.lm_head")
rr = op("sample.rejection", "model", "rejection sampler: logits stats, rejection, resample, insert and accepted-count kernels",
        ["sample.rejection"], phase="sample")
for k in ("_compute_local_logits_stats_kernel", "_gather_draft_sampled_kernel", "_rejection_kernel", "_resample_kernel",
          "_insert_resampled_kernel", "_get_num_sampled_and_rejected_kernel"):
    rr(k)
for k in ("_gumbel_sample_kernel", "_gumbel_combine_kernel", "CUDAFunctorOnSelf_"):
    rr(k)
rr("index_elementwise_kernel", after="head.lm_head")
rr("index_elementwise_kernel", before_name="_gumbel_sample_kernel")

# ---------------------------------------------------------------- input build, draft inputs and the update after a step
op("prep.state_copy_before_step", "model", "recurrent states copied to the cache block a request enters",
   ["prep.state_copy_before_step"], phase="preprocess")("precopy_mamba_align_fused_kernel")
op("prep.state_copy_after_step", "model", "recurrent states checked for a block boundary after the step",
   ["prep.state_copy_after_step"], phase="bookkeep")("postprocess_mamba_fused_kernel")

# simulator/models/qwen4_exp/input_build.rs has one entry per launch; their order varies, so they are one operation.
SPLIT = ("request_mask", "sorted_rows", "verify_states", "prefill_states", "verify_starts", "verify_lengths", "prefill_starts",
         "prefill_lengths", "verify_accepted", "query_lengths", "computed_tokens", "has_state", "prefill_has_state")
NGRAM = ("fill", "computed_tokens", "computed_tokens_int64", "positions", "is_valid", "clamp", "tokens", "select", "store")
TORCH_SLOTS = [
    "prep.is_padding", "prep.accepted_tokens", "prep.query_lengths", "prep.verify_rows", "prep.verify_states",
    *(f"prep.{user}_split.{name}" for user in ("gdn", "ple_conv") for name in SPLIT),
    *(f"prep.ngram.{name}" for name in NGRAM),
    "prep.draft.fill", "prep.draft.token_ids", "prep.drafts.store", "prep.drafts.read",
]


def torch_launches(phase):
    return op("prep.torch_launches", "model", "PyTorch fill, copy, index and arithmetic launches of the input build", TORCH_SLOTS,
              phase=phase, exclude_mtp=False)


for phase in ("preprocess", "bookkeep"):
    for k in ("at::native::vectorized_elementwise_kernel", "at::native::unrolled_elementwise_kernel",
              "at::native::index_elementwise_kernel", "at::native::elementwise_kernel<",
              "elementwise_kernel_with_index", "vectorized_gather_kernel"):
        torch_launches(phase)(k)
# No rule, because no price: the small Triton kernels of the input build (`_prepare_*`, `_post_update_kernel`,
# `_build_qsa_metadata_kernel`, block tables and slot mappings) and the scans and sorts (`at_cuda_detail::`).
di = torch_launches("draft")
for k in ("FillFunctor<long>", "CUDAFunctorOnSelf_", "index_elementwise_kernel"):
    di(k)
di(UNROLLED_COPY, before="mtp.prelude.token_embedding")
di(SCALE_COPY, after="mtp.head.logits_reduce")
di(GATHER, after_name=SCALE_COPY)

out = Path(__file__).resolve().parent / "rules.json"
out.write_text(json.dumps({
    "schema_version": 2,
    "note": "Generated by gen_rules.py against the qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative CostTree.",
    "rules": rules,
}, indent=1) + "\n")
print(len(rules), "rules over", len(bodies), "operations")
