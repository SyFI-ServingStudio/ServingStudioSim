"""Label rules for GLM-5.4 NVFP4 DP8/EP8 (vLLM nightly c314ea5e), without speculation and with a DFlash2 draft.
Writes rules.json beside this file and the draft's rules to ../dflash2_label_rules, whose manifest names both files: a rule
whose slot a deployment lacks is an error. The kernel side was read from the diverse_100 captures of 2026-12-31.

A layer visit, as captured (the query path runs on the stream that the KV write is not on):
  input norm -> FP8 quant -> fused qkv_a
    layers with an indexer: FP8 quant -> index key -> head weights (nvjet + split-K reduce)
  norm + RoPE + KV write | q_a norm + quant -> q_b -> (index q_proj) -> W_UK -> query RoPE + quant
    layers with an indexer: key gather -> scores -> top-k, for prefill rows, then for decode rows
  attention, one launch chain per kind of request and per bank of keys, then a join and the merge of the banks
  W_UV with the output's quant in one launch, or W_UV -> FP8 quant -> o_proj
  post norm -> router -> top-k -> staging -> MegaMoE, or FP8 quant -> gate_up -> SiLU*mul -> FP8 quant -> down
A loop boundary adds, normalizes, multiplies and blends with torch's elementwise kernels. With a draft, torch also adds hidden
state and residual before the visits it reads.

Run from the repo root:
  uv run python presets/alignment/glm54_nvfp4_b200_dp8_ep8/label_rules/gen_rules.py
"""
import json
from pathlib import Path

SRC = "20261231_0_glm54_dp8_capture/01_dp8_diverse_100 (Slurm job 34703)"
rules: list[dict] = []


def op(operation, type_, role, slots, phase="forward"):
    def rule(name, **evidence):
        rules.append({"operation": operation, "name": name, "type": type_, "role": role, "slot_suffixes": list(slots),
                      "phase": phase, **({} if phase == "draft" else {"excluded_slot_prefixes": ["unified.dflash2."]}), **evidence, "source_experiment": SRC})
    return rule


FP8_GEMM = "deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl"
FP8_QUANT = "per_token_group_quant_8bit_packed_register_kernel"
ADD_NORM = "vllm::fused_add_rms_norm_kernel"
NVJET = "nvjet_sm100_ts"
REDUCE = "cublasLt::splitKreduce_kernel"
NORM_ROPE = "_norm_rope_kernel"
FUSED_Q = "fused_q_cutedslFusedQKernel"
MEGA_MOE = "deep_gemm::sm100_nvfp4_mega_moe_impl"
TOPK = "single_group_topk"
MLA_DECODE = "prims_tsvariantsmla_decode"
JOIN = "CatArrayBatchedCopy_vectorized"

# ---------------------------------------------------------------- norms
op("embedding", "model", "embedding and the first input norm", ["embedding"])("_fused_embed_norm_kernel")
input_norm = op("input_norm", "model", "residual add + input RMSNorm", ["attention.input_add_rms_norm"])
input_norm(ADD_NORM, after_name=MEGA_MOE, before_name=FP8_QUANT)
input_norm(ADD_NORM, after="dense_ffn.down")
op("region_input_norm", "model", "input RMSNorm after the residual stream is summed", ["attention.input_norm"])("vllm::rms_norm_kernel")
post_norm = op("post_attention_norm", "ffn", "residual add + post-attention RMSNorm", ["post_attention_norm"])
post_norm(ADD_NORM, after="attention.o_proj")
post_norm(ADD_NORM, before_name="LLBf16")
post_norm(ADD_NORM, before_name=NVJET)
final_norm = op("final_norm", "model", "final residual add + RMSNorm", ["final_norm"])
final_norm(ADD_NORM, after_name=MEGA_MOE, before_name="<none>")

# ---------------------------------------------------------------- MLA projections
input_quant = op("attention.input_quant", "attention", "FP8 quant of the attention input", ["attention.input_quant"])
for name in (ADD_NORM, "vllm::rms_norm_kernel"):
    input_quant(FP8_QUANT, after="input_norm" if name == ADD_NORM else "region_input_norm")
input_quant(FP8_QUANT, after_name="elementwise_kernel_with_index")
op("attention.fused_qkv_a", "attention", "fused q_a and kv_a projection", ["attention.fused_qkv_a"])(FP8_GEMM, after="attention.input_quant")
kv_write = op("attention.kv_norm_rope_write", "attention", "KV norm, RoPE and cache write", ["attention.kv_norm_rope_write"])
for name in (FP8_GEMM, REDUCE):
    kv_write(NORM_ROPE, after_name=name)
q_norm = op("attention.q_norm_quant", "attention", "q_a norm and FP8 quant", ["attention.q_norm_quant"])
q_norm(NORM_ROPE, before_name=FP8_GEMM)
op("attention.q_b", "attention", "q_b projection", ["attention.q_b"])(FP8_GEMM, after_name=NORM_ROPE)
op("attention.q_absorb", "attention", "W_UK multiply per head", ["attention.q_absorb"])(NVJET, before_name=FUSED_Q)
op("attention.query_rope_quant", "attention", "query RoPE and FP8 quant", ["attention.query_rope_quant"])(FUSED_Q)

# ---------------------------------------------------------------- indexer
op("indexer.key_input_quant", "attention", "FP8 quant of the index key's input", ["indexer.key_input_quant"])(FP8_QUANT, after="attention.fused_qkv_a")
op("indexer.key", "attention", "index key projection", ["indexer.key"])(FP8_GEMM, after="indexer.key_input_quant")
head_weights = op("indexer.head_weights", "attention", "index head weights", ["indexer.head_weights"])
head_weights(NVJET, after="indexer.key")
head_weights(REDUCE, after="indexer.head_weights")
op("indexer.q_proj", "attention", "index query projection", ["indexer.q_proj"])(FP8_GEMM, after="attention.q_b")
op("indexer.prefill_key_gather", "attention", "gather of a prefill's index keys", ["indexer.prefill_key_gather"])("cp_gather_indexer_k_quant_cache_kernel")
op("indexer.prefill_logits", "attention", "prefill index scores", ["indexer.prefill_logits"])("deep_gemm::sm100_mqa_logits")
prefill_topk = op("indexer.prefill_topk", "attention", "prefill index top-k", ["indexer.prefill_topk"])
decode_topk = op("indexer.decode_topk", "attention", "decode index top-k", ["indexer.decode_topk"])
for kernel in ("topk_decodeGvrMainKernel", "topk_decodeGvrRegClusKernel"):
    prefill_topk(kernel, after="indexer.prefill_logits")
    decode_topk(kernel, after="indexer.decode_logits")
# FlashInfer's one-launch path, and vLLM's top-k of a prefill with few keys.
prefill_topk("topk_decodeGvrTopkRegKernel", after="indexer.prefill_logits")
decode_topk("topk_decodeGvrTopkRegKernel", after="indexer.decode_logits")
for kernel in ("vllm::topKPerRowPrefill", "_canonical_topk_kernel"):
    prefill_topk(kernel)
op("indexer.prefill_logits_topk", "attention", "fused prefill index scores and top-k", ["indexer.prefill_logits_topk"])("fused_mqa_topk")
op("indexer.decode_logits", "attention", "decode index scores", ["indexer.decode_logits"])("deep_gemm::sm100_paged_mqa_logits")

# ---------------------------------------------------------------- attention: every launch of the chain, over both banks of keys
op("attention.index_remap", "attention", "decode token indices to cache slots",
   ["indexer.index_remap", "attention.index_remap", "attention.index_remap_window"])("sparse_mla_index_remap_kernel")
decode = op("attention.sparse_decode", "attention", "sparse MLA of the decode rows", ["attention.sparse_decode", "attention.sparse_decode_window"])
decode(MLA_DECODE)
op("attention.sparse_decode_two_banks", "attention", "sparse MLA of the decode rows over both banks", ["attention.sparse_decode_two_banks"])("opssparse_decode_Kernel")
prefill = op("attention.sparse_prefill", "attention", "sparse MLA of the prefill rows", ["attention.sparse_prefill", "attention.sparse_prefill_window"])
for name in ("_gather_nvfp4_to_e4m3_kernel", "_remap_nvfp4_flat_topk_kernel", "fwd_mla_1cta", "_zero_empty_rows_kernel"):
    prefill(name)
prefill("_finish_dcp_partials_kernel", after_name="fwd_mla_1cta")
decode("_finish_dcp_partials_kernel", after_name=MLA_DECODE)
op("attention.join_requests", "attention", "join of the prefill and decode outputs",
   ["attention.join_requests", "attention.join_requests_window"])(JOIN)
op("attention.merge_banks", "attention", "merge of the two banks' attention", ["attention.merge_banks"])("_merge_banks_kernel")
op("attention.v_up_quant", "attention", "W_UV multiply and FP8 quant", ["attention.v_up_quant"])("uv_quant_UVQuantGemm")
v_up = op("attention.v_up", "attention", "W_UV multiply per head", ["attention.v_up"])
v_up(NVJET, before_name=FP8_QUANT)
v_up("HeadKernel")
o_quant = op("attention.o_proj_input_quant", "attention", "FP8 quant of the attention output", ["attention.o_proj_input_quant"])
o_quant(FP8_QUANT, after="attention.v_up")
o_proj = op("attention.o_proj", "attention", "output projection", ["attention.o_proj"])
o_proj(FP8_GEMM, after="attention.v_up_quant")
o_proj(FP8_GEMM, after="attention.o_proj_input_quant")

# ---------------------------------------------------------------- FFN
op("dense_ffn.gate_up_input_quant", "ffn", "FP8 quant of the dense MLP's input", ["dense_ffn.gate_up_input_quant"])(FP8_QUANT, after="post_attention_norm")
op("dense_ffn.gate_up", "ffn", "dense MLP gate and up", ["dense_ffn.gate_up"])(FP8_GEMM, after="dense_ffn.gate_up_input_quant")
op("dense_ffn.act_and_mul", "ffn", "dense MLP activation", ["dense_ffn.act_and_mul"])("vllm::act_and_mul_kernel")
op("dense_ffn.down_input_quant", "ffn", "FP8 quant before the dense MLP's down", ["dense_ffn.down_input_quant"])(FP8_QUANT, after="dense_ffn.act_and_mul")
op("dense_ffn.down", "ffn", "dense MLP down", ["dense_ffn.down"])(FP8_GEMM, after="dense_ffn.down_input_quant")
router = op("moe.router", "ffn", "router projection", ["moe.router"])
router("LLBf16")
router(NVJET, before_name=TOPK)
router(NVJET, after="post_attention_norm", before_name=REDUCE)
router(REDUCE, before_name=TOPK)
op("moe.router_select", "ffn", "router score and top-k", ["moe.router_select"])(TOPK)
op("moe.input_staging", "ffn", "NVFP4 quant and routes of the MegaMoE inputs", ["moe.input_staging"])("_prepare_megamoe_nvfp4_inputs_kernel")
op("moe.mega_moe", "ffn", "exchange, routed experts and shared expert", ["moe.mega_moe"])(MEGA_MOE)

# ---------------------------------------------------------------- loop boundaries: one operation over all of their slots, because one torch
# kernel name serves several of them
loop = op("loop.boundary", "model", "residual sum, blend and gate of a loop boundary, and the sums a draft reads",
          ["loop.residual_sum", "loop.blend", "loop.gate_norm", "loop.gate_proj", "loop.gate_sigmoid", "draft_tap.sum", "draft_tap.copy"])
for name in ("CUDAFunctor_add<c10::BFloat16>", "vectorized_layer_norm_kernel", "sigmoid_kernel_cuda", "BinaryFunctor<c10::BFloat16", "dot_kernel<float", "reduce_1Block_kernel<float"):
    loop(name)

head = op("lm_head", "model", "LM head", ["lm_head"], phase="sample")
head(NVJET)
head(REDUCE)

SRC = "20261231_1_glm54_dp8_dflash2_capture/02_dp8_dflash2_diverse_100 (Slurm job 34725)"

# ---------------------------------------------------------------- the first kernels of a folded body have nothing before them: read them
# back from what they feed
input_norm(ADD_NORM, before="attention.input_quant")
input_quant(FP8_QUANT, before="attention.fused_qkv_a")
fused_qkv_a = op("attention.fused_qkv_a", "attention", "fused q_a and kv_a projection", ["attention.fused_qkv_a"])
fused_qkv_a(FP8_GEMM, before_name=NORM_ROPE)
fused_qkv_a(FP8_GEMM, before="indexer.key_input_quant")
op("indexer.key_input_quant", "attention", "FP8 quant of the index key's input", ["indexer.key_input_quant"])(FP8_QUANT, before="indexer.key")
op("indexer.key", "attention", "index key projection", ["indexer.key"])(FP8_GEMM, before="indexer.head_weights")
for name in (NVJET, REDUCE):
    head_weights(name, before_name=NORM_ROPE)
head_weights(NVJET, before="indexer.head_weights", before_name=REDUCE)
kv_write(NORM_ROPE, after="indexer.head_weights")
for name in ("_gather_nvfp4_to_e4m3_kernel", "sparse_mla_index_remap_kernel", MLA_DECODE, "launch_clamp_scalar", "sm100_paged_mqa_logits"):
    kv_write(NORM_ROPE, after_name="<none>", before_name=name)
# Alone in its segment: the KV write runs on the main stream, the query's norm beside it.
kv_write(NORM_ROPE, after_name="<none>", before_name="<none>", stream_role="primary")
q_norm(NORM_ROPE, before_name="<none>", stream_role="concurrent")
for attention in ("sparse_decode", "sparse_decode_two_banks", "join_requests"):
    v_up(NVJET, after=f"attention.{attention}")
o_quant(FP8_QUANT, before="attention.o_proj")
o_proj(FP8_GEMM, before="post_attention_norm")
router(NVJET, after="post_attention_norm")
router(NVJET, before="moe.router")
router(REDUCE, after="moe.router")
for name in (NVJET, REDUCE):
    loop(name, before_name="sigmoid_kernel_cuda")
loop(NVJET, before="loop.boundary", before_name=REDUCE)

# ---------------------------------------------------------------- the target after a sum that the draft reads
TORCH_ADD = "CUDAFunctor_add<c10::BFloat16>"
input_norm(ADD_NORM, after_name=TORCH_ADD, before_name=FP8_QUANT)
final_norm(ADD_NORM, after_name=TORCH_ADD, before_name="<none>")

target, rules = rules, []

# ---------------------------------------------------------------- the draft. A gemm is one nvjet kernel, sometimes with a split-K reduce.
RMS_NORM = "vllm::rms_norm_kernel"
GROUPED_CONV = "_dflash2_grouped_conv_kernel"
KV_APPEND = "vllm::reshape_and_cache_flash_kernel"
TORCH_COPY = "direct_copy_kernel_cuda"


def draft(name, role, slots=None):
    return op(f"dflash2.{name}", "model", role, [f"dflash2.{slot}" for slot in slots or [name]], phase="draft")


def draft_gemm(name, role, **evidence):
    gemm = draft(name, role)
    gemm(NVJET, **evidence)
    gemm(REDUCE, after=f"dflash2.{name}")


def gemm_before(name, role, following):
    """A gemm told apart by the operation it feeds: folding can leave it first in its body, with nothing before it."""
    gemm = draft(name, role)
    for kernel in (NVJET, REDUCE):
        gemm(kernel, before=f"dflash2.{following}")
    gemm(NVJET, before=f"dflash2.{name}", before_name=REDUCE)


# The context of new tokens; a mixed step does this for its prefill rows and then for its decode rows. Read back from the key norm.
gemm_before("aux_hidden_fc", "projection of the target's hidden states", "hidden_norm")
draft("hidden_norm", "RMSNorm of the projected states")(RMS_NORM, before="dflash2.fused_kv_proj")
gemm_before("fused_kv_proj", "context key and value of every layer", "layer_major_transpose")
draft("layer_major_transpose", "context KV to layer-major order")(TORCH_COPY, before="dflash2.grouped_k_norm")
draft("grouped_k_norm", "context key RMSNorm")("vllm::rms_norm_kernel<c10::BFloat16, (int)8, (int)4")
context_rope = draft("fused_rope", "context key RoPE")
context_rope(TORCH_COPY, after="dflash2.grouped_k_norm")
context_rope("vllm::rotary_embedding_kernel", after="dflash2.fused_rope")
context_append = draft("context_kv_append", "context KV write")
context_append(KV_APPEND, after="dflash2.fused_rope")
context_append(KV_APPEND, after_name="<none>")
context_append(KV_APPEND, after="dflash2.context_kv_append")

# A layer up to its attention, read back from there.
draft_input_norm = draft("input_add_rms_norm", "residual add + input RMSNorm")
draft_input_norm(RMS_NORM, after_name="AUnaryFunctor")
draft_input_norm(ADD_NORM, after="dflash2.mlp_conv_finish")
gemm_before("attn_conv_projection", "convolution coefficients of the attention", "attn_conv_prepare")
draft("attn_conv_prepare", "grouped convolution before the attention")(GROUPED_CONV, before="dflash2.qkv_proj")
gemm_before("qkv_proj", "query, key and value projection", "q_norm")
draft("q_norm", "query RMSNorm")(RMS_NORM, before="dflash2.k_norm")
draft("k_norm", "key RMSNorm")(RMS_NORM, before="dflash2.rope")
draft("rope", "query and key RoPE")("vllm::rotary_embedding_kernel", before="dflash2.query_kv_append")
draft("query_kv_append", "KV write of the block")(KV_APPEND, before_name="vllm_flash_attncute")
draft("attention", "sliding-window attention, its scheduler and split combine")("vllm_flash_attncute")
draft_gemm("o_proj", "attention output projection", after="dflash2.attention")
draft("attn_conv_finish", "grouped convolution after the attention")(GROUPED_CONV, after="dflash2.o_proj")
draft("post_attn_add_rms_norm", "residual add + post-attention RMSNorm")(ADD_NORM, after="dflash2.attn_conv_finish")
draft_gemm("mlp_conv_projection", "convolution coefficients of the MLP", after="dflash2.post_attn_add_rms_norm")
draft("mlp_conv_prepare", "grouped convolution before the MLP")(GROUPED_CONV, after="dflash2.mlp_conv_projection")
draft_gemm("gate_up_proj", "MLP gate and up", after="dflash2.mlp_conv_prepare")
draft("silu_and_mul", "MLP activation")("vllm::act_and_mul_kernel")
draft_gemm("down_proj", "MLP down", after="dflash2.silu_and_mul")
draft("mlp_conv_finish", "grouped convolution after the MLP")(GROUPED_CONV, after="dflash2.down_proj")

draft_gemm("lm_head", "draft LM head", after_name="vectorized_gather_kernel")
candidates = draft("candidate_topk", "candidates of each position")
candidates("flashinfer::sampling::RadixTopKKernel_Unified")
candidates("flashinfer::sampling::StableSortTopKByValueKernel")
draft_gemm("hidden_projection", "selector projection", after_name=TORCH_COPY)
draft("edge_scores", "scores of candidate pairs", ["edge_scores", "codebook_gather"])("_dflash2_score_edges_kernel")

here = Path(__file__).resolve().parent


def write(directory, name, body):
    directory.mkdir(exist_ok=True)
    (directory / name).write_text(json.dumps(body | {"note": "Written by label_rules/gen_rules.py."}, indent=1) + "\n")


write(here, "rules.json", {"schema_version": 1, "rules": target})
write(here, "manifest.json", {"schema_version": 2, "rule_files": ["rules.json"]})
draft_here = here.parent / "dflash2_label_rules"
write(draft_here, "draft_rules.json", {"schema_version": 1, "rules": rules})
write(draft_here, "manifest.json", {"schema_version": 2, "rule_files": ["draft_rules.json", "../label_rules/rules.json"]})
print(len(target), "target rules,", len(rules), "draft rules")
