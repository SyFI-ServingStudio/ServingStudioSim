//! MLA + DSA indexer, for one TP rank's heads (every rank has the whole indexer).

use crate::config::KimiK31ModelCfg;
use kernel::bridge::DType;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Approximation, Extent, Tensor};
use op::compound::vllm_prefill_chunks::{VllmPrefillBudget, VLLM_INDEXER_MAX_LOGITS_MB};
use op::{self, dsa::batched_gemm, DecodeIndexing, GemmOutput, PagedIndexCache, QueryShardExchange, SparseLatentAttention, TokenIndexer};

use super::batch::{cooperative_topk, graph_topk, persistent_topk, shard_q, PREFILL_SHARE, PREFILL_TOKENS};
use language::query_shard::SHARED_PREFILL_ROWS;

const FP8_SCORING: Approximation = Approximation::PriceOnly("the query is MXFP4; only the scoring kernels of an fp8 query are measured; about 0.2% of a decode step too low (an estimate from B200 rows)");
const CACHE_BLOCK_SIZE: u32 = 64;

/// vLLM `trtllm_gen_query_heads`: trtllm-gen's MLA does not accept head counts between 64 and 128, so they are zero-padded to 128.
fn trtllm_gen_query_heads(gathered_heads: &Dim) -> Dim {
    if 64 < gathered_heads.get() && gathered_heads.get() < 128 { Dim::param("padded_query_heads", 128) } else { gathered_heads.clone() }
}

pub struct MlaAttentionBlock {
    fused_qkv_a: Tensor,
    q_a_norm: Tensor,
    kv_a_norm: Tensor,
    rms_norm_eps: Option<f64>,
    q_b: Tensor,
    index_wk: Tensor,
    index_wq: Tensor,
    q_absorb: Tensor,
    v_up: Tensor,
    g_proj: Tensor,
    o_proj: Tensor,
    heads: Dim,
    q_lora: Dim,
    kv_lora: Dim,
    nope: Dim,
    rope: Dim,
    value: Dim,
    indexer: TokenIndexer,
    sparse: SparseLatentAttention,
    tensor_parallel_size: u32,
    verify_width: u32,
}

/// On [`PREFILL_SHARE`]: the prefill rows this rank gets. With ShardQ each request is split in zigzag blocks, not one contiguous range.
fn shared_rows(value: Tensor, name: &str) -> Tensor {
    dsl::view_with_rows(value, RowCountSource::PaddedTokens, name)
}

impl MlaAttentionBlock {
    pub fn new(layer: usize, model: &KimiK31ModelCfg, tensor_parallel_size: &Dim, max_model_len: u32, verify_width: u32, rms_norm_eps: Option<f64>) -> Self {
        let hidden = Dim::param("hidden", model.hidden);
        let heads = Dim::param("mla_heads", model.num_attention_heads) / tensor_parallel_size.clone();
        let (q_lora, kv_lora) = (Dim::param("q_lora_rank", model.q_lora_rank), Dim::param("kv_lora_rank", model.kv_lora_rank));
        let (nope, rope) = (Dim::param("qk_nope", model.qk_nope_head_dim), Dim::param("qk_rope", model.qk_rope_head_dim));
        let v_head = Dim::param("v_head", model.v_head_dim);
        let value = heads.clone() * v_head.clone();
        let (index_heads, index_head_dim) = (Dim::param("index_heads", model.index_num_heads), Dim::param("index_head_dim", model.index_head_dim));
        let weight = |name: &str, shape: Vec<Dim>| dsl::parameter(&format!("layers.{layer}.mla.{name}.weight"), shape, DType::Bf16);
        MlaAttentionBlock {
            rms_norm_eps,
            fused_qkv_a: weight("fused_qkv_a", vec![q_lora.clone() + kv_lora.clone() + rope.clone(), hidden.clone()]),
            q_a_norm: weight("q_a_norm", vec![q_lora.clone()]),
            kv_a_norm: weight("kv_a_norm", vec![kv_lora.clone()]),
            q_b: weight("q_b", vec![heads.clone() * (nope.clone() + rope.clone()), q_lora.clone()]),
            index_wk: weight("index_wk", vec![index_head_dim.clone() + index_heads.clone(), hidden.clone()]),
            index_wq: weight("index_wq", vec![index_heads.clone() * index_head_dim.clone(), q_lora.clone()]),
            q_absorb: weight("q_absorb", vec![heads.clone(), kv_lora.clone(), nope.clone()]),
            v_up: weight("v_up", vec![heads.clone(), v_head, kv_lora.clone()]),
            g_proj: weight("g_proj", vec![value.clone(), hidden.clone()]),
            o_proj: weight("o_proj", vec![hidden, value.clone()]),
            indexer: TokenIndexer {
                heads: index_heads,
                head_dim: index_head_dim,
                top_k: model.index_topk,
                max_model_len,
                cache: PagedIndexCache {
                    block_size: CACHE_BLOCK_SIZE,
                    quant_block_size: 128,
                    cache_dtype: DType::Fp8E4m3,
                    append_scale_format: "ue8m0",
                    cache_format: "page_planar_fp8_fp32_scale",
                },
                // torch.ops.vllm.sparse_attn_indexer over DeepseekV32IndexerCache, whose metadata packs and slices prefills.
                prefill_budget: Some(VllmPrefillBudget::new(1, u64::from(VLLM_INDEXER_MAX_LOGITS_MB) << 20, max_model_len)),
            },
            sparse: SparseLatentAttention {
                cache_dtype: DType::Fp8E4m3,
                latent_dim: kv_lora.clone(),
                rope_dim: rope.clone(),
                selected_k: model.index_topk,
                softmax_scale_denominator: f64::from(nope.get() + rope.get()).sqrt().round() as u32,
                max_model_len,
                prefill_index_distribution: op::RECENT_CONTIGUOUS,
            },
            heads,
            q_lora,
            kv_lora,
            nope,
            rope,
            value,
            tensor_parallel_size: tensor_parallel_size.get(),
            verify_width,
        }
    }

    /// input: [PaddedTokens, hidden]. Returns an output with the same rows, not yet summed over TP.
    pub fn forward(&self, input: Tensor) -> Tensor {
        let compressed = op::gemm("mla.fused_qkv_a", input, self.fused_qkv_a.transposed(), GemmOutput::New);
        dsl::define_parts(compressed, &[("q", self.q_lora.clone()), ("kv", self.kv_lora.clone()), ("k_rope", self.rope.clone())]);
        let q_a = op::rms_norm("mla.q_a_norm", dsl::part(compressed, "q"), self.q_a_norm, self.rms_norm_eps);
        let latent = op::rms_norm("mla.kv_a_norm", dsl::part(compressed, "kv"), self.kv_a_norm, self.rms_norm_eps);
        let query = op::gemm("mla.q_b", q_a, self.q_b.transposed(), GemmOutput::New);
        dsl::define_parts(query, &[("nope", self.heads.clone() * self.nope.clone()), ("rope", self.heads.clone() * self.rope.clone())]);

        let indices = self.select_tokens(input, q_a);

        op::mla_cache_append("mla.mla_cache_append", latent, dsl::part(compressed, "k_rope"), DType::Fp8E4m3, CACHE_BLOCK_SIZE, "plain");
        let absorbed = batched_gemm("mla.q_absorb", dsl::part(query, "nope"), self.q_absorb);
        let query = op::static_fp8_quant("mla.q_quant", &[absorbed, dsl::part(query, "rope")], None);
        let indices = op::elementwise("mla.index_remap", &[indices], vec![indices.last_dim()], DType::Fp32);
        let attended = self.sparse_attention(query, indices);

        let value = batched_gemm("mla.v_up", attended, self.v_up);
        let gate = op::gemm("mla.g_proj", input, self.g_proj.transposed(), GemmOutput::New);
        // Two launches priced together: sigmoid(gate) reads and writes one row; the multiply reads value and sigmoid, writes one row.
        let gated = op::elementwise("mla.gate_mul", &[gate, gate, value], vec![2 * self.value.clone()], DType::Bf16);
        dsl::define_parts(gated, &[("sigmoid", self.value.clone()), ("product", self.value.clone())]);
        op::gemm("mla.o_proj", dsl::part(gated, "product"), self.o_proj.transposed(), GemmOutput::New)
    }

    /// DSA indexer: selects index_topk tokens for each row. Returns the indices [PaddedTokens, index_topk].
    fn select_tokens(&self, input: Tensor, q_a: Tensor) -> Tensor {
        let indexer = &self.indexer;
        // One projection gives the key and one weight per indexer head.
        let key_and_weights = op::gemm("mla.index_wk", input, self.index_wk.transposed(), GemmOutput::New);
        dsl::define_parts(key_and_weights, &[("key", indexer.head_dim.clone()), ("weights", indexer.heads.clone())]);
        let weights = dsl::part(key_and_weights, "weights");
        let query = op::gemm("mla.index_wq", q_a, self.index_wq.transposed(), GemmOutput::New);
        op::dsa_index_cache_append("mla.index_cache_append", dsl::part(key_and_weights, "key"), indexer.cache);
        // MXFP4 query: e2m1 takes half a byte per element, plus one ue8m0 scale per 32 elements.
        let quantized_width = indexer.heads.clone() * (indexer.head_dim.clone() / 2 + indexer.head_dim.clone() / 32);
        let query = op::elementwise("mla.index_q_quant", &[query], vec![quantized_width], DType::Fp8E4m3);
        let indices = dsl::uninitialized_activation("mla.token_indices", vec![Extent::BatchRows(RowCountSource::PaddedTokens), Extent::Fixed(Dim::param("index_topk", indexer.top_k))], DType::Fp32, false);
        dsl::on_batch(PREFILL_SHARE, || {
            let logits = op::causal_tail_mqa_logits("mla.index_prefill_logits", shared_rows(query, "mla.shared_index_query"), shared_rows(weights, "mla.shared_index_weights"), indexer)
                .approximated(FP8_SCORING);
            op::causal_tail_topk("mla.index_prefill_topk", logits, shared_rows(indices, "mla.shared_indices"), indexer);
        });
        let logits = op::paged_index_logits_decode("mla.index_decode_logits", query, weights, indexer, &self.decode_indexing()).approximated(FP8_SCORING);
        for (name, runs) in [("mla.index_decode_topk", cooperative_topk()), ("mla.index_decode_topk_persistent", persistent_topk()), ("mla.index_decode_topk_graph", graph_topk())] {
            dsl::when(&runs, || op::paged_index_topk_decode(name, logits, indices, indexer, &self.decode_indexing()));
        }
        indices
    }

    fn decode_indexing(&self) -> DecodeIndexing {
        DecodeIndexing {
            rows_per_request: self.verify_width,
            tokens_per_key: 1,
            logits_context_mode: "uniform",
            // A GPU without a machine keeps its rows, which are timed on draws from the scores a live indexer gave.
            topk_context_mode: if common::gpu::has_machine(&dsl::gpu_name()) { "uniform_random" } else { "uniform_measured" },
            page_mapping: "unique_scattered",
        }
    }

    /// Prefill (split by head, or with ShardQ by token with all heads on each rank), then decode. Returns [PaddedTokens, heads·kv_lora].
    fn sparse_attention(&self, query: Tensor, indices: Tensor) -> Tensor {
        let latent_width = self.kv_lora.clone() + self.rope.clone();
        let by_heads = || op::sparse_mla_prefill("mla.sparse_prefill", query, indices, self.heads.clone(), &self.sparse);
        let attended = dsl::if_else(&shard_q().negated(), "mla.attended", by_heads, || {
            let rank_count = self.tensor_parallel_size;
            let all_heads_query = op::sparse_mla_shard_exchange("mla.shard_q", query, QueryShardExchange::HeadsToTokens, rank_count, self.heads.clone(),
                latent_width.clone(), PREFILL_TOKENS, SHARED_PREFILL_ROWS);
            let gathered_heads = self.heads.clone() * rank_count;
            let padded_heads = trtllm_gen_query_heads(&gathered_heads);
            let all_heads_output = dsl::on_batch(PREFILL_SHARE, || {
                // The exchange returns this rank's rows, from the first row on.
                let all_heads_query = dsl::view_leading_rows(all_heads_query, RowCountSource::Tokens, "mla.shared_query");
                let padded_query = if padded_heads == gathered_heads {
                    all_heads_query
                } else {
                    op::elementwise("mla.shard_q_pad_heads", &[all_heads_query], vec![padded_heads.clone() * latent_width.clone()], DType::Fp8E4m3)
                };
                op::sparse_mla_prefill("mla.sparse_prefill_shard_q", padded_query, shared_rows(indices, "mla.shared_slots"), padded_heads.clone(), &self.sparse)
            });
            op::sparse_mla_shard_exchange("mla.unshard_out", all_heads_output, QueryShardExchange::TokensToHeads, rank_count, self.heads.clone(),
                self.kv_lora.clone(), PREFILL_TOKENS, RowCountSource::PaddedTokens)
        });
        op::sparse_mla_spec_verify("mla.sparse_decode", query, indices, attended, self.heads.clone(), &self.sparse, self.verify_width);
        attended
    }
}
