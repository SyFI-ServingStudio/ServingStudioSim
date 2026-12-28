//! The DSA attention sublayer of GLM-5.3: MLA (latent KV), an indexer pooled by tokens_per_pool, and sparse attention. One copy per TP
//! rank: MLA heads are split by TP, indexer heads are replicated.
//!
//! Modeling decisions (not DSL rules):
//! - The small kernels between the indexer and MLA (k norm, weights × scale, pool write, pool expansion, layout copy) have no L1 kind of
//!   their own and are priced by their bytes as elementwise.
//! - The small eager torch launches around them (`dsa.glue.*`, `dsa.prefill_glue.*`) are listed one by one, with counts and bytes per row
//!   as in vLLM 5629b2614's `glm5next/nvidia/sparse_indexer.py`, and are also priced as elementwise.
//! - Everything inside attention uses the real rows (no CUDA graph padding).

use crate::unison::model::glm53_flash_config::{CACHE_BLOCK_SIZE, Glm53FlashModelCfg, Glm53FlashVllmParallel, SELECTED_K};
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::{BatchPredicate, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::model::query_shard::{shard_q, QueryShardRule, DECODE_AND_SHARED_ROWS, DEFAULT_MIN_PREFILL_TOKENS, PREFILL_SHARE, SHARED_PREFILL_ROWS};
use crate::unison::op::dsa::{self, DecodeIndexerPricing, RowwiseOpCost, RowwiseOpRowCount, IndexPools, KpoolIndexer, KpoolSparseMla};
use crate::unison::op::dsa_fused::{self, SplitRowColumns, SplitRows};
use crate::unison::op::math::{DenseAttentionKeys, OpMath, RowGroup};
use crate::unison::op::{self, DenseAttentionHeads, GemmOutput, OperandNames, QueryShardExchange};

use super::kda::{self, PREFILL_BATCH};

const ACTIVATION_DTYPE: DType = DType::Bf16;

// Scale a slow copy's bytes to its measured time at T = 2048 (capture 20260924_0, iteration 886), below streaming bandwidth.
/// MLA layout copies. q_concat: 64 MiB in 98.4 us, ~1/10 of streaming bandwidth; output_copy: 64 MiB in 32.2 us, ~1/3.5 (7/2).
const Q_CONCAT_EFFECTIVE_FACTOR: u32 = 10;
const OUTPUT_COPY_EFFECTIVE_NUM: u32 = 7;
const OUTPUT_COPY_EFFECTIVE_DEN: u32 = 2;
/// Prefill gathers over tokens_per_pool in two launches.
const PREFILL_GATHER_LAUNCHES: u32 = 2;

/// Row size for copies priced by total bytes: profile.db has torch copies measured at this width.
pub(super) const COPY_PRICED_ROW_BYTES: u32 = 4096;
/// Input row size for int32 to int64 casts, for the same reason (casting the 512 selected pool ids has this width).
const INT64_CAST_PRICED_ROW_BYTES: u32 = 2048;

/// The four launches that write causal indices: arange, broadcast copy into the rows, `column > position`, and the masked −1 fill.
const CAUSAL_FILL_LAUNCHES: u32 = 4;

/// Divisor when the MLA query and latent KV convert to fp8: the checkpoint has none and the engine uses 1 (vLLM 5629b2614
/// `mla_attention.py`, `_q_scale` and `_k_scale`; printed after loading the real weights, all are 1.0).
const LATENT_FP8_SCALE: f64 = 1.0;

/// Attention for prefill rows when no prefill context in the batch exceeds index_topk (rows see their whole prefix, no need to select).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ShortPrefillAttention {
    #[default]
    /// Sparse MLA together with the decode rows, on causal indices. vLLM does this with `sparse_mla_force_mqa`.
    SparseSelected,
    /// vLLM's default: expand the latents into per-head keys and values for dense attention; continued requests attend once more over the
    /// cached prefix and merge by logsumexp. Decode rows still use sparse MLA. profile.db has no rows for some of its kernels yet, so
    /// choosing it cannot build a cost model.
    AttendAll,
}

/// How sparse MLA's prefill queries are split over the TP group. Decode rows are always split by head.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefillQuerySharding {
    #[default]
    /// Each rank computes its own heads for all rows. vLLM does this with `attention_config.sparse_mla_shard_q` off.
    ByHeads,
    /// vLLM's default under TP (ShardQ): in iterations with enough prefill ([`QueryShardRule::applies`]) each rank computes all heads for
    /// its own tokens, with an exchange across ranks before and after, and the indexer scores and selects for those tokens only. Other
    /// iterations are as ByHeads.
    ByTokens,
}

/// How the deployment runs DSA: rows per request, indexer pricing, fused launches. `Default`: plain decoding, launched one by one.
#[derive(Clone, Copy, Debug)]
pub struct DsaKernelPath {
    /// Rows per decode request: 1 for plain decoding, 1 + draft tokens for speculative verify.
    pub verify_width: u32,
    pub decode_pricing: DecodeIndexerPricing,
    /// The five projections of hidden are one fp32-output gemm; one kernel splits and normalizes the decode rows and writes both caches.
    pub fused_hidden_projection: bool,
    /// q_b and the indexer's wq_b are one gemm; Hadamard, quantization and weight scaling are one launch.
    pub fused_query_projection: bool,
    /// The q absorb outputs fp8 directly.
    pub absorb_quantizes: bool,
    /// The pools selected for decode rows are written directly as a page table.
    pub fused_page_table: bool,
    pub short_prefill_attention: ShortPrefillAttention,
    pub prefill_query_sharding: PrefillQuerySharding,
    /// Fewest prefill rows for ByTokens in an iteration: vLLM's `attention_config.sparse_mla_shard_q_min_tokens`.
    pub shard_q_min_tokens: u32,
}

impl Default for DsaKernelPath {
    fn default() -> Self {
        DsaKernelPath {
            verify_width: 1,
            decode_pricing: DecodeIndexerPricing::LongestContext,
            fused_hidden_projection: false,
            fused_query_projection: false,
            absorb_quantizes: false,
            fused_page_table: false,
            short_prefill_attention: ShortPrefillAttention::SparseSelected,
            prefill_query_sharding: PrefillQuerySharding::ByHeads,
            shard_q_min_tokens: DEFAULT_MIN_PREFILL_TOKENS,
        }
    }
}

impl DsaKernelPath {
    /// Call names of the launches the engine writes as plain torch expressions (the other small ones are triton); deployments give them
    /// other candidate backends. Fused ones are not recorded and not listed.
    pub fn eager_torch_calls(&self) -> Vec<&'static str> {
        let mut calls = vec![
            "dsa.glue.topk_buffer_fill", "dsa.prefill_glue.pool_ids_to_int64", "dsa.prefill_glue.positions_to_int32", "dsa.prefill_glue.seq_lens_plus_one",
            "dsa.prefill_glue.topk_buffer_copy", "dsa.prefill_glue.short_positions_to_int32", "dsa.prefill_glue.short_causal_fill",
            "dsa.glue.positions_to_int32", "dsa.glue.short_decode_causal_fill",
        ];
        if !self.fused_hidden_projection {
            calls.push("dsa.glue.hidden_fp32_cast");
        }
        if !self.fused_page_table {
            calls.extend(["dsa.glue.pool_ids_to_int64", "dsa.glue.seq_lens_plus_one", "dsa.glue.topk_buffer_copy"]);
        }
        if self.short_prefill_attention == ShortPrefillAttention::AttendAll {
            calls.push("dsa.short_prefill.output_copy");
        }
        if self.prefill_query_sharding == PrefillQuerySharding::ByTokens {
            calls.extend(["dsa.shard_q.row_ids_to_int64", "dsa.shard_q.query_rows", "dsa.shard_q.weight_rows", "dsa.shard_q.position_rows", "dsa.shard_q.decode_output_copy"]);
        }
        calls
    }

    /// Set for [`PrefillQuerySharding::ByTokens`]: batches first go through [`QueryShardRule::attach_share_and_rows`].
    pub fn query_shard_rule(&self, model: &Glm53FlashModelCfg, tp_size: u32) -> Option<QueryShardRule> {
        (self.prefill_query_sharding == PrefillQuerySharding::ByTokens).then_some(QueryShardRule {
            tp_size, index_topk: model.index_topk, min_prefill_tokens: self.shard_q_min_tokens, max_decode_rows: self.verify_width,
        })
    }
}

/// Projections of hidden: four separate gemms, one of them the q / kv down-projection, or one fused fp32 gemm.
enum HiddenProjection {
    Separate { fused_qkv_a: Tensor, wk_weights: Tensor, head_weights: Tensor, gate_score: Tensor },
    Fused { weight: Tensor, columns: SplitRowColumns },
}

enum QueryProjection {
    Separate { q_b_proj: Tensor, wq_b: Tensor },
    /// [heads·qk_nope + index_heads·index_dim, q_lora].
    Fused(Tensor),
}

/// Per-row tensors computed before attention, each [Tokens, …].
struct AttentionRows {
    query_nope: Tensor,
    latent_kv: Tensor,
    index_key: Tensor,
    gate_score: Tensor,
    quantized_query: Tensor,
    index_weights: Tensor,
    token_indices: Tensor,
}

pub struct DsaAttentionBlock {
    hidden_projection: HiddenProjection,
    query_projection: QueryProjection,
    /// RMSNorm weights after the down-projections of [q, latent kv].
    latent_norms: [Tensor; 2],
    /// LayerNorm of the indexer key: [weight, bias], fp32.
    index_key_norm: [Tensor; 2],
    q_absorb: Tensor,
    v_up: Tensor,
    /// Expands latents to per-head key ‖ value; only for [`ShortPrefillAttention::AttendAll`].
    dense: Option<(Tensor, DenseAttentionHeads)>,
    o_proj: Tensor,
    q_lora_rank: Dim,
    kv_lora_rank: Dim,
    index_heads: Dim,
    index_head_dim: Dim,
    hidden_width: Dim,
    query_nope_width: Dim,
    path: DsaKernelPath,
    /// This rank's MLA heads.
    heads: Dim,
    rms_eps: f64,
    indexer: KpoolIndexer,
    index_pools: IndexPools,
    sparse_attention: KpoolSparseMla,
    tensor_parallel_size: u32,
    mla_cache: Tensor,
    /// The deployment's kernel path has MLA's two layout copies, q concat and output copy.
    mla_layout_copies: bool,
}

impl DsaAttentionBlock {
    pub fn with_kernel_path(layer: usize, model: &Glm53FlashModelCfg, parallel: &Glm53FlashVllmParallel, path: DsaKernelPath) -> Self {
        let tp_size = u32::from(parallel.tp_size);
        assert!(path.short_prefill_attention == ShortPrefillAttention::SparseSelected || path.verify_width == 1, "短上下文的普通 attention 还没有接投机验证：decode 行按每请求一行算");
        if path.prefill_query_sharding == PrefillQuerySharding::ByTokens {
            let one_launch_per_step = !path.fused_hidden_projection && !path.fused_query_projection && !path.absorb_quantizes && !path.fused_page_table;
            assert!(tp_size > 1, "TP1 没有别的 rank 可以分 token");
            assert!(path.verify_width == 1 && one_launch_per_step && !parallel.kernel_path.mla_layout_copies,
                "按 token 分 prefill query 只接了普通解码、逐个发射、没有 MLA layout copy 的路径（vLLM 5629b2614）");
        }
        assert!(model.num_attention_heads % tp_size == 0, "attention heads {} 不能被 TP {tp_size} 整除", model.num_attention_heads);
        // MLA heads are split by TP; every rank has all indexer heads. hidden is not split.
        let heads = Dim::param("num_attention_heads", model.num_attention_heads) / Dim::param("tp", tp_size);
        let hidden = Dim::param("hidden", model.hidden);
        let q_lora_rank = Dim::param("q_lora_rank", model.q_lora_rank);
        let kv_lora_rank = Dim::param("kv_lora_rank", model.kv_lora_rank);
        let qk_nope_head_dim = Dim::param("qk_nope_head_dim", model.qk_nope_head_dim);
        let v_head_dim = Dim::param("v_head_dim", model.v_head_dim);
        let index_heads = Dim::param("index_n_heads", model.index_n_heads);
        let index_head_dim = Dim::param("index_head_dim", model.index_head_dim);
        let prefix = format!("layers.{layer}.dsa");
        let weight = |name: &str, shape: Vec<Dim>| dsl::parameter(&format!("{prefix}.{name}.weight"), shape, ACTIVATION_DTYPE);
        // fp8 with block scales in the checkpoint; the engine restores bf16 when it loads them.
        let dequantized = |name: &str, shape: Vec<Dim>| dsl::parameter_converted_from(&format!("{prefix}.{name}.weight"), shape, ACTIVATION_DTYPE, Some(DType::Fp8E4m3));
        // bf16 in the checkpoint; the engine converts them to fp32.
        let widened = |name: &str, shape: Vec<Dim>| dsl::parameter_converted_from(&format!("{prefix}.{name}"), shape, DType::Fp32, Some(DType::Bf16));
        let index_key_norm = |name: &str| widened(&format!("indexer.k_norm.{name}"), vec![index_head_dim.clone()]);
        let indexer = KpoolIndexer {
            index_heads: index_heads.clone(),
            index_head_dim: index_head_dim.clone(),
            index_topk: model.index_topk,
            tokens_per_pool: model.index_kpool,
            max_model_len: parallel.max_model_len,
            cache_block_size: CACHE_BLOCK_SIZE,
            max_logits_bytes: u64::from(parallel.kernel_path.indexer_max_logits_mb) * 1024 * 1024,
            verify_width: path.verify_width,
            decode_pricing: path.decode_pricing,
            scores_every_prefill: false,
        };
        let sparse_attention = KpoolSparseMla {
            heads: heads.clone(),
            latent_dim: kv_lora_rank.clone(),
            rope_dim: Dim::param("qk_rope_head_dim", 0),
            selected_k: SELECTED_K,
            index_topk: model.index_topk,
            index_kpool: model.index_kpool,
            softmax_scale_denominator: integer_sqrt(model.qk_nope_head_dim),
            cache_dtype: DType::Fp8E4m3,
            cache_scale: LATENT_FP8_SCALE,
            cache_block_size: CACHE_BLOCK_SIZE,
            max_model_len: parallel.max_model_len,
            decode_remap_elsewhere: path.fused_page_table,
            query_is_shard: false,
        };
        DsaAttentionBlock {
            index_pools: IndexPools::new(&format!("{prefix}.indexer"), &indexer),
            mla_cache: dsa::mla_cache(&format!("{prefix}.mla_cache"), &sparse_attention),
            latent_norms: [weight("q_a_layernorm", vec![q_lora_rank.clone()]), weight("kv_a_layernorm", vec![kv_lora_rank.clone()])],
            index_key_norm: [index_key_norm("weight"), index_key_norm("bias")],
            hidden_projection: if path.fused_hidden_projection {
                let columns = SplitRowColumns { q_lora: q_lora_rank.clone(), kv_lora: kv_lora_rank.clone(), index_dim: index_head_dim.clone(), index_heads: index_heads.clone() };
                let width = columns.q_lora.clone() + columns.kv_lora.clone() + 2 * columns.index_dim.clone() + columns.index_heads.clone();
                HiddenProjection::Fused { weight: weight("hidden_proj", vec![width, hidden.clone()]), columns }
            } else {
                HiddenProjection::Separate {
                    fused_qkv_a: dequantized("fused_qkv_a", vec![q_lora_rank.clone() + kv_lora_rank.clone(), hidden.clone()]),
                    wk_weights: weight("indexer.wk_weights", vec![index_head_dim.clone() + index_heads.clone(), hidden.clone()]),
                    head_weights: widened("indexer.head_weights.weight", vec![index_heads.clone(), hidden.clone()]),
                    gate_score: weight("indexer.kpool_gate_score", vec![index_head_dim.clone(), hidden.clone()]),
                }
            },
            query_projection: {
                let (query_nope, index_query) = (heads.clone() * qk_nope_head_dim.clone(), index_heads.clone() * index_head_dim.clone());
                if path.fused_query_projection {
                    QueryProjection::Fused(weight("q_lora_proj", vec![query_nope + index_query, q_lora_rank.clone()]))
                } else {
                    QueryProjection::Separate {
                        q_b_proj: dequantized("q_b_proj", vec![query_nope, q_lora_rank.clone()]),
                        wq_b: weight("indexer.wq_b", vec![index_query, q_lora_rank.clone()]),
                    }
                }
            },
            q_absorb: weight("q_absorb", vec![heads.clone(), kv_lora_rank.clone(), qk_nope_head_dim.clone()]),
            dense: (path.short_prefill_attention == ShortPrefillAttention::AttendAll).then(|| {
                let width = heads.clone() * (qk_nope_head_dim.clone() + v_head_dim.clone());
                let dense_heads = DenseAttentionHeads { heads: heads.clone(), key_dim: qk_nope_head_dim.clone(), value_dim: v_head_dim.clone(), max_key_tokens: model.index_topk };
                (dequantized("kv_b_proj", vec![width, kv_lora_rank.clone()]), dense_heads)
            }),
            v_up: weight("v_up", vec![heads.clone(), v_head_dim.clone(), kv_lora_rank.clone()]),
            hidden_width: hidden.clone(),
            query_nope_width: heads.clone() * qk_nope_head_dim,
            path,
            o_proj: dequantized("o_proj", vec![hidden, heads.clone() * v_head_dim]),
            indexer,
            sparse_attention,
            tensor_parallel_size: tp_size,
            q_lora_rank,
            kv_lora_rank,
            index_heads,
            index_head_dim,
            heads,
            rms_eps: model.rms_norm_eps,
            mla_layout_copies: parallel.kernel_path.mla_layout_copies,
        }
    }

    /// hidden: [RowCountSource::Tokens, hidden] bf16 (real rows). Returns o_proj's partial sum in the same shape; the caller all-reduces.
    pub fn forward(&self, hidden: Tensor) -> Tensor {
        // Down-project and normalize q and latent kv; the fused projection also gives the indexer's key, gate score and per-head weights.
        let (latents, fused_rows) = self.project_latents(hidden);
        let latent_kv = dsl::part(latents, "kv");
        let (query_nope, index_query) = self.project_query(dsl::part(latents, "q"));
        // Indexer: per-head weights and key; the query gets a Hadamard rotation and is quantized.
        let (index_key, head_weights) = match (&self.hidden_projection, &fused_rows) {
            (HiddenProjection::Separate { wk_weights, head_weights, .. }, _) => self.index_key_and_weights(hidden, *wk_weights, *head_weights),
            (HiddenProjection::Fused { .. }, rows) => rows.as_ref().map(|rows| (rows.index_key, rows.head_weights)).expect("融合投影给出各段"),
        };
        let (quantized_query, index_weights) = self.quantize_index_query(index_query, head_weights);
        let gate_score = match (&self.hidden_projection, &fused_rows) {
            (HiddenProjection::Separate { gate_score, .. }, _) => op::gemm("dsa.indexer.kpool_gate_score", hidden, gate_score.transposed(), GemmOutput::New),
            (HiddenProjection::Fused { .. }, rows) => rows.as_ref().map(|rows| rows.gate_score).expect("融合投影给出各段"),
        };

        // Select pools: the token positions each row attends to are written into token_indices.
        let token_indices = dsa::token_indices("dsa.token_indices", SELECTED_K);
        self.store_prefill_pools(index_key, gate_score);
        // With a fused page table the decode rows bypass this buffer.
        let buffer_rows = if self.path.fused_page_table { RowwiseOpRowCount::PrefillTokens } else { RowwiseOpRowCount::Tokens };
        dsa::clear_token_indices("dsa.glue.topk_buffer_fill", token_indices, launch_cost(buffer_rows, 0, 4 * SELECTED_K));
        let rows = AttentionRows { query_nope, latent_kv, index_key, gate_score, quantized_query, index_weights, token_indices };
        let values = dsl::variant("dsa.prefill_query_sharding", self.path.prefill_query_sharding, [
            (PrefillQuerySharding::ByHeads, &|| self.attend_by_heads(&rows)),
            (PrefillQuerySharding::ByTokens, &|| {
                let by_heads = dsl::when(&shard_q().negated(), || self.attend_by_heads(&rows));
                let by_tokens = dsl::when(&shard_q(), || self.attend_by_tokens(&rows));
                dsl::select(&shard_q(), by_tokens, by_heads, "dsa.sharded_values")
            }),
        ]);
        op::gemm("dsa.o_proj", values, self.o_proj.transposed(), GemmOutput::New)
    }

    /// Pool selection, latent cache write, attention, v up: each rank its own heads, all rows. Returns [Tokens, heads·v_head_dim].
    fn attend_by_heads(&self, rows: &AttentionRows) -> Tensor {
        let AttentionRows { query_nope, latent_kv, token_indices, .. } = *rows;
        self.select_prefill(rows.quantized_query, rows.index_weights, token_indices);
        let decode_page_table = self.select_decode(rows.index_key, rows.gate_score, rows.quantized_query, rows.index_weights, token_indices);

        // Latent KV is cached before the q absorb; with the fused projection the split launch already wrote the decode rows.
        let append_rows = if self.path.fused_hidden_projection { RowCountSource::PrefillTokens } else { RowCountSource::Tokens };
        dsa::mla_cache_append("dsa.sparse_mla.mla_cache_append", latent_kv, self.mla_cache, append_rows, &self.sparse_attention);

        // Prefill rows with short contexts have two paths.
        dsl::variant("dsa.short_prefill_attention", self.path.short_prefill_attention, [
            (ShortPrefillAttention::SparseSelected, &|| dsa::batched_gemm("dsa.v_up", self.sparse_latents(query_nope, token_indices, decode_page_table), self.v_up)),
            (ShortPrefillAttention::AttendAll, &|| self.attend_all_when_short(query_nope, latent_kv, token_indices, decode_page_table)),
        ])
    }

    /// [`Self::attend_by_heads`] with the prefill rows split over the ranks by token (vLLM 5629b2614's ShardQ): this rank scores and
    /// selects only for its tokens, runs their attention with all heads, then exchanges back to shards by head. Decode rows are not
    /// exchanged and stay split by head. The q absorb, quantization and v up cover all rows.
    ///
    /// Source: `v1/attention/ops/shardq.py`; `shardq_gather_indices` in `models/glm5next/nvidia/sparse_indexer.py`; the `use_shardq`
    /// branches in `model_executor/layers/attention/mla_attention.py`.
    fn attend_by_tokens(&self, rows: &AttentionRows) -> Tensor {
        // Only the leading rows of the index buffer are used: the decode rows, then this rank's prefill rows.
        let token_indices = dsl::view_leading_rows(rows.token_indices, DECODE_AND_SHARED_ROWS, "dsa.shard_q.token_indices");
        self.select_shared_prefill(rows.quantized_query, rows.index_weights, token_indices);
        self.select_decode(rows.index_key, rows.gate_score, rows.quantized_query, rows.index_weights, token_indices);
        dsa::mla_cache_append("dsa.sparse_mla.mla_cache_append", rows.latent_kv, self.mla_cache, RowCountSource::Tokens, &self.sparse_attention);

        let query = self.quantized_latent_query(rows.query_nope);
        let (rank_count, latent) = (self.tensor_parallel_size, self.kv_lora_rank.clone());
        let all_heads_query = op::sparse_mla_shard_exchange("dsa.shard_q.shard_q", query, QueryShardExchange::HeadsToTokens, rank_count, self.heads.clone(), latent.clone(),
            RowCountSource::PrefillTokens, SHARED_PREFILL_ROWS);
        let has_decode = BatchPredicate::row_count_at_most(RowCountSource::DecodeRequests, 0).negated();
        let decode_rows = |tensor: Tensor, name: &str| dsl::view_leading_rows(tensor, RowCountSource::DecodeRequests, name);
        let decode_latents = dsl::when(&has_decode, || dsa::kpool_sparse_mla("dsa.shard_q.decode_sparse_mla", decode_rows(query, "dsa.shard_q.decode_query"),
            decode_rows(token_indices, "dsa.shard_q.decode_token_indices"), None, self.mla_cache, ACTIVATION_DTYPE, &self.sparse_attention));
        let all_heads = KpoolSparseMla { heads: self.heads.clone() * rank_count, query_is_shard: true, ..self.sparse_attention.clone() };
        let shared_token_indices = dsl::view_rows_after(token_indices, RowCountSource::DecodeRows, SHARED_PREFILL_ROWS, "dsa.shard_q.prefill_token_indices");
        let all_heads_latents = dsl::on_batch(PREFILL_SHARE, || dsa::kpool_sparse_mla("dsa.shard_q.prefill_sparse_mla", all_heads_query, shared_token_indices, None, self.mla_cache,
            ACTIVATION_DTYPE, &all_heads));
        let latents = op::sparse_mla_shard_exchange("dsa.shard_q.unshard_out", all_heads_latents, QueryShardExchange::TokensToHeads, rank_count, self.heads.clone(), latent,
            RowCountSource::PrefillTokens, RowCountSource::Tokens);
        dsl::when(&has_decode, || {
            // One contiguous memcpy in the engine, not a kernel.
            let copy = repacked(RowCountSource::DecodeRequests, self.latent_query_bytes());
            dsa::launch("dsa.shard_q.decode_output_copy", OpMath::CopyRows, OperandNames { reads: &["input"], writes: &["output"] }, &[decode_latents], vec![],
                &[decode_rows(latents, "dsa.shard_q.decode_output")], copy);
        });
        dsa::batched_gemm("dsa.v_up", latents, self.v_up)
    }

    /// Sparse MLA: absorb q into the latent, quantize to fp8, attend to the selected tokens. query_nope's rows decide which rows run.
    /// Returns [rows, heads·latent], before v up.
    fn sparse_latents(&self, query_nope: Tensor, token_indices: Tensor, decode_page_table: Option<Tensor>) -> Tensor {
        let attention = dsa::kpool_sparse_mla("dsa.sparse_mla", self.quantized_latent_query(query_nope), token_indices, decode_page_table, self.mla_cache, ACTIVATION_DTYPE, &self.sparse_attention);
        self.layout_copy("dsa.output_copy", attention, self.latent_query_bytes() * OUTPUT_COPY_EFFECTIVE_NUM / OUTPUT_COPY_EFFECTIVE_DEN)
    }

    /// Absorbs q into the latent and quantizes it to fp8: [rows, heads·latent].
    fn quantized_latent_query(&self, query_nope: Tensor) -> Tensor {
        if self.path.absorb_quantizes {
            dsa_fused::batched_gemm_static_fp8_quant("dsa.q_absorb_fp8", query_nope, self.q_absorb, LATENT_FP8_SCALE)
        } else {
            op::static_fp8_quant("dsa.q_fp8_quant", &[self.absorb_query(query_nope)], Some(LATENT_FP8_SCALE))
        }
    }

    /// Bytes of one [heads, latent] bf16 row.
    fn latent_query_bytes(&self) -> u32 {
        self.heads.get() * self.kv_lora_rank.get() * ACTIVATION_DTYPE.size_bytes()
    }

    /// [`ShortPrefillAttention::AttendAll`]: if the condition fails, the whole batch uses sparse MLA; if it holds, the prefill rows run
    /// dense attention first and the decode rows sparse MLA after it, both writing into one output (decode rows first).
    fn attend_all_when_short(&self, query_nope: Tensor, latent_kv: Tensor, token_indices: Tensor, decode_page_table: Option<Tensor>) -> Tensor {
        let short = BatchPredicate::prefill_contexts_at_most(self.indexer.index_topk);
        let sparse_values = dsl::when(&short.negated(), || dsa::batched_gemm("dsa.v_up", self.sparse_latents(query_nope, token_indices, decode_page_table), self.v_up));
        let values = dsl::when(&short, || {
            let values = dsl::uninitialized_activation("dsa.short_prefill.values", sparse_values.shape(), sparse_values.dtype(), false);
            let prefill_rows = |tensor: Tensor, name: &str| dsl::view_rows_after(tensor, RowCountSource::DecodeRows, RowCountSource::PrefillTokens, name);
            self.dense_prefill_attention(prefill_rows(query_nope, "dsa.short_prefill.query"), prefill_rows(latent_kv, "dsa.short_prefill.latent_kv"),
                prefill_rows(values, "dsa.short_prefill.prefill_values"));
            dsl::when(&BatchPredicate::row_count_at_most(RowCountSource::DecodeRequests, 0).negated(), || {
                let decode_rows = |tensor: Tensor, name: &str| dsl::view_leading_rows(tensor, RowCountSource::DecodeRequests, name);
                let latents = self.sparse_latents(decode_rows(query_nope, "dsa.short_prefill.decode_query"), token_indices, decode_page_table);
                dsa::batched_gemm_into("dsa.v_up", latents, self.v_up, decode_rows(values, "dsa.short_prefill.decode_values"));
            });
            values
        });
        dsl::select(&short, values, sparse_values, "dsa.values")
    }

    /// Causal attention among the iteration's new tokens; continued requests also attend to the cached prefix, merged by logsumexp. Writes
    /// into output.
    fn dense_prefill_attention(&self, query: Tensor, latent_kv: Tensor, output: Tensor) {
        let (kv_b_proj, heads) = self.dense.as_ref().expect("AttendAll 声明了 kv_b_proj");
        let new_keys_and_values = op::gemm("dsa.short_prefill.kv_b_proj", latent_kv, kv_b_proj.transposed(), GemmOutput::New);
        let continues = BatchPredicate::has_prefill_prefix();
        dsl::when(&continues.negated(), || {
            let (attention, _) = op::dense_attention("dsa.short_prefill.attention", query, new_keys_and_values, heads, DenseAttentionKeys::NewTokensCausal, false);
            let width = heads.heads.get() * heads.value_dim.get() * ACTIVATION_DTYPE.size_bytes();
            dsa::launch("dsa.short_prefill.output_copy", OpMath::CopyRows, OperandNames { reads: &["input"], writes: &["output"] }, &[attention], vec![], &[output],
                launch_cost(RowwiseOpRowCount::PrefillTokens, width, width));
        });
        dsl::when(&continues, || {
            let suffix = op::dense_attention("dsa.short_prefill.new_tokens_attention", query, new_keys_and_values, heads, DenseAttentionKeys::NewTokensCausal, true);
            let prefix_latents = op::gather_latent_cache("dsa.short_prefill.prefix_gather", self.mla_cache, CACHE_BLOCK_SIZE, LATENT_FP8_SCALE, ACTIVATION_DTYPE);
            let prefix_keys_and_values = op::gemm("dsa.short_prefill.prefix_kv_b_proj", prefix_latents, kv_b_proj.transposed(), GemmOutput::New);
            let prefix = op::dense_attention("dsa.short_prefill.prefix_attention", query, prefix_keys_and_values, heads, DenseAttentionKeys::CachedPrefix, true);
            let with_lse = |(output, lse): (Tensor, Option<Tensor>)| (output, lse.expect("要了 logsumexp"));
            op::merge_attention_states("dsa.short_prefill.merge", with_lse(prefix), with_lse(suffix), heads, output);
        });
    }

    /// Writes the pools that prefill rows complete into pool_cache, and each request's last few tokens into tail_cache.
    fn store_prefill_pools(&self, index_key: Tensor, gate_score: Tensor) {
        let (index_dim, tokens_per_pool) = (self.index_head_dim.get(), self.indexer.tokens_per_pool);
        let prefill = RowwiseOpRowCount::PrefillTokens;
        let helper = |name: &str, formula: &'static str, cost: RowwiseOpCost| dsa::helper_launch(&format!("dsa.prefill_glue.{name}"), formula, cost);
        helper("row_arange", "row = arange(prefill 行数)，int64", launch_cost(prefill, 0, 8));
        helper("pool_mask_compares", "两次比较：completes = pool_slot >= 0；inside = row >= tokens_per_pool - 1。pool_slot 是这一行结束的那个池在 pool_cache 里的格子，不结束一池的行是 -1",
            RowwiseOpCost { launch_count: 2, ..launch_cost(prefill, 8, 1) });
        // Each row reads 2 bytes and writes 1: priced with four rows as one.
        helper("pool_mask_and", "write_mask = completes & inside（bool，每行 1 字节；计价把 4 行合成一行）", launch_cost(RowwiseOpRowCount::PrefillTokensDividedBy(4), 8, 4));
        helper("pool_offsets_arange", "offset = arange(tokens_per_pool)，int64", launch_cost(RowwiseOpRowCount::FixedWithPrefill(tokens_per_pool), 0, 8));
        helper("pool_first_row", "两次：first = row - (tokens_per_pool - 1)；first = clamp_min(first, 0)", RowwiseOpCost { launch_count: 2, ..launch_cost(prefill, 8, 8) });
        // The broadcast operand counts at its broadcast size.
        helper("pool_rows", "members = first[:, None] + offset[None, :]，[prefill 行数, tokens_per_pool] int64：gather_pools 的下标", launch_cost(prefill, 8 * tokens_per_pool, 8 * tokens_per_pool));

        // One gather for the key and one for gate_score.
        let pools = dsa::gather_pools("dsa.indexer.prefill_gather", index_key, gate_score, &self.indexer,
            RowwiseOpCost { launch_count: PREFILL_GATHER_LAUNCHES, ..launch_cost(prefill, tokens_per_pool * 2 * index_dim, tokens_per_pool * 2 * index_dim) });
        dsa::write_pools("dsa.indexer.kpool_prefill_write", pools, &self.index_pools, &self.indexer, launch_cost(prefill, 9 + 4 * index_dim, (index_dim + 4) / tokens_per_pool));
        dsa::seed_pool_tail("dsa.indexer.kpool_tail_seed", index_key, gate_score, &self.index_pools, &self.indexer, launch_cost(prefill, 8, 4));
    }

    /// Prefill rows: score, top-k, expand, write into the buffer; if no context exceeds index_topk, write causal indices without scoring.
    fn select_prefill(&self, query: Tensor, weights: Tensor, token_indices: Tensor) {
        let short = RowwiseOpRowCount::CausalPrefillTokens { index_topk: self.indexer.index_topk };
        let pool_keys = self.gather_prefill_pool_keys();
        self.score_and_expand_prefill(query, weights, pool_keys, token_indices, &self.indexer);

        dsa::helper_launch("dsa.prefill_glue.short_positions_to_int32", "position.to(int32)，全部 prefill 行", launch_cost(short, 8, 4));
        dsa::write_causal_indices("dsa.prefill_glue.short_causal_fill", token_indices, RowGroup::Prefill, causal_fill_cost(short));
    }

    /// [`Self::select_prefill`] in a ShardQ iteration: first take the query, per-head weights and positions of "all decode rows + this
    /// rank's prefill rows", then score only those prefill rows. The keys are still all the requests' pools. token_indices has only the
    /// taken rows.
    fn select_shared_prefill(&self, query: Tensor, weights: Tensor, token_indices: Tensor) {
        let rows = RowwiseOpRowCount::Repacked { rows: DECODE_AND_SHARED_ROWS, row_bytes: 1, priced_row_bytes: 1 };
        let (index_heads, index_dim) = (self.index_heads.get(), self.index_head_dim.get());
        dsa::helper_launch("dsa.shard_q.row_ids_to_int64", "row_ids.to(int64)，row_ids 是要取的行号（int32）。三次：下面每次按行取数之前各一次",
            RowwiseOpCost { launch_count: 3, ..launch_cost(RowwiseOpRowCount::Repacked { rows: DECODE_AND_SHARED_ROWS, row_bytes: 4, priced_row_bytes: INT64_CAST_PRICED_ROW_BYTES }, INT64_CAST_PRICED_ROW_BYTES, 2 * INT64_CAST_PRICED_ROW_BYTES) });
        let take = |name: &str, input: Tensor, cost: RowwiseOpCost| {
            let math = OpMath::SelectShardRows { rank_count: self.tensor_parallel_size, blocks_per_request: 2 * self.tensor_parallel_size };
            let mut shape = input.shape();
            shape[0] = Extent::BatchRows(DECODE_AND_SHARED_ROWS);
            let output = NewOutput { name: format!("{name}.output"), shape, dtype: input.dtype() };
            dsa::launch(name, math, OperandNames { reads: &["input"], writes: &["output"] }, &[input], vec![output], &[], cost)[0]
        };
        let query = take("dsa.shard_q.query_rows", query, launch_cost(rows, index_heads * index_dim, index_heads * index_dim));
        let weights = take("dsa.shard_q.weight_rows", weights, repacked(DECODE_AND_SHARED_ROWS, 4 * index_heads));
        dsa::helper_launch("dsa.shard_q.position_rows", "position[row_ids]，int64：下面的 position 都是取出来的这份", launch_cost(rows, 8, 8));
        let pool_keys = self.gather_prefill_pool_keys();
        let indexer = KpoolIndexer { scores_every_prefill: true, ..self.indexer.clone() };
        dsl::on_batch(PREFILL_SHARE, || self.score_and_expand_prefill(query, weights, pool_keys, token_indices, &indexer));
    }

    fn gather_prefill_pool_keys(&self) -> Tensor {
        let pool_key = self.index_head_dim.get() + 4;
        let packs = RowwiseOpRowCount::PrefillIndexerPacks(self.indexer.prefill_plan());
        dsa::gather_pool_keys("dsa.prefill_glue.pool_key_gather", &self.index_pools, &self.indexer, launch_cost(packs, pool_key, pool_key))
    }

    /// Prefill rows: score, top-k, expand, write into the buffer.
    fn score_and_expand_prefill(&self, query: Tensor, weights: Tensor, pool_keys: Tensor, token_indices: Tensor, indexer: &KpoolIndexer) {
        let chunks = RowwiseOpRowCount::PrefillIndexerChunks(indexer.prefill_plan());
        let selected_pools = indexer.index_topk / indexer.tokens_per_pool;
        dsa::helper_launch("dsa.prefill_glue.row_pool_counts", "visible = last_key - first_key：每行看得到的池数 (位置 + 1) // tokens_per_pool，int32", launch_cost(chunks, 8, 4));
        dsa::helper_launch("dsa.prefill_glue.row_starts", "zeros_like(visible)：top-k 从每行 logits 的第 0 列看起。发射在打分之后、top-k 之前", launch_cost(chunks, 0, 4));
        let pools = dsa::prefill_indexer("dsa.indexer", query, weights, pool_keys, indexer);
        let pools = dsa::pool_ids_to_int64("dsa.prefill_glue.pool_ids_to_int64", pools, RowGroup::Prefill, indexer, launch_cost(chunks, 4 * selected_pools, 8 * selected_pools));
        dsa::helper_launch("dsa.prefill_glue.positions_to_int32", "position.to(int32)，这次打分的行", launch_cost(chunks, 8, 4));
        dsa::helper_launch("dsa.prefill_glue.seq_lens_plus_one", "长度 = position + 1，int32：下面展开用", launch_cost(chunks, 4, 4));
        let expanded = dsa::expand_pools("dsa.indexer.prefill_expand_pools", pools, RowGroup::Prefill, indexer, self.expand_cost(chunks));
        dsa::write_token_indices("dsa.prefill_glue.topk_buffer_copy", expanded, token_indices, RowGroup::Prefill, self.buffer_copy_cost(chunks));
    }

    /// Decode rows: write the key into tail_cache (a full pool is compressed), then score, top-k, expand and write into the buffer; if no
    /// context in the batch exceeds index_topk and no full CUDA graph is replayed, write causal indices directly. A fused page table is
    /// returned instead of the buffer write.
    fn select_decode(&self, index_key: Tensor, gate_score: Tensor, query: Tensor, weights: Tensor, token_indices: Tensor) -> Option<Tensor> {
        let (indexer, decode) = (&self.indexer, RowwiseOpRowCount::DecodeRows);
        let selected = RowwiseOpRowCount::IndexedDecodeRows { index_topk: indexer.index_topk };
        let short = RowwiseOpRowCount::CausalDecodeRows { index_topk: indexer.index_topk };
        let selected_pools = indexer.index_topk / indexer.tokens_per_pool;

        // With the fused projection the split launch has already written the decode rows into the indexer cache, reading int64 positions.
        let position_casts = if self.path.fused_hidden_projection { 1 } else { 2 };
        dsa::helper_launch("dsa.glue.positions_to_int32", "position.to(int32)，decode 行。两次：一次给 kpool_decode_update，一次给展开（或写因果下标）；前者融合掉时只有后一次",
            RowwiseOpCost { launch_count: position_casts, ..launch_cost(decode, 8, 4) });
        if !self.path.fused_hidden_projection {
            dsa::pooled_index_cache_update("dsa.indexer.kpool_decode_update", index_key, gate_score, &self.index_pools, indexer);
        }
        let logits = dsa::paged_mqa_logits_decode("dsa.indexer.mqa_logits_decode", query, weights, self.index_pools.pool_cache, indexer);
        let pools = dsa::persistent_topk_decode("dsa.indexer.topk_decode", logits, indexer);
        let page_table = if self.path.fused_page_table {
            Some(dsa_fused::pooled_topk_page_table("dsa.indexer.topk_page_table", pools, indexer, SELECTED_K))
        } else {
            let pools = dsa::pool_ids_to_int64("dsa.glue.pool_ids_to_int64", pools, RowGroup::Decode, indexer, launch_cost(selected, 4 * selected_pools, 8 * selected_pools));
            dsa::helper_launch("dsa.glue.seq_lens_plus_one", "长度 = position + 1，int32：下面展开用", launch_cost(selected, 4, 4));
            let expanded = dsa::expand_pools("dsa.indexer.expand_pools", pools, RowGroup::Decode, indexer, self.expand_cost(selected));
            dsa::write_token_indices("dsa.glue.topk_buffer_copy", expanded, token_indices, RowGroup::Decode, self.buffer_copy_cost(selected));
            None
        };
        dsa::write_causal_indices("dsa.glue.short_decode_causal_fill", token_indices, RowGroup::Decode, causal_fill_cost(short));
        page_table
    }

    /// Reads int64 pool ids and an int32 length, writes int32 token indices.
    fn expand_cost(&self, rows: RowwiseOpRowCount) -> RowwiseOpCost {
        launch_cost(rows, 8 * self.indexer.index_topk / self.indexer.tokens_per_pool + 4, 4 * self.indexer.expanded_width())
    }

    fn buffer_copy_cost(&self, rows: RowwiseOpRowCount) -> RowwiseOpCost {
        launch_cost(rows, 4 * self.indexer.expanded_width(), 4 * self.indexer.expanded_width())
    }

    /// hidden to the normalized q / kv latents (parts "q" and "kv"). The fused projection also returns its split parts.
    fn project_latents(&self, hidden: Tensor) -> (Tensor, Option<SplitRows>) {
        match &self.hidden_projection {
            HiddenProjection::Separate { fused_qkv_a, .. } => {
                let latent_parts = [("q", self.q_lora_rank.clone()), ("kv", self.kv_lora_rank.clone())];
                let compressed = op::gemm("dsa.fused_qkv_a", hidden, fused_qkv_a.transposed(), GemmOutput::New);
                dsl::define_parts(compressed, &latent_parts);
                // One norm for both parts.
                let normed = dsa::q_kv_rms_norm("dsa.q_kv_a_norm", compressed, Some(self.latent_norms), self.rms_eps);
                dsl::define_parts(normed, &latent_parts);
                (normed, None)
            }
            HiddenProjection::Fused { weight, columns } => {
                let packed = op::gemm_fp32_output("dsa.hidden_gemm", hidden, *weight);
                // Prefill rows: one launch splits them and another does the q / kv norm; later kernels write the caches.
                let mut prefill_rows = dsa_fused::fp32_row_split_layer_norm("dsa.hidden_row_split", packed, self.index_key_norm, columns);
                let latents = kda::prefill_rows(prefill_rows.latents, "dsa.prefill_latents");
                dsl::define_parts(latents, &[("q", self.q_lora_rank.clone()), ("kv", self.kv_lora_rank.clone())]);
                let normed = dsl::on_batch(PREFILL_BATCH, || dsl::when(&BatchPredicate::has_prefill(), || {
                    dsa::q_kv_rms_norm("dsa.q_kv_a_norm", latents, Some(self.latent_norms), self.rms_eps)
                }));
                // The next launch reads this with the whole batch's rows, of which only the prefill rows have values. Without prefill rows
                // the norm does not run and the split's output is read, but none of its rows are used.
                let normed = dsl::view_with_rows(normed, RowCountSource::Tokens, "dsa.normed_prefill_latents");
                prefill_rows.latents = dsl::select(&BatchPredicate::has_prefill(), normed, prefill_rows.latents, "dsa.prefill_latents_or_none");
                let rows = dsa_fused::fp32_split_state_update("dsa.hidden_state_writer", packed, &prefill_rows, self.latent_norms, self.rms_eps, self.index_key_norm, columns,
                    self.mla_cache, &self.index_pools, &self.indexer);
                (rows.latents, Some(rows))
            }
        }
    }

    /// With separate projections, the indexer's (normalized key, per-head weights in fp32).
    fn index_key_and_weights(&self, hidden: Tensor, wk_weights: Tensor, head_weights: Tensor) -> (Tensor, Tensor) {
        let index_dim = self.index_head_dim.get();
        let index_key_weights = op::gemm("dsa.indexer.wk_weights", hidden, wk_weights.transposed(), GemmOutput::New);
        dsl::define_parts(index_key_weights, &[("key", self.index_head_dim.clone()), ("weights", self.index_heads.clone())]);
        let width = self.hidden_width.get();
        let hidden_fp32 = dsa::cast_to_fp32("dsa.glue.hidden_fp32_cast", hidden, per_token(2 * width, 4 * width));
        let head_weights = dsa::indexer_head_weights("dsa.indexer.head_weights", hidden_fp32, head_weights);
        let index_key = dsa::index_key_layer_norm("dsa.indexer.k_norm", dsl::part(index_key_weights, "key"), self.index_key_norm,
            per_token(2 * index_dim, 2 * index_dim));
        (index_key, head_weights)
    }

    /// q latent to (MLA query, indexer query). When fused, the indexer query stays inside the whole concatenated output.
    fn project_query(&self, query_lora: Tensor) -> (Tensor, Tensor) {
        match self.query_projection {
            QueryProjection::Separate { q_b_proj, wq_b } => (
                op::gemm("dsa.q_b_proj", query_lora, q_b_proj.transposed(), GemmOutput::New),
                op::gemm("dsa.indexer.wq_b", query_lora, wq_b.transposed(), GemmOutput::New),
            ),
            QueryProjection::Fused(weight) => {
                let packed = op::gemm("dsa.q_lora_gemm", query_lora, weight.transposed(), GemmOutput::New);
                dsl::define_parts(packed, &[("query_nope", self.query_nope_width.clone()), ("index_query", self.index_heads.clone() * self.index_head_dim.clone())]);
                (dsl::part(packed, "query_nope"), packed)
            }
        }
    }

    /// Hadamard rotation and FP8 quantization of [`Self::project_query`]'s indexer query; per-head weights × the quantization scale.
    fn quantize_index_query(&self, index_query: Tensor, head_weights: Tensor) -> (Tensor, Tensor) {
        if self.path.fused_query_projection {
            return dsa_fused::hadamard_fp8_quant_weight_scale("dsa.q_lora_epilogue", index_query, head_weights, &self.indexer);
        }
        let index_heads = self.index_heads.get();
        let (quantized_query, query_scale) = op::hadamard_fp8_quant("dsa.indexer.q_fwht_quant", index_query, self.index_heads.clone(), self.index_head_dim.clone());
        let index_weights = dsa::indexer_weight_scale("dsa.indexer.weight_scale", head_weights, query_scale, &self.indexer,
            per_token(2 * 4 * index_heads, 4 * index_heads));
        (quantized_query, index_weights)
    }

    fn absorb_query(&self, query_nope: Tensor) -> Tensor {
        let query_latent = dsa::batched_gemm("dsa.q_absorb", query_nope, self.q_absorb);
        self.layout_copy("dsa.q_concat", query_latent, Q_CONCAT_EFFECTIVE_FACTOR * self.latent_query_bytes())
    }

    /// One layout copy before MLA and one after; they write zero when the deployment's kernel path does not have them.
    fn layout_copy(&self, name: &str, input: Tensor, bytes_per_row: u32) -> Tensor {
        let decode_only = dsl::tensor_info(input).row_count_source() == RowCountSource::DecodeRequests;
        let rows = if decode_only { RowwiseOpRowCount::DecodeRows } else { RowwiseOpRowCount::Tokens };
        dsa::glue(name, &[input], self.heads.clone() * self.kv_lora_rank.clone(), ACTIVATION_DTYPE,
            RowwiseOpCost { kernel_runs: self.mla_layout_copies, ..launch_cost(rows, bytes_per_row, bytes_per_row) })
    }
}

fn per_token(input_bytes_per_row: u32, output_bytes_per_row: u32) -> RowwiseOpCost {
    launch_cost(RowwiseOpRowCount::Tokens, input_bytes_per_row, output_bytes_per_row)
}

fn launch_cost(rows: RowwiseOpRowCount, input_bytes_per_row: u32, output_bytes_per_row: u32) -> RowwiseOpCost {
    RowwiseOpCost { input_bytes_per_row, output_bytes_per_row, rows, launch_count: 1, kernel_runs: true }
}

/// Copies row_bytes per row unchanged, priced in rows of [`COPY_PRICED_ROW_BYTES`].
fn repacked(rows: RowCountSource, row_bytes: u32) -> RowwiseOpCost {
    launch_cost(RowwiseOpRowCount::Repacked { rows, row_bytes, priced_row_bytes: COPY_PRICED_ROW_BYTES }, COPY_PRICED_ROW_BYTES, COPY_PRICED_ROW_BYTES)
}

/// Mean of the four launches: the copy writes 4 bytes per element; the compare reads them, writes a 1-byte mask; the −1 fill reads that,
/// writes the row.
fn causal_fill_cost(rows: RowwiseOpRowCount) -> RowwiseOpCost {
    RowwiseOpCost { launch_count: CAUSAL_FILL_LAUNCHES, ..launch_cost(rows, 5 * SELECTED_K / CAUSAL_FILL_LAUNCHES, 9 * SELECTED_K / CAUSAL_FILL_LAUNCHES) }
}

fn integer_sqrt(value: u32) -> u32 {
    let root = f64::from(value).sqrt().round() as u32;
    assert_eq!(root * root, value, "softmax scale 需要平方数的 head dim");
    root
}

/// Checks against the golden files: each slot's kind and config (values only), and each iteration's Inputs and metrics.
#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::contract::ArchGroupInput;
    use crate::unison::model::glm53_flash_config::attention_inputs;
    use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::{build_configs, resolve_configs};
    use crate::timing::expert_demand::ExpertDemand;
    use crate::timing::routing::RoutingDistribution;
    use crate::timing::{CostTree, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge};
    use crate::unison::model::arch_comparison::Evaluated;
    use crate::unison::model::golden::Golden;
    use crate::unison::batch::IterationBatch;
    use crate::unison::compile::CompiledProgram;
    use crate::timing::kernels::{
        DsaMqaLogitsPrefillSpec, DsaPagedMqaLogitsDecodeSpec, DsaPersistentTopkDecodeSpec, DsaPooledIndexCacheUpdateSpec, DsaSparseIndexRemapSpec,
        DsaSparseMlaAttentionSpec, DsaTopkPrefillSpec, ElementwiseSpec, GemmFp32OutputSpec, HadamardFp8QuantSpec, MlaCacheAppendSpec, QKvRmsNormSpec,
        SingleGemmSpec, StaticFp8QuantSpec,
    };
    use crate::timing::BackendDefaults;
    use crate::unison::dsl::program;
    use crate::worklet::Glm53DsaAttnLocalWorklet;

    fn model() -> Glm53FlashModelCfg {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash.json");
        Glm53FlashModelCfg::from_json(&path).unwrap()
    }

    fn parallel() -> Glm53FlashVllmParallel {
        Glm53FlashVllmParallel {
            tp_size: 4,
            enable_expert_parallel: true,
            max_model_len: 8192,
            gpu_name: "NVIDIA B200".into(),
            cudagraph_capture_sizes: Vec::new(),
            kernel_path: Default::default(),
        }
    }

    /// The entries the DSA sublayer needs, with the values of the GLM-5.3 deployment (`backend_defaults` in `model.rs`).
    fn backend_defaults(topk_prefill: &[&'static str]) -> BackendDefaults {
        BackendDefaults::new()
            .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear_vllm"])
            .kind::<GemmFp32OutputSpec>(&["torch_cublas"])
            .kind::<ElementwiseSpec>(&["triton"])
            .kind::<QKvRmsNormSpec>(&["vllm_triton"])
            .call("dsa.q_absorb", &["torch_mla_q_absorb_no_rope"])
            .call("dsa.v_up", &["torch_mla_v_up_unpadded"])
            .kind::<DsaPagedMqaLogitsDecodeSpec>(&["deepgemm_fp8"])
            .kind::<DsaPersistentTopkDecodeSpec>(&["vllm_cuda"])
            .kind::<DsaMqaLogitsPrefillSpec>(&["deepgemm_fp8"])
            .kind::<DsaTopkPrefillSpec>(topk_prefill)
            .kind::<DsaSparseMlaAttentionSpec>(&["flashinfer_trtllm_fp8"])
            .kind::<MlaCacheAppendSpec>(&["vllm_cuda"])
            .kind::<DsaSparseIndexRemapSpec>(&["vllm_triton"])
            .kind::<HadamardFp8QuantSpec>(&["vllm_triton"])
            .kind::<StaticFp8QuantSpec>(&["vllm_cuda"])
            .kind::<DsaPooledIndexCacheUpdateSpec>(&["vllm_fork_triton"])
    }

    #[program("forward")]
    fn forward(attention: &DsaAttentionBlock, hidden_width: u32) {
        let hidden = dsl::input_port("hidden", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::param("hidden", hidden_width))], ACTIVATION_DTYPE, false);
        let output = attention.forward(hidden);
        dsl::output_port("output", vec![output]);
    }

    fn built_dsl(bridge: &PerfApiBridge) -> CompiledProgram {
        built_dsl_with(&["vllm_cuda"], bridge)
    }

    fn built_dsl_with(topk_prefill: &[&'static str], bridge: &PerfApiBridge) -> CompiledProgram {
        let (model, parallel) = (model(), parallel());
        let recording = dsl::record(&parallel.gpu_name, || forward(&DsaAttentionBlock::with_kernel_path(0, &model, &parallel, DsaKernelPath::default()), model.hidden));
        let backends = DsaKernelPath::default().eager_torch_calls().into_iter().fold(backend_defaults(topk_prefill), |backends, call| backends.call(call, &["torch_vllm"]));
        CompiledProgram::build(&recording, "forward", "unison", crate::unison::compile::LayerFolding::AdjacentIdentical, &backends, bridge).unwrap()
    }

    fn built_original(bridge: &PerfApiBridge) -> (Glm53DsaAttnLocalWorklet, CostTree) {
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
        let resolved = resolve_configs(&build_configs(&model(), &parallel(), &demand).unwrap());
        let worklet = Glm53DsaAttnLocalWorklet::build("original.dsa".into(), resolved.dsa, bridge).unwrap();
        let mut builder = CostTreeBuilder::new();
        let root = worklet.compile(&mut builder);
        (worklet, builder.finish(root))
    }

    #[test]
    fn slots_match_original_worklet() {
        let mut golden = Golden::open("glm53_flash_tp/dsa_slots_match_original_worklet");
        let bridge = PerfApiBridge::structure_only();
        golden.original_kernels("dsa layer", &built_original(&bridge).1);
        golden.check_kernels("dsa layer", built_dsl(&bridge).tree());
        golden.finish();
    }

    fn group(prefill_chunk_pairs: Vec<(u32, u32)>, decode_kv_lens: Vec<u32>) -> ArchGroupInput {
        let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|(_, appended_tokens)| appended_tokens).sum();
        let decode_tokens = decode_kv_lens.len() as u32;
        let total_kv_len = prefill_chunk_pairs.iter().map(|(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens).sum::<u32>() + decode_kv_lens.iter().sum::<u32>();
        ArchGroupInput { batch_tokens: prefill_tokens + decode_tokens, prefill_tokens, decode_tokens, prefill_chunk_pairs, decode_kv_lens, total_kv_len }
    }

    /// (name, batch, whether the full CUDA graph is replayed).
    fn batches() -> Vec<(&'static str, ArchGroupInput, bool)> {
        let short_contexts = |count: u32| (0..count).map(|request| 300 + request * 7 % 1700).collect::<Vec<u32>>();
        vec![
            ("decode", group(vec![], (0..64).map(|request| 512 + 97 * request).collect()), false),
            ("short_prefill", group(vec![(0, 1500)], vec![]), false),
            ("prefill", group(vec![(0, 4096), (0, 3000)], vec![]), false),
            ("mixed", group(vec![(4096, 512), (0, 300)], (0..24).map(|request| 1000 + 113 * request).collect()), false),
            // Several long-context requests packed together: the logits exceed the 512 MB budget, so the indexer works in chunks.
            ("long_context", group(vec![(0, 8192), (0, 8192), (2048, 6144)], (0..8).map(|request| 7000 + 100 * request).collect()), false),
            // Requests that append one token to a prefix run as decodes.
            ("append_1", group(vec![(6000, 1), (0, 1500), (900, 1)], short_contexts(8)), false),
            // No context exceeds index_topk: eager skips the indexer; a full graph replay or a longer prefill does not.
            ("short_decode_eager", group(vec![], short_contexts(40)), false),
            ("short_decode_replay", group(vec![], short_contexts(40)), true),
            ("short_decode_short_prefill", group(vec![(0, 700)], short_contexts(40)), false),
            ("short_decode_long_prefill", group(vec![(0, 3000)], short_contexts(40)), false),
        ]
    }

    #[test]
    #[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib glm53_flash_tp::dsa -- --ignored"]
    fn metrics_match_original_worklet() {
        let mut golden = Golden::open("glm53_flash_tp/dsa_metrics_match_original_worklet");
        let bridge = PerfApiBridge::new().unwrap();
        let (original, original_tree) = built_original(&bridge);
        let unison = built_dsl(&bridge);
        for (batch_name, batch, replays_full_graph) in batches() {
            golden.original(batch_name, &Evaluated::new(original_tree.clone(), |slots, scratch, inputs| {
                slots.resize(original_tree.n_slots(), LeafMetrics::ZERO);
                let mut original_input = attention_inputs(&batch.prefill_chunk_pairs, &batch.decode_kv_lens, 1).1;
                original_input.decode_graph_replay = replays_full_graph;
                original.eval(&original_input, &mut Evaluator::with_inputs(slots, inputs));
                CostTree::aggregate(&original_tree.flatten(), slots, scratch)
            }));
            let mut iteration = IterationBatch::from_group(&batch).with_short_appends_as_decodes();
            iteration.replays_full_graph = replays_full_graph;
            golden.check(batch_name, &Evaluated::new(unison.tree().clone(), |slots, scratch, inputs| unison.eval_with_inputs(&iteration, slots, scratch, inputs)));
        }
        golden.finish();
    }

    /// The candidates of the tuned PP4 prefill engine (`presets/tuned_engine/GLM-5.3-Flash-NVFP4/b200_pp4_prefill.backends.yaml`):
    /// deep_select takes one request a launch, so the launches of one slot run on different backends.
    #[test]
    #[ignore = "needs profile.db and the Python perf_api"]
    fn each_launch_takes_its_own_backend() {
        let bridge = PerfApiBridge::new().unwrap();
        let unison = built_dsl_with(&["deep_select", "vllm_cuda"], &bridge);
        let topk = unison.tree().slots.iter().position(|slot| slot.name.ends_with("topk_prefill")).unwrap();
        let mixed_batches = [
            // The long request does not fit the logits budget with the short ones, and deep_select is the faster one on it.
            ("packed_then_single", group(vec![(0, 300), (0, 300), (262_144 - 2048, 2048)], vec![])),
        ];
        let mut slots_with_several = 0;
        for (batch_name, batch) in batches().into_iter().map(|(name, batch, _)| (name, batch)).chain(mixed_batches) {
            let iteration = IterationBatch::from_group(&batch).with_short_appends_as_decodes();
            let (mut slots, mut scratch) = (Vec::new(), Vec::new());
            unison.eval(&iteration, &mut slots, &mut scratch);
            let durations = crate::unison::trace::mixed_durations(&unison, &iteration, &bridge, |_| 0.0);
            assert!(durations.placeholder_reasons.is_empty(), "{:?}", durations.placeholder_reasons);
            for (index, (priced, listed)) in slots.iter().zip(&durations.slots).enumerate() {
                assert_eq!(priced.m.time_ms, listed.m.time_ms, "{batch_name} {}", unison.tree().slots[index].name);
            }
            let Some(launches) = unison.slot_launches(&iteration).swap_remove(topk) else { continue };
            let backends = &durations.measured_backends[topk];
            assert!(backends.iter().enumerate().all(|(launch, backend)| launches.restricted_to(launch).is_none() || backend == "vllm_cuda"));
            slots_with_several += u32::from(backends.iter().any(|backend| *backend != backends[0]));
            println!("{batch_name:26} {backends:?}");
        }
        assert!(slots_with_several > 0, "no batch mixes backends");
    }
}
