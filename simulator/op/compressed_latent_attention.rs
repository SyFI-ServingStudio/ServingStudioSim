//! MLA with a sliding window plus compressed KV, one launch per step, fp8_ds_mla cache (vLLM's DeepSeek-V4 path). L1:
//! - cache writes: `qnorm_rope_kv_insert` (a row per token, with q's norm and RoPE), `kv_compress_store` (a row per ratio tokens);
//! - indexer: `dsa_indexer_q_rope_quant_weight_fold`; prefill `dsa_compressed_mqa_logits_prefill` / `dsa_compressed_topk_prefill`;
//!   decode [`paged_index_logits_decode`](super::paged_index_logits_decode) / [`paged_index_topk_decode`](super::paged_index_topk_decode);
//! - attention: `compressed_sparse_mla_prefill`, `compressed_sparse_mla_decode`; `inv_rope_fp8_quant` for the output's inverse RoPE and
//!   quantize.
//!
//! A decode request's kv_len in the batch includes this step. Only complete compressed entries are visible, so entry counts round down.

use kernel::bridge::DType;
use kernel::kernels::{
    CompressedSparseMlaDecodeKernelConfig, CompressedSparseMlaDecodeKernelInput, CompressedSparseMlaDecodeSpec, CompressedSparseMlaPrefillKernelConfig,
    CompressedSparseMlaPrefillKernelInput, CompressedSparseMlaPrefillSpec, DsaCompressedMqaLogitsPrefillKernelConfig, DsaCompressedMqaLogitsPrefillSpec,
    DsaCompressedPrefillKernelInput, DsaCompressedTopkPrefillKernelConfig, DsaCompressedTopkPrefillSpec, DsaIndexerQRopeQuantWeightFoldKernelConfig,
    DsaIndexerQRopeQuantWeightFoldKernelInput, DsaIndexerQRopeQuantWeightFoldSpec, InvRopeFp8QuantKernelConfig,
    InvRopeFp8QuantKernelInput, InvRopeFp8QuantSpec, KvCompressStoreKernelConfig, KvCompressStoreKernelInput, KvCompressStoreSpec, QnormRopeKvInsertKernelConfig,
    QnormRopeKvInsertKernelInput, QnormRopeKvInsertSpec,
};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};

use crate::SingleKernelOp;

const CACHE_LAYOUT: &str = "block_segregated_data_then_scales";
/// Indices are int32, which DType lacks; Fp32 stands in for the 4 bytes.
const INDEX_DTYPE: DType = DType::Fp32;
/// The most bytes of logits one prefill scoring pass writes.
const MAX_LOGITS_BYTES: u64 = 512 * 1024 * 1024;

/// Engine limits: context length and most tokens per step (they set buffer sizes and how prefill is chunked).
#[derive(Clone, Copy, Debug)]
pub struct StepLimits {
    pub max_model_len: u32,
    pub max_num_batched_tokens: u32,
}

/// (query rows, context including the query).
fn query_context_pairs(batch: &IterationBatch) -> Vec<(u32, u32)> {
    batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| (append, prefix + append)).collect()
}

// ───────────────────────── Cache writes ─────────────────────────

/// One launch: RMSNorm and RoPE on q; RoPE and quantize kv and write it to the paged cache. query [rows, heads·head_dim], key_value [rows,
/// head_dim]. Returns the processed query. block_size is tokens per page.
pub fn qnorm_rope_kv_insert(name: &str, query: Tensor, key_value: Tensor, rope_dim: Dim, block_size: u32, epsilon: f64) -> Tensor {
    let (query_info, head_dim) = (dsl::tensor_info(query), dsl::tensor_info(key_value).last_fixed_dimension().clone());
    let num_heads = query_info.last_fixed_dimension().get() / head_dim.get();
    let description = QnormRopeKvInsert {
        config: QnormRopeKvInsertKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads,
            padded_heads: num_heads,
            head_dim,
            rope_dim,
            block_size,
            rms_eps_bits: epsilon.to_bits(),
            input_dtype: query_info.dtype,
            kv_dtype: DType::Fp8E4m3,
            cache_dtype: "fp8_ds_mla".into(),
            cache_layout: CACHE_LAYOUT.into(),
            scale_format: "ue8m0".into(),
        },
        row_count_source: query_info.row_count_source(),
    };
    dsl::record_op(name, Box::new(description), vec![query, key_value], vec![NewOutput { name: format!("{name}.query"), shape: query_info.shape, dtype: query_info.dtype }], vec![])[0]
}

#[derive(Clone, Debug)]
struct QnormRopeKvInsert {
    config: QnormRopeKvInsertKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for QnormRopeKvInsert {
    type Spec = QnormRopeKvInsertSpec;

    fn config(&self) -> &QnormRopeKvInsertKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> QnormRopeKvInsertKernelInput {
        let num_tokens = batch.resolve_row_count(self.row_count_source);
        QnormRopeKvInsertKernelInput { num_tokens, num_insert_tokens: num_tokens }
    }
}

/// What a compressed entry is stored as.
#[derive(Clone, Copy, Debug)]
pub enum CompressedEntry {
    /// The latent KV that attention reads.
    Latent,
    /// The key the indexer scores.
    IndexKey,
}

/// Merges every compress_ratio tokens' [value, score] into one weighted entry, quantized into the compressed cache; incomplete groups stay
/// in the compressor state. projected is the compressor projection's fp32 output, width a multiple of head_dim. The cache is not a DSL
/// tensor, so there is no output.
pub fn kv_compress_store(name: &str, projected: Tensor, entry: CompressedEntry, compress_ratio: u32, head_dim: Dim, rope_dim: Dim, block_size: u32) {
    let info = dsl::tensor_info(projected);
    assert_eq!(info.last_fixed_dimension().get() % head_dim.get(), 0, "{name}: projection width should be a multiple of head_dim");
    let (cache_dtype, scale_format) = match entry {
        CompressedEntry::Latent => ("fp8_ds_mla", "ue8m0"),
        CompressedEntry::IndexKey => ("fp8_indexer", "fp32_per_token"),
    };
    let description = KvCompressStore {
        config: KvCompressStoreKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            compress_ratio,
            num_kv_heads: 1,
            head_dim,
            rope_head_dim: rope_dim,
            logical_block_size: block_size,
            state_dtype: info.dtype,
            norm_dtype: DType::Bf16,
            kv_dtype: DType::Fp8E4m3,
            cache_dtype: cache_dtype.into(),
            cache_layout: CACHE_LAYOUT.into(),
            scale_format: scale_format.into(),
        },
    };
    dsl::record_op(name, Box::new(description), vec![projected], vec![], vec![]);
}

/// The input is the position and request of each row; vLLM puts decode rows first.
#[derive(Clone, Debug)]
struct KvCompressStore {
    config: KvCompressStoreKernelConfig,
}

impl SingleKernelOp for KvCompressStore {
    type Spec = KvCompressStoreSpec;

    fn config(&self) -> &KvCompressStoreKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> KvCompressStoreKernelInput {
        let decode = batch.decode_requests.iter().map(|request| (request.kv_len - request.query_len, request.query_len));
        let (mut row_positions, mut row_request_ids) = (Vec::with_capacity(batch.token_count as usize), Vec::with_capacity(batch.token_count as usize));
        for (request, (start, rows)) in decode.chain(batch.prefill_chunk_pairs.iter().copied()).enumerate() {
            row_positions.extend(start..start + rows);
            row_request_ids.extend(std::iter::repeat_n(request as u32, rows as usize));
        }
        // Pages of the compressor state: 4 tokens per page at ratio 4, 8 at ratio 128.
        let state_block = if self.config.compress_ratio == 4 { 4 } else { 8 };
        let state_block_table_width = row_positions.iter().max().map_or(1, |&position| position / state_block + 1);
        KvCompressStoreKernelInput { row_positions, row_request_ids, state_block_table_width }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        batch.decode_requests.iter().any(|request| request.query_len > 0) || batch.prefill_chunk_pairs.iter().any(|&(_, rows)| rows > 0)
    }
}

// ───────────────────────── indexer ─────────────────────────

/// Indexer over compressed KV.
#[derive(Clone, Debug)]
pub struct CompressedIndexer {
    pub heads: Dim,
    pub head_dim: Dim,
    pub rope_dim: Dim,
    pub top_k: u32,
    pub compress_ratio: u32,
    pub limits: StepLimits,
}

/// The indexer's q: RoPE and per-head fp8 quantization, its scale multiplied into the head's weight. Returns (query fp8, weights fp32).
pub fn index_query_rope_quant(name: &str, query: Tensor, weights: Tensor, indexer: &CompressedIndexer) -> (Tensor, Tensor) {
    let (query_info, weights_info) = (dsl::tensor_info(query), dsl::tensor_info(weights));
    let description = IndexerQRopeQuantWeightFold {
        config: DsaIndexerQRopeQuantWeightFoldKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: indexer.heads.clone(),
            head_dim: indexer.head_dim.clone(),
            rope_dim: indexer.rope_dim.clone(),
            max_model_len: indexer.limits.max_model_len,
            max_num_batched_tokens: indexer.limits.max_num_batched_tokens,
            positions_dtype: "int64".into(),
            q_dtype: query_info.dtype,
            rope_dtype: DType::Fp32,
            weight_dtype: weights_info.dtype,
            q_output_dtype: DType::Fp8E4m3,
            weight_output_dtype: DType::Fp32,
            rope_style: "gptj_interleaved_trailing".into(),
            quant_mode: "per_token_head_fp8_pow2_ceil_folded_weight".into(),
        },
        row_count_source: query_info.row_count_source(),
    };
    let outputs = vec![
        NewOutput { name: format!("{name}.query"), shape: query_info.shape, dtype: DType::Fp8E4m3 },
        NewOutput { name: format!("{name}.weights"), shape: weights_info.shape, dtype: DType::Fp32 },
    ];
    let outputs = dsl::record_op(name, Box::new(description), vec![query, weights], outputs, vec![]);
    (outputs[0], outputs[1])
}

#[derive(Clone, Debug)]
struct IndexerQRopeQuantWeightFold {
    config: DsaIndexerQRopeQuantWeightFoldKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for IndexerQRopeQuantWeightFold {
    type Spec = DsaIndexerQRopeQuantWeightFoldSpec;

    fn config(&self) -> &DsaIndexerQRopeQuantWeightFoldKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DsaIndexerQRopeQuantWeightFoldKernelInput {
        DsaIndexerQRopeQuantWeightFoldKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

fn logits_output(name: &str, query: Tensor, indexer: &CompressedIndexer) -> NewOutput {
    let entries = Dim::lit(indexer.limits.max_model_len / indexer.compress_ratio);
    NewOutput { name: format!("{name}.logits"), shape: vec![dsl::tensor_info(query).shape[0].clone(), Extent::Fixed(entries)], dtype: DType::Fp32 }
}

/// Scoring for prefill requests: each row against the compressed keys it can see. Does not launch without prefill.
pub fn compressed_index_logits_prefill(name: &str, query: Tensor, weights: Tensor, indexer: &CompressedIndexer) -> Tensor {
    let description = CompressedMqaLogitsPrefill {
        config: DsaCompressedMqaLogitsPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            max_model_len: indexer.limits.max_model_len,
            max_num_batched_tokens: indexer.limits.max_num_batched_tokens,
            max_logits_bytes: MAX_LOGITS_BYTES,
            compress_ratio: indexer.compress_ratio,
            num_heads: indexer.heads.clone(),
            head_dim: indexer.head_dim.clone(),
            q_dtype: query.dtype(),
            k_dtype: DType::Fp8E4m3,
            k_scale_dtype: DType::Fp32,
            weight_dtype: weights.dtype(),
            output_dtype: DType::Fp32,
            clean_logits: false,
        },
    };
    dsl::record_op(name, Box::new(description), vec![query, weights], vec![logits_output(name, query, indexer)], vec![])[0]
}

/// Prefill top-k. Returns each row's entries [rows, top_k]; [`compressed_index_topk_decode`] writes the decode rows into the same tensor.
pub fn compressed_index_topk_prefill(name: &str, logits: Tensor, indexer: &CompressedIndexer) -> Tensor {
    let logits_info = dsl::tensor_info(logits);
    let description = CompressedTopkPrefill {
        config: DsaCompressedTopkPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            max_model_len: indexer.limits.max_model_len,
            max_num_batched_tokens: indexer.limits.max_num_batched_tokens,
            max_logits_bytes: MAX_LOGITS_BYTES,
            compress_ratio: indexer.compress_ratio,
            top_k: indexer.top_k,
            logits_dtype: logits_info.dtype,
            index_dtype: "int32".into(),
        },
    };
    let output = NewOutput { name: format!("{name}.indices"), shape: vec![logits_info.shape[0].clone(), Extent::Fixed(Dim::lit(indexer.top_k))], dtype: INDEX_DTYPE };
    dsl::record_op(name, Box::new(description), vec![logits], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct CompressedMqaLogitsPrefill {
    config: DsaCompressedMqaLogitsPrefillKernelConfig,
}

impl SingleKernelOp for CompressedMqaLogitsPrefill {
    type Spec = DsaCompressedMqaLogitsPrefillSpec;

    fn config(&self) -> &DsaCompressedMqaLogitsPrefillKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DsaCompressedPrefillKernelInput {
        DsaCompressedPrefillKernelInput { query_context_pairs: query_context_pairs(batch) }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        !batch.is_pure_decode()
    }
}

#[derive(Clone, Debug)]
struct CompressedTopkPrefill {
    config: DsaCompressedTopkPrefillKernelConfig,
}

impl SingleKernelOp for CompressedTopkPrefill {
    type Spec = DsaCompressedTopkPrefillSpec;

    fn config(&self) -> &DsaCompressedTopkPrefillKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DsaCompressedPrefillKernelInput {
        DsaCompressedPrefillKernelInput { query_context_pairs: query_context_pairs(batch) }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        !batch.is_pure_decode()
    }
}

// ───────────────────────── attention ─────────────────────────

/// Each row sees the tokens in the sliding window plus compressed KV entries: the indexer's top-k when there is one, otherwise all.
#[derive(Clone, Debug)]
pub struct WindowedLatentAttention {
    pub head_dim: Dim,
    pub window_size: u32,
    /// 1: no compressed KV.
    pub compress_ratio: u32,
    /// The most compressed entries per row in the prefill kernel.
    pub selected_entries: u32,
    pub limits: StepLimits,
}

impl WindowedLatentAttention {
    fn heads(&self, query: Tensor) -> Dim {
        query.last_dim() / self.head_dim.clone()
    }
}

/// Prefill requests, one launch (the kernel groups them by prefill_chunk_size requests). query [rows, heads·head_dim], output the same
/// shape; [`windowed_latent_attention_decode`] writes the decode rows into the same output. Does not launch without prefill.
pub fn windowed_latent_attention_prefill(name: &str, query: Tensor, indices: Option<Tensor>, attention: &WindowedLatentAttention, prefill_chunk_size: u32) -> Tensor {
    let query_info = dsl::tensor_info(query);
    let description = CompressedSparseMlaPrefill {
        config: CompressedSparseMlaPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            max_model_len: attention.limits.max_model_len,
            max_num_batched_tokens: attention.limits.max_num_batched_tokens,
            prefill_chunk_size,
            compress_ratio: attention.compress_ratio,
            window_size: attention.window_size,
            selected_k: if attention.compress_ratio == 1 { 0 } else { attention.selected_entries },
            selected_index_pattern: "request_local_topk_plus_swa".into(),
            num_heads: attention.heads(query),
            num_kv_heads: Dim::lit(1),
            head_dim: attention.head_dim.clone(),
            value_dim: attention.head_dim.clone(),
            q_dtype: query_info.dtype,
            cache_dtype: DType::Bf16,
            index_dtype: "int32".into(),
            output_dtype: query_info.dtype,
            cache_layout: "request_slot_major_flat_mqa_bf16_d512".into(),
        },
    };
    let output = NewOutput { name: format!("{name}.output"), shape: query_info.shape, dtype: query_info.dtype };
    dsl::record_op(name, Box::new(description), std::iter::once(query).chain(indices).collect(), vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct CompressedSparseMlaPrefill {
    config: CompressedSparseMlaPrefillKernelConfig,
}

impl SingleKernelOp for CompressedSparseMlaPrefill {
    type Spec = CompressedSparseMlaPrefillSpec;

    fn config(&self) -> &CompressedSparseMlaPrefillKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> CompressedSparseMlaPrefillKernelInput {
        CompressedSparseMlaPrefillKernelInput { query_context_pairs: query_context_pairs(batch) }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        !batch.is_pure_decode()
    }
}

/// Decode requests, one launch, into output's decode rows. entry_capacity is the index buffer's width for compressed entries; builds_plan:
/// this launch builds its own chunk plan (otherwise it reuses this step's from an earlier same-ratio layer). Does not launch without
/// decode.
pub fn windowed_latent_attention_decode(name: &str, query: Tensor, indices: Option<Tensor>, output: Tensor, attention: &WindowedLatentAttention, entry_capacity: u32, builds_plan: bool) {
    let description = CompressedSparseMlaDecode {
        config: CompressedSparseMlaDecodeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: attention.heads(query),
            num_kv_heads: Dim::lit(1),
            head_dim: attention.head_dim.clone(),
            value_dim: attention.head_dim.clone(),
            swa_window: attention.window_size,
            extra_index_capacity: entry_capacity,
            compress_ratio: attention.compress_ratio,
            q_dtype: query.dtype(),
            cache_dtype: DType::Fp8E4m3,
            output_dtype: output.dtype(),
            planner_mode: if builds_plan { "planned" } else { "reused" }.into(),
        },
    };
    dsl::record_op(name, Box::new(description), std::iter::once(query).chain(indices).collect(), vec![], vec![output]);
}

#[derive(Clone, Debug)]
struct CompressedSparseMlaDecode {
    config: CompressedSparseMlaDecodeKernelConfig,
}

impl SingleKernelOp for CompressedSparseMlaDecode {
    type Spec = CompressedSparseMlaDecodeSpec;

    fn config(&self) -> &CompressedSparseMlaDecodeKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> CompressedSparseMlaDecodeKernelInput {
        let contexts = || batch.decode_requests.iter().map(|request| request.kv_len);
        CompressedSparseMlaDecodeKernelInput {
            swa_valid_counts: contexts().map(|context| context.min(self.config.swa_window)).collect(),
            extra_valid_counts: contexts().map(|context| (context / self.config.compress_ratio).min(self.config.extra_index_capacity)).collect(),
        }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        !batch.decode_requests.is_empty()
    }
}

/// Inverse RoPE on the attention output [rows, heads·head_dim], and fp8 quantization for the next GEMM.
pub fn inverse_rope_fp8_quant(name: &str, attention_output: Tensor, head_dim: Dim) -> Tensor {
    let info = dsl::tensor_info(attention_output);
    let description = InvRopeFp8Quant {
        config: InvRopeFp8QuantKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_heads: attention_output.last_dim() / head_dim.clone(), head_dim },
        row_count_source: info.row_count_source(),
    };
    dsl::record_op(name, Box::new(description), vec![attention_output], vec![NewOutput { name: format!("{name}.output"), shape: info.shape, dtype: DType::Fp8E4m3 }], vec![])[0]
}

#[derive(Clone, Debug)]
struct InvRopeFp8Quant {
    config: InvRopeFp8QuantKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for InvRopeFp8Quant {
    type Spec = InvRopeFp8QuantSpec;

    fn config(&self) -> &InvRopeFp8QuantKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> InvRopeFp8QuantKernelInput {
        InvRopeFp8QuantKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use language::batch::DecodeRequest;

    /// `launches` finds out without listing the rows whether there are any.
    #[test]
    fn the_compressor_launches_exactly_when_it_has_rows() {
        let config = KvCompressStoreKernelConfig {
            backends: Vec::new(),
            gpu_name: "NVIDIA B200".into(),
            compress_ratio: 4,
            num_kv_heads: 1,
            head_dim: Dim::lit(512),
            rope_head_dim: Dim::lit(64),
            logical_block_size: 16,
            state_dtype: DType::Fp32,
            norm_dtype: DType::Bf16,
            kv_dtype: DType::Fp8E4m3,
            cache_dtype: "fp8_ds_mla".into(),
            cache_layout: CACHE_LAYOUT.into(),
            scale_format: "ue8m0".into(),
        };
        let store = KvCompressStore { config };
        let decode = DecodeRequest { kv_len: 100, query_len: 0, committed_rows: 0 };
        for (decode_requests, prefill_chunk_pairs, expected) in [
            (vec![], vec![], false),
            (vec![DecodeRequest::single(100)], vec![], true),
            (vec![], vec![(0, 64)], true),
            (vec![], vec![(32, 0)], false),
            (vec![decode], vec![(32, 0), (0, 1)], true),
            (vec![decode], vec![], false),
        ] {
            let batch = IterationBatch { decode_requests, prefill_chunk_pairs, ..IterationBatch::default() };
            assert_eq!((store.launches(&batch), !store.input(&batch).row_positions.is_empty()), (expected, expected), "{batch:?}");
        }
    }
}
