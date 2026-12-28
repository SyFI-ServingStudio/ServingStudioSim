//! Sparse attention over selected blocks (K and V share one cached vector; indexer keys are pooled over windows into a quantized cache):
//! - cache writes: [`shared_kv_norm_rope_write`] (shared KV only), [`shared_kv_norm_rope_write_with_index`] (index key in the same launch);
//! - the index key's own writes (only with the former): [`index_key_compress_prefill`], [`index_key_compress_decode`], [`index_key_store`];
//! - block selection: [`block_indexer_prefill`], [`block_indexer_decode`], and [`merge_topk`] to merge candidates across ranks;
//! - attention: [`block_sparse_attention_decode`], [`block_sparse_attention_prefill`].
//!
//! The cache is not a DSL tensor (`KvCacheLayout` accounts for its capacity), so cache-writing ops only read and produce no output for it.
//!
//! A decode request always runs rows_per_request rows (full-width even when verify is shortened); the model passes this kernel parameter.

use crate::unison::op::compound::deepseek_v41_deepinfer_indexer::{chunk_plan, chunk_rows};
use crate::unison::op::compound::deepseek_v41_indexer::byte_rate_placeholder_shape;
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    CompressStatePrefillKernel, CompressStatePrefillKernelConfig, CompressStatePrefillKernelInput, CompressStatePrefillSpec, DeepSelectTopkKernel,
    DeepSelectTopkKernelConfig, DeepSelectTopkKernelInput, DeepSelectTopkSpec, ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput,
    ElementwiseSpec, FusedBlockIndexerDecodeKernel, FusedBlockIndexerDecodeKernelConfig, FusedBlockIndexerDecodeKernelInput,
    FusedBlockIndexerDecodeSpec, FusedBlockIndexerPrefillKernel, FusedBlockIndexerPrefillKernelConfig, FusedBlockIndexerPrefillKernelInput,
    FusedBlockIndexerPrefillSpec, FusedNormRopeCastKernel, FusedNormRopeCastKernelConfig, FusedNormRopeCastKernelInput, FusedNormRopeCastSpec,
    QkNormRopeFp8KvWriteKernel, QkNormRopeFp8KvWriteKernelConfig, QkNormRopeFp8KvWriteKernelInput, QkNormRopeFp8KvWritePooledIndexKernel,
    QkNormRopeFp8KvWritePooledIndexKernelConfig, QkNormRopeFp8KvWritePooledIndexKernelInput, QkNormRopeFp8KvWritePooledIndexSpec,
    QkNormRopeFp8KvWriteSpec, SparseSharedKvMqaAttentionKernel, SparseSharedKvMqaAttentionKernelConfig, SparseSharedKvMqaAttentionKernelInput,
    SparseSharedKvMqaAttentionSpec,
};
use crate::timing::LeafMetrics;
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, AttentionHeads, BuiltOp, OpDescription};

/// The cached vector shared by K and V: K is the whole vector (RoPE on the first rope_dim dimensions), V is value_dim of its dimensions.
#[derive(Clone, Debug)]
pub struct SharedKvGeometry {
    pub head_dim: Dim,
    pub rope_dim: u32,
    pub value_dim: Dim,
    /// Tokens per cache page.
    pub page_tokens: u32,
}

/// The block-selecting indexer: every pool_tokens tokens' keys pool into one; each row picks selected_blocks blocks of block_tokens.
#[derive(Clone, Debug)]
pub struct BlockIndexer {
    pub heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub pool_tokens: u32,
    pub block_tokens: u32,
    /// Tokens per index cache page.
    pub page_tokens: u32,
    pub selected_blocks: u32,
    pub key_dtype: DType,
    pub max_context: u32,
}

impl BlockIndexer {
    /// Pooling windows that new rows (prefix, append) complete, which is the number of keys written.
    pub fn completed_keys(&self, prefix: u32, append: u32) -> u32 {
        (prefix + append) / self.pool_tokens - prefix / self.pool_tokens
    }
    /// The block ids one row selects (int32, declared as Fp32 for its 4 bytes).
    fn selection(&self, name: &str, rows: Extent) -> NewOutput {
        NewOutput { name: format!("{name}.blocks"), shape: vec![rows, Extent::Fixed(Dim::lit(self.selected_blocks))], dtype: DType::Fp32 }
    }
}

/// Context seen by a decode request's last row; its rows_per_request rows always have positions of their own, so it is no shorter.
fn final_context(kv_len: u32, rows_per_request: u32) -> u32 {
    kv_len.max(rows_per_request)
}

// ───────────────────────── Cache writes ─────────────────────────

/// RMSNorm on each q head and on the shared KV vector, RoPE on the first rope_dim dimensions; the query is output as FP8 and the KV vector
/// is written to the paged cache as FP8. Returns the FP8 query, as wide as query.
pub fn shared_kv_norm_rope_write(name: &str, query: Tensor, shared_kv: Tensor, geometry: &SharedKvGeometry) -> Tensor {
    let query_info = dsl::tensor_info(query);
    let description = QkNormRopeKvWriteOpDescription {
        config: QkNormRopeFp8KvWriteKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: query_info.last_fixed_dimension().clone() / geometry.head_dim.clone(),
            num_kv_heads: Dim::lit(1),
            head_dim: geometry.head_dim.clone(),
            page_size: geometry.page_tokens,
            input_dtype: query_info.dtype,
            kv_dtype: DType::Fp8E4m3,
            rope_dim: Some(geometry.rope_dim),
            shared_kv: true,
        },
        row_count_source: query_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.query"), shape: query_info.shape.clone(), dtype: DType::Fp8E4m3 };
    dsl::record_op(name, Box::new(description), vec![query, shared_kv], vec![output], vec![])[0]
}

/// Used for both separate and shared KV (told apart by the config's shared_kv).
struct QkNormRopeKvWriteOpDescription {
    config: QkNormRopeFp8KvWriteKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for QkNormRopeKvWriteOpDescription {
    fn fold_key(&self) -> String {
        format!("qk_norm_rope_fp8_kv_write {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<QkNormRopeFp8KvWriteSpec>(call_name, config.compute_dtype())?;
        let kernel = QkNormRopeFp8KvWriteKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltQkNormRopeKvWriteOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

/// Like [`shared_kv_norm_rope_write`] but with separate K and V: per-head norm and RoPE (whole head width) on query and key, FP8 key and
/// value into the paged cache. qkv has parts "query", "key" and "value"; returns the FP8 query [rows, query_heads·head_dim].
pub fn qk_norm_rope_fp8_kv_write(name: &str, qkv: Tensor, query_norm_weight: Tensor, key_norm_weight: Tensor, heads: &AttentionHeads, page_tokens: u32) -> Tensor {
    let qkv_info = dsl::tensor_info(qkv);
    let description = QkNormRopeKvWriteOpDescription {
        config: QkNormRopeFp8KvWriteKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            page_size: page_tokens,
            input_dtype: qkv_info.dtype,
            kv_dtype: DType::Fp8E4m3,
            rope_dim: None,
            shared_kv: false,
        },
        row_count_source: qkv_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![qkv_info.shape[0].clone(), Extent::Fixed(qkv_info.part_width("query").clone())], dtype: DType::Fp8E4m3 };
    dsl::record_op(name, Box::new(description), vec![qkv, query_norm_weight, key_norm_weight], vec![output], vec![])[0]
}

struct BuiltQkNormRopeKvWriteOp {
    name: String,
    kernel: QkNormRopeFp8KvWriteKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltQkNormRopeKvWriteOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_tokens = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, QkNormRopeFp8KvWriteKernelInput { num_tokens }, active && num_tokens > 0, evaluator);
    }
}

/// Like [`shared_kv_norm_rope_write`], and the same launch also pools and quantizes index_key and writes it to the index cache.
pub fn shared_kv_norm_rope_write_with_index(name: &str, query: Tensor, shared_kv: Tensor, index_key: Tensor, geometry: &SharedKvGeometry, indexer: &BlockIndexer) -> Tensor {
    let query_info = dsl::tensor_info(query);
    let description = SharedKvIndexWriteOpDescription {
        config: QkNormRopeFp8KvWritePooledIndexKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: query_info.last_fixed_dimension().clone() / geometry.head_dim.clone(),
            head_dim: geometry.head_dim.clone(),
            rope_dim: geometry.rope_dim,
            page_size: geometry.page_tokens,
            input_dtype: query_info.dtype,
            kv_dtype: DType::Fp8E4m3,
            index_head_dim: indexer.head_dim,
            index_rope_dim: indexer.rope_dim,
            index_pool_tokens: indexer.pool_tokens,
            index_block_tokens: indexer.block_tokens,
            index_page_tokens: indexer.page_tokens,
            index_dtype: indexer.key_dtype,
        },
        row_count_source: query_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.query"), shape: query_info.shape.clone(), dtype: DType::Fp8E4m3 };
    dsl::record_op(name, Box::new(description), vec![query, shared_kv, index_key], vec![output], vec![])[0]
}

struct SharedKvIndexWriteOpDescription {
    config: QkNormRopeFp8KvWritePooledIndexKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for SharedKvIndexWriteOpDescription {
    fn fold_key(&self) -> String {
        format!("qk_norm_rope_fp8_kv_write_pooled_index {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<QkNormRopeFp8KvWritePooledIndexSpec>(call_name, config.compute_dtype())?;
        let kernel = QkNormRopeFp8KvWritePooledIndexKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSharedKvIndexWriteOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltSharedKvIndexWriteOp {
    name: String,
    kernel: QkNormRopeFp8KvWritePooledIndexKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltSharedKvIndexWriteOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_tokens = batch.resolve_row_count(self.row_count_source);
        // Rows padded for the graph belong to no request; every request has at least one row.
        let requests = batch.decode_request_count() + batch.prefill_chunk_pairs.len() as u32;
        let input = QkNormRopeFp8KvWritePooledIndexKernelInput { num_tokens, num_requests: requests.clamp(1, num_tokens.max(1)) };
        eval_atomic_op(&self.kernel, input, active && num_tokens > 0, evaluator);
    }
}

/// Pools the index keys of prefill rows. The L1 kernel goes only up to 2:1, so wider windows are priced as 2:1. state_tokens is the window
/// state kept per request (incomplete window plus rows verify may roll back). Writes zero without prefill rows.
pub fn index_key_compress_prefill(name: &str, index_key: Tensor, state_tokens: u32, max_rows: u32, indexer: &BlockIndexer) {
    const WIDEST_PROFILED_POOL: u32 = 2;
    let description = IndexKeyCompressPrefillOpDescription {
        config: CompressStatePrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            head_dim: indexer.head_dim,
            compress_ratio: indexer.pool_tokens.min(WIDEST_PROFILED_POOL),
            state_size: state_tokens,
            max_tokens_per_rank: max_rows,
        },
    };
    dsl::record_op(name, Box::new(description), vec![index_key], vec![], vec![]);
}

struct IndexKeyCompressPrefillOpDescription {
    config: CompressStatePrefillKernelConfig,
}

impl OpDescription for IndexKeyCompressPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("compress_state_prefill {:?}", self.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<CompressStatePrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = CompressStatePrefillKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltIndexKeyCompressPrefillOp { name, kernel }))
    }
}

struct BuiltIndexKeyCompressPrefillOp {
    name: String,
    kernel: CompressStatePrefillKernel,
}

impl BuiltOp for BuiltIndexKeyCompressPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_tokens = batch.prefill_token_count();
        eval_atomic_op(&self.kernel, CompressStatePrefillKernelInput { num_tokens }, active && num_tokens > 0, evaluator);
    }
}

/// Byte placeholder for pooling the index keys of decode rows: each row reads its key and the window state (fp32) and writes the state
/// back. One step launches it launches times (`Scale`). Writes zero without decode requests.
pub fn index_key_compress_decode(name: &str, index_key: Tensor, rows_per_request: u32, launches: u32, indexer: &BlockIndexer) {
    let state_bytes = 2 * indexer.head_dim * DType::Fp32.size_bytes();
    let (input_bytes, output_bytes) = byte_rate_placeholder_shape(state_bytes, state_bytes);
    let description = IndexKeyCompressDecodeOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: Dim::lit(input_bytes),
            output_bytes_per_token: Dim::lit(output_bytes),
        },
        rows_per_request,
        launches,
    };
    dsl::record_op(name, Box::new(description), vec![index_key], vec![], vec![]);
}

struct IndexKeyCompressDecodeOpDescription {
    config: ElementwiseKernelConfig,
    rows_per_request: u32,
    launches: u32,
}

impl OpDescription for IndexKeyCompressDecodeOpDescription {
    fn approximation(&self) -> Option<dsl::Approximation> {
        Some(dsl::ONLY_BYTES_KNOWN)
    }
    fn fold_key(&self) -> String {
        format!("elementwise index_key_compress_decode {:?} rows_per_request={:?} launches={:?}", self.config, self.rows_per_request, self.launches)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<ElementwiseSpec>(call_name, config.compute_dtype())?;
        let kernel = ElementwiseKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltIndexKeyCompressDecodeOp { name, kernel, rows_per_request: self.rows_per_request, launches: self.launches }))
    }
}

struct BuiltIndexKeyCompressDecodeOp {
    name: String,
    kernel: ElementwiseKernel,
    rows_per_request: u32,
    launches: u32,
}

impl BuiltOp for BuiltIndexKeyCompressDecodeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let leaf = builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config());
        CostNode::Scale { n: self.launches, child: Box::new(leaf) }
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_tokens = batch.decode_request_count() * self.rows_per_request;
        eval_atomic_op(&self.kernel, ElementwiseKernelInput { num_tokens }, active && num_tokens > 0, evaluator);
    }
}

/// Norm, RoPE and quantize completed pooling windows into the index cache, priced by the only format L1 measured: MXFP4, 64 keys per page.
/// Rows rejected by verify are rolled back with their state, so windows completed by all rows count. Writes zero when no window completes.
pub fn index_key_store(name: &str, index_key: Tensor, rows_per_request: u32, max_rows: u32, indexer: &BlockIndexer) {
    const PROFILED_PAGE_KEYS: u32 = 64;
    let description = IndexKeyStoreOpDescription {
        config: FusedNormRopeCastKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: 1,
            head_dim: indexer.head_dim,
            rope_dim: indexer.rope_dim,
            norm: true,
            cast_format: "mxfp4".to_string(),
            output: "cache".to_string(),
            block_size: PROFILED_PAGE_KEYS,
            dtype: dsl::tensor_info(index_key).dtype,
            max_tokens_per_rank: max_rows,
        },
        rows_per_request,
        indexer: indexer.clone(),
    };
    dsl::record_op(name, Box::new(description), vec![index_key], vec![], vec![]);
}

struct IndexKeyStoreOpDescription {
    config: FusedNormRopeCastKernelConfig,
    rows_per_request: u32,
    indexer: BlockIndexer,
}

impl OpDescription for IndexKeyStoreOpDescription {
    fn fold_key(&self) -> String {
        format!("fused_norm_rope_cast {:?} rows_per_request={:?} indexer={:?}", self.config, self.rows_per_request, self.indexer)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<FusedNormRopeCastSpec>(call_name, config.compute_dtype())?;
        let kernel = FusedNormRopeCastKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltIndexKeyStoreOp { name, kernel, rows_per_request: self.rows_per_request, indexer: self.indexer.clone() }))
    }
}

struct BuiltIndexKeyStoreOp {
    name: String,
    kernel: FusedNormRopeCastKernel,
    rows_per_request: u32,
    indexer: BlockIndexer,
}

impl BuiltOp for BuiltIndexKeyStoreOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let prefill: u32 = batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| self.indexer.completed_keys(prefix, append)).sum();
        let decode: u32 = batch.decode_requests.iter()
            .map(|request| self.indexer.completed_keys(final_context(request.kv_len, self.rows_per_request) - self.rows_per_request, self.rows_per_request))
            .sum();
        let num_tokens = prefill + decode;
        eval_atomic_op(&self.kernel, FusedNormRopeCastKernelInput { num_tokens }, active && num_tokens > 0, evaluator);
    }
}

// ───────────────────────── Block selection ─────────────────────────

/// Prefill block selection, chunked by the score buffer limit: one launch per chunk per request, summed in one slot (Input: the first).
pub fn block_indexer_prefill(name: &str, index_query: Tensor, indexer: &BlockIndexer) -> Tensor {
    let description = BlockIndexerPrefillOpDescription {
        config: FusedBlockIndexerPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: indexer.heads,
            head_dim: indexer.head_dim,
            compress_ratio: indexer.pool_tokens,
            block_size: indexer.block_tokens,
            page_size: indexer.page_tokens / indexer.pool_tokens,
            top_k: indexer.selected_blocks,
            dtype: indexer.key_dtype,
            max_context_len: indexer.max_context,
        },
        rows_per_launch: chunk_rows((indexer.max_context / indexer.pool_tokens).max(1)),
    };
    let output = indexer.selection(name, dsl::tensor_info(index_query).shape[0].clone());
    dsl::record_op(name, Box::new(description), vec![index_query], vec![output], vec![])[0]
}

struct BlockIndexerPrefillOpDescription {
    config: FusedBlockIndexerPrefillKernelConfig,
    rows_per_launch: u32,
}

impl OpDescription for BlockIndexerPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("fused_block_indexer_prefill {:?} rows_per_launch={:?}", self.config, self.rows_per_launch)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<FusedBlockIndexerPrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = FusedBlockIndexerPrefillKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltBlockIndexerPrefillOp { name, kernel, rows_per_launch: self.rows_per_launch }))
    }
}

struct BuiltBlockIndexerPrefillOp {
    name: String,
    kernel: FusedBlockIndexerPrefillKernel,
    rows_per_launch: u32,
}

impl BuiltOp for BuiltBlockIndexerPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let launches = || {
            let query_context_pairs: Vec<(u32, u32)> = batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| (append, prefix + append)).collect();
            chunk_plan(&query_context_pairs, self.rows_per_launch).into_iter().flatten()
                .map(|(num_queries, context_len)| FusedBlockIndexerPrefillKernelInput { num_queries, context_len })
        };
        let mut total = LeafMetrics::ZERO;
        if active {
            launches().for_each(|launch| total.add_fanin(self.kernel.eval(&launch)));
        }
        evaluator.push(total, || launches().next().unwrap_or(FusedBlockIndexerPrefillKernelInput { num_queries: 0, context_len: 0 }).into());
    }
}

/// Block selection for decode rows: one launch for all decode requests, priced at the mean context of their last rows. max_requests is the
/// limit of this backend's profile grid. Writes zero without decode requests.
pub fn block_indexer_decode(name: &str, index_query: Tensor, rows_per_request: u32, max_requests: u32, indexer: &BlockIndexer) -> Tensor {
    let description = BlockIndexerDecodeOpDescription {
        config: FusedBlockIndexerDecodeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            next_n: rows_per_request,
            num_heads: indexer.heads,
            head_dim: indexer.head_dim,
            compress_ratio: indexer.pool_tokens,
            block_size: indexer.block_tokens,
            page_size: indexer.page_tokens / indexer.pool_tokens,
            top_k: indexer.selected_blocks,
            dtype: indexer.key_dtype,
            max_context_len: indexer.max_context,
            max_batch_size: max_requests,
        },
    };
    let output = indexer.selection(name, dsl::tensor_info(index_query).shape[0].clone());
    dsl::record_op(name, Box::new(description), vec![index_query], vec![output], vec![])[0]
}

struct BlockIndexerDecodeOpDescription {
    config: FusedBlockIndexerDecodeKernelConfig,
}

impl OpDescription for BlockIndexerDecodeOpDescription {
    fn fold_key(&self) -> String {
        format!("fused_block_indexer_decode {:?}", self.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<FusedBlockIndexerDecodeSpec>(call_name, config.compute_dtype())?;
        let kernel = FusedBlockIndexerDecodeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltBlockIndexerDecodeOp { rows_per_request: self.config.next_n, name, kernel }))
    }
}

struct BuiltBlockIndexerDecodeOp {
    rows_per_request: u32,
    name: String,
    kernel: FusedBlockIndexerDecodeKernel,
}

impl BuiltOp for BuiltBlockIndexerDecodeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let batch_size = batch.decode_request_count();
        let contexts = batch.decode_requests.iter().map(|request| u64::from(final_context(request.kv_len, self.rows_per_request))).sum::<u64>();
        let context_len = if batch_size == 0 { 0 } else { contexts.div_ceil(u64::from(batch_size)) as u32 };
        eval_atomic_op(&self.kernel, FusedBlockIndexerDecodeKernelInput { batch_size, context_len }, active && batch_size > 0, evaluator);
    }
}

/// Takes the top_k largest of row_len candidate scores per row, merging the ranks' candidates after sharded block selection. row_len varies
/// by batch (set by the deployment); candidates is [rows, …]; max_row_len is the profile grid's limit.
pub fn merge_topk(name: &str, candidates: Tensor, row_len: RowCountSource, max_row_len: u32, indexer: &BlockIndexer) -> Tensor {
    let candidate_info = dsl::tensor_info(candidates);
    let description = MergeTopkOpDescription {
        config: DeepSelectTopkKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            top_k: indexer.selected_blocks,
            dtype: DType::Bf16,
            max_row_len,
        },
        row_count_source: candidate_info.row_count_source(),
        row_len,
    };
    let output = indexer.selection(name, candidate_info.shape[0].clone());
    dsl::record_op(name, Box::new(description), vec![candidates], vec![output], vec![])[0]
}

struct MergeTopkOpDescription {
    config: DeepSelectTopkKernelConfig,
    row_count_source: RowCountSource,
    row_len: RowCountSource,
}

impl OpDescription for MergeTopkOpDescription {
    fn fold_key(&self) -> String {
        format!("deep_select_topk {:?} row_count_source={:?} row_len={:?}", self.config, self.row_count_source, self.row_len)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DeepSelectTopkSpec>(call_name, config.compute_dtype())?;
        let kernel = DeepSelectTopkKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMergeTopkOp { name, kernel, row_count_source: self.row_count_source, row_len: self.row_len }))
    }
}

struct BuiltMergeTopkOp {
    name: String,
    kernel: DeepSelectTopkKernel,
    row_count_source: RowCountSource,
    row_len: RowCountSource,
}

impl BuiltOp for BuiltMergeTopkOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = DeepSelectTopkKernelInput { num_rows: batch.resolve_row_count(self.row_count_source), row_len: batch.resolve_row_count(self.row_len) };
        eval_atomic_op(&self.kernel, input, active, evaluator);
    }
}

// ───────────────────────── attention ─────────────────────────

fn sparse_attention_config(query: Tensor, rows_per_request: u32, geometry: &SharedKvGeometry, indexer: &BlockIndexer) -> (SparseSharedKvMqaAttentionKernelConfig, NewOutput) {
    let query_info = dsl::tensor_info(query);
    let query_heads = query_info.last_fixed_dimension().clone() / geometry.head_dim.clone();
    let output = NewOutput {
        name: String::new(),
        shape: vec![query_info.shape[0].clone(), Extent::Fixed(query_heads.clone() * geometry.value_dim.clone())],
        dtype: query_info.dtype,
    };
    let config = SparseSharedKvMqaAttentionKernelConfig {
        backends: Vec::new(),
        gpu_name: dsl::gpu_name(),
        num_q_heads: query_heads,
        qk_dim: geometry.head_dim.clone(),
        rope_dim: Dim::lit(geometry.rope_dim),
        v_dim: geometry.value_dim.clone(),
        block_size: indexer.block_tokens,
        top_k_blocks: indexer.selected_blocks,
        rows_per_request,
        q_dtype: query_info.dtype,
        kv_dtype: DType::Fp8E4m3,
    };
    (config, output)
}

/// Sparse attention for decode rows: one launch for all decode requests, priced at the mean context (the L1 Input has only one). Output
/// [rows, q heads·value_dim] in the query's dtype (the epilogue quantizes for the projection). Writes zero without decode requests.
pub fn block_sparse_attention_decode(name: &str, query: Tensor, blocks: Tensor, rows_per_request: u32, geometry: &SharedKvGeometry, indexer: &BlockIndexer) -> Tensor {
    let (config, output) = sparse_attention_config(query, rows_per_request, geometry, indexer);
    let output = NewOutput { name: format!("{name}.output"), ..output };
    dsl::record_op(name, Box::new(SparseAttentionDecodeOpDescription { config }), vec![query, blocks], vec![output], vec![])[0]
}

struct SparseAttentionDecodeOpDescription {
    config: SparseSharedKvMqaAttentionKernelConfig,
}

impl OpDescription for SparseAttentionDecodeOpDescription {
    fn fold_key(&self) -> String {
        format!("sparse_shared_kv_mqa_attention decode {:?}", self.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<SparseSharedKvMqaAttentionSpec>(call_name, config.compute_dtype())?;
        let kernel = SparseSharedKvMqaAttentionKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSparseAttentionDecodeOp { rows_per_request: self.config.rows_per_request, name, kernel }))
    }
}

struct BuiltSparseAttentionDecodeOp {
    rows_per_request: u32,
    name: String,
    kernel: SparseSharedKvMqaAttentionKernel,
}

impl BuiltOp for BuiltSparseAttentionDecodeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let requests = batch.decode_requests.len() as u64;
        let contexts = batch.decode_requests.iter().map(|request| u64::from(request.kv_len)).sum::<u64>();
        let input = SparseSharedKvMqaAttentionKernelInput {
            num_rows: requests as u32 * self.rows_per_request,
            context_len: if requests == 0 { 0 } else { contexts.div_ceil(requests) as u32 },
        };
        eval_atomic_op(&self.kernel, input, active && requests > 0, evaluator);
    }
}

/// Sparse attention for prefill rows: one launch per request chunk; one slot holds the sum (Input records total rows and the longest
/// context). Writes into the output buffer of the decode launch (another part of the same rows).
pub fn block_sparse_attention_prefill(name: &str, query: Tensor, blocks: Tensor, output: Tensor, geometry: &SharedKvGeometry, indexer: &BlockIndexer) {
    let (config, _) = sparse_attention_config(query, 0, geometry, indexer);
    dsl::record_op(name, Box::new(SparseAttentionPrefillOpDescription { config }), vec![query, blocks], vec![], vec![output]);
}

struct SparseAttentionPrefillOpDescription {
    config: SparseSharedKvMqaAttentionKernelConfig,
}

impl OpDescription for SparseAttentionPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("sparse_shared_kv_mqa_attention prefill {:?}", self.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<SparseSharedKvMqaAttentionSpec>(call_name, config.compute_dtype())?;
        let kernel = SparseSharedKvMqaAttentionKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSparseAttentionPrefillOp { name, kernel }))
    }
}

struct BuiltSparseAttentionPrefillOp {
    name: String,
    kernel: SparseSharedKvMqaAttentionKernel,
}

impl BuiltOp for BuiltSparseAttentionPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let mut total = LeafMetrics::ZERO;
        if active {
            for &(prefix, append) in &batch.prefill_chunk_pairs {
                total.add_fanin(self.kernel.eval(&SparseSharedKvMqaAttentionKernelInput { num_rows: append, context_len: prefix + append }));
            }
        }
        evaluator.push(total, || {
            let longest = batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| prefix + append).max().unwrap_or(0);
            SparseSharedKvMqaAttentionKernelInput { num_rows: batch.prefill_token_count(), context_len: longest }.into()
        });
    }
}
