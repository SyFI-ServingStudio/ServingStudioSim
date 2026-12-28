//! 按块选择的稀疏 attention（K、V 共用一个缓存向量，indexer 的 key 按窗口汇聚后存成量化 cache）：
//! - 写 cache：[`shared_kv_norm_rope_write`]（只写共用 KV）或 [`shared_kv_norm_rope_write_with_index`]（同一次发射里连 index key 一起写）；
//! - index key 自己的写路径（前一种才需要）：[`index_key_compress_prefill`]、[`index_key_compress_decode`]、[`index_key_store`]；
//! - 选块：[`block_indexer_prefill`]、[`block_indexer_decode`]，跨 rank 合并候选用 [`merge_topk`]；
//! - attention：[`block_sparse_attention_decode`]、[`block_sparse_attention_prefill`]。
//!
//! cache 不是 DSL 里的张量（容量由 `KvCacheLayout` 记），所以写 cache 的 op 只读不产生输出。
//!
//! 一个 decode 请求固定跑 rows_per_request 行（投机验证被裁短时引擎照样发满行），这个数是 kernel 的参数，由模型给。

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

/// K、V 共用的缓存向量：K 是整个向量（前 rope_dim 维做 RoPE），V 是其中 value_dim 维。
#[derive(Clone, Debug)]
pub struct SharedKvGeometry {
    pub head_dim: Dim,
    pub rope_dim: u32,
    pub value_dim: Dim,
    /// cache 一页多少 token。
    pub page_tokens: u32,
}

/// 选块的 indexer：每 pool_tokens 个 token 的 key 汇成一个，每行选 selected_blocks 个 block_tokens 大的块。
#[derive(Clone, Debug)]
pub struct BlockIndexer {
    pub heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub pool_tokens: u32,
    pub block_tokens: u32,
    /// index cache 一页多少 token。
    pub page_tokens: u32,
    pub selected_blocks: u32,
    pub key_dtype: DType,
    pub max_context: u32,
}

impl BlockIndexer {
    /// 一段新行 (prefix, append) 填满多少个汇聚窗口，也就是写出多少个 key。
    pub fn completed_keys(&self, prefix: u32, append: u32) -> u32 {
        (prefix + append) / self.pool_tokens - prefix / self.pool_tokens
    }
    /// 一行选出的块号（int32，借 Fp32 表示 4 字节）。
    fn selection(&self, name: &str, rows: Extent) -> NewOutput {
        NewOutput { name: format!("{name}.blocks"), shape: vec![rows, Extent::Fixed(Dim::lit(self.selected_blocks))], dtype: DType::Fp32 }
    }
}

/// decode 请求的最后一行看到的上下文；请求的 rows_per_request 行总是有自己的位置，所以不短于它。
fn final_context(kv_len: u32, rows_per_request: u32) -> u32 {
    kv_len.max(rows_per_request)
}

// ───────────────────────── 写 cache ─────────────────────────

/// 每个 q head 和共用 KV 向量做 RMSNorm，前 rope_dim 维做 RoPE，query 输出 FP8，KV 向量以 FP8 写进分页 cache。
/// 返回 FP8 query，宽度同 query。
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

/// 分开的和共用的 KV 都用它（config 的 shared_kv 区分）。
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

/// 同 [`shared_kv_norm_rope_write`]，但 K、V 分开：query 和 key 各做按头的 norm 和 RoPE（整个头宽），key、value 以 FP8 写进分页 cache。
/// qkv 有 "query"、"key"、"value" 三段；返回 FP8 query [rows, query_heads·head_dim]。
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

/// 同 [`shared_kv_norm_rope_write`]，同一次发射里还把 index_key 汇聚、量化、写进 index cache。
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
        // 图补齐的行不属于任何请求；每个请求至少一行。
        let requests = batch.decode_request_count() + batch.prefill_chunk_pairs.len() as u32;
        let input = QkNormRopeFp8KvWritePooledIndexKernelInput { num_tokens, num_requests: requests.clamp(1, num_tokens.max(1)) };
        eval_atomic_op(&self.kernel, input, active && num_tokens > 0, evaluator);
    }
}

/// prefill 行的 index key 汇聚。L1 的汇聚 kernel 最宽只到 2:1，更宽的窗口按 2:1 计价。
/// state_tokens 是每个请求保留的窗口状态（没填满的窗口加上投机验证可能回滚的行）。没有 prefill 行时写零。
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

/// decode 行的 index key 汇聚的字节占位：每行读自己的 key 和窗口状态（fp32），写回状态。
/// 一步同样的发射 launches 次（`Scale`）。没有 decode 请求时写零。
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

/// 填满的汇聚窗口做 norm、RoPE、量化，写进 index cache。L1 只测了 MXFP4、每页 64 个 key 的写法，按它计价。
/// 投机验证被拒的行连同状态一起回滚，所以数全部行填满的窗口。没有填满的窗口时写零。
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

// ───────────────────────── 选块 ─────────────────────────

/// prefill 行选块：每个请求的行按打分缓冲的上限切块，每块每请求一次发射，一个 slot 记全部之和（Input 记第一次）。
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

/// decode 行选块：全部 decode 请求一次发射，按它们最后一行的平均上下文计价。max_requests 是这个 backend 的 profile 网格上限。
/// 没有 decode 请求时写零。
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

/// 每行从 row_len 个候选分数里取最大的 top_k 个：分片选块之后合并各 rank 的候选。row_len 随批次变（部署给），
/// candidates 是 [rows, …]；max_row_len 是 profile 网格的上限。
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

/// decode 行的稀疏 attention：全部 decode 请求一次发射，按平均上下文计价（L1 的 Input 只有一个上下文）。
/// 输出 [rows, q heads·value_dim]，dtype 同 query（epilogue 里直接量化成投影要的格式）。没有 decode 请求时写零。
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

/// prefill 行的稀疏 attention：每个请求的 chunk 一次发射，一个 slot 记全部之和（Input 记总行数和最长上下文）。
/// 输出写进 decode 那次发射的输出缓冲（同一批行的另一部分）。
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
