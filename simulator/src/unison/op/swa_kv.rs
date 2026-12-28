//! 滑窗 + 压缩 KV 的 cache 读写和索引准备：每个函数一次发射，一个 L1 kind。cache 本身不是 DSL 的张量，只写 cache 的 op 没有输出。

use crate::timing::bridge::DType;
use crate::timing::kernels::{CandidateIndexRestoreKernel, CandidateIndexRestoreKernelConfig, CandidateIndexRestoreKernelInput, CandidateIndexRestoreSpec};
use crate::timing::kernels::{QPadKvRopeMxfp8InsertKernel, QPadKvRopeMxfp8InsertKernelConfig, QPadKvRopeMxfp8InsertKernelInput, QPadKvRopeMxfp8InsertSpec, FusedNormRopeCastKernel, FusedNormRopeCastKernelConfig, FusedNormRopeCastKernelInput, FusedNormRopeCastSpec, PagedKvCacheLoadKernel, PagedKvCacheLoadKernelConfig, PagedKvCacheLoadKernelInput, PagedKvCacheLoadSpec, PagedKvCacheStoreKernel, PagedKvCacheStoreKernelConfig, PagedKvCacheStoreKernelInput, PagedKvCacheStoreSpec, ExpandSwaIndexKernel, ExpandSwaIndexKernelConfig, ExpandSwaIndexKernelInput, ExpandSwaIndexSpec, CompressStatePrefillKernel, CompressStatePrefillKernelConfig, CompressStatePrefillKernelInput, CompressStatePrefillSpec, CandidateCompactLensKernel, CandidateCompactLensKernelConfig, CandidateCompactLensKernelInput, CandidateCompactLensSpec, KvIndexCatKernel, KvIndexCatKernelConfig, KvIndexCatKernelInput, KvIndexCatSpec};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, SlotLaunches};

fn rows_shape(rows: RowCountSource, width: impl Into<Dim>) -> Vec<Extent> {
    vec![Extent::BatchRows(rows), Extent::Fixed(width.into())]
}

/// query 零填充到 padded_heads 个头，同一次发射里把 kv（norm、RoPE、MXFP8）插进滑窗 cache → `q_pad_kv_rope_mxfp8_insert`。
/// query 是 [rows, heads·head_dim]；头数已经等于 padded_heads 时只插 kv（L1 的 padded_heads = 0），原样返回 query。
/// 只写 cache、不做 attention 的一次发射没有 query（None）。返回填充后的 query。
pub fn q_pad_kv_rope_mxfp8_insert(name: &str, query: Option<Tensor>, kv: Tensor, heads: u32, padded_heads: u32, block_size: u32) -> Option<Tensor> {
    let kv_info = dsl::tensor_info(kv);
    let head_dim = kv_info.last_fixed_dimension().clone();
    let rows = kv_info.row_count_source();
    if let Some(query) = query {
        assert_eq!(query.last_dim().get(), heads * head_dim.get(), "{name}: query 宽度应为 heads·head_dim");
    }
    let description = QPadKvRopeMxfp8InsertOpDescription {
        config: QPadKvRopeMxfp8InsertKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: heads,
            padded_heads: if heads == padded_heads { 0 } else { padded_heads },
            block_size,
            input_dtype: kv_info.dtype,
            swa_cache_format: "mxfp8".to_string(),
        },
        row_count_source: rows,
    };
    let Some(padded_query) = query.filter(|_| heads != padded_heads) else {
        dsl::record_op(name, Box::new(description), vec![kv], vec![], vec![]);
        return query;
    };
    let output = NewOutput { name: format!("{name}.query"), shape: rows_shape(rows, head_dim * padded_heads), dtype: padded_query.dtype() };
    Some(dsl::record_op(name, Box::new(description), vec![padded_query, kv], vec![output], vec![])[0])
}

struct QPadKvRopeMxfp8InsertOpDescription {
    config: QPadKvRopeMxfp8InsertKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for QPadKvRopeMxfp8InsertOpDescription {
    fn fold_key(&self) -> String {
        format!("q_pad_kv_rope_mxfp8_insert {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<QPadKvRopeMxfp8InsertSpec>(call_name, config.compute_dtype())?;
        let kernel = QPadKvRopeMxfp8InsertKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltQPadKvRopeMxfp8InsertOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltQPadKvRopeMxfp8InsertOp {
    name: String,
    kernel: QPadKvRopeMxfp8InsertKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltQPadKvRopeMxfp8InsertOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, QPadKvRopeMxfp8InsertKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// 一次 norm + RoPE + 量化的发射：头的几何、要不要 norm、写什么格式、写到哪（直接写分页 cache 时给页大小，否则 0）。
#[derive(Clone, Debug)]
pub struct NormRopeCast {
    pub heads: u32,
    pub rope_dim: u32,
    pub norm: bool,
    pub cast_format: &'static str,
    /// L1 的 `output`：cache、cache_and_norm、cast_back、quantized。
    pub output: &'static str,
    pub block_size: u32,
}

/// input 是 [rows, 头数·head_dim] 的 bf16；发射 launched_rows 行（一行可能只在凑满压缩比时才写一条，部署算好写几条）。
/// 返回同宽的 bf16（cast_back、cache_and_norm）；只写 cache 或量化缓冲时也返回这块输出，读不读由调用方定。
pub fn fused_norm_rope_cast(name: &str, input: Tensor, launched_rows: RowCountSource, cast: &NormRopeCast, max_rows: u32) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let width = input_info.last_fixed_dimension().clone();
    let description = FusedNormRopeCastOpDescription {
        config: FusedNormRopeCastKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: cast.heads,
            head_dim: width.get() / cast.heads,
            rope_dim: cast.rope_dim,
            norm: cast.norm,
            cast_format: cast.cast_format.to_string(),
            output: cast.output.to_string(),
            block_size: cast.block_size,
            dtype: input_info.dtype,
            max_tokens_per_rank: max_rows,
        },
        row_count_source: launched_rows,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: rows_shape(launched_rows, width), dtype: input_info.dtype };
    dsl::record_op(name, Box::new(description), vec![input], vec![output], vec![])[0]
}

struct FusedNormRopeCastOpDescription {
    config: FusedNormRopeCastKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for FusedNormRopeCastOpDescription {
    fn fold_key(&self) -> String {
        format!("fused_norm_rope_cast {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<FusedNormRopeCastSpec>(call_name, config.compute_dtype())?;
        let kernel = FusedNormRopeCastKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltFusedNormRopeCastOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltFusedNormRopeCastOp {
    name: String,
    kernel: FusedNormRopeCastKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltFusedNormRopeCastOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, FusedNormRopeCastKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// 从分页 cache 读出连续的 key：loaded_keys 条，每段 segment_tokens 条，反量化成 [loaded_keys, head_dim] 的 bf16。
pub fn paged_kv_cache_load(name: &str, loaded_keys: RowCountSource, head_dim: Dim, block_size: u32, segment_tokens: u32, cache_format: &str, max_keys: u32) -> Tensor {
    let description = PagedKvCacheLoadOpDescription {
        config: PagedKvCacheLoadKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            block_size,
            segment_tokens,
            cache_format: cache_format.to_string(),
            max_tokens: max_keys,
        },
        row_count_source: loaded_keys,
    };
    let output = NewOutput { name: format!("{name}.keys"), shape: rows_shape(loaded_keys, head_dim), dtype: DType::Bf16 };
    dsl::record_op(name, Box::new(description), vec![], vec![output], vec![])[0]
}

struct PagedKvCacheLoadOpDescription {
    config: PagedKvCacheLoadKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for PagedKvCacheLoadOpDescription {
    fn fold_key(&self) -> String {
        format!("paged_kv_cache_load {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<PagedKvCacheLoadSpec>(call_name, config.compute_dtype())?;
        let kernel = PagedKvCacheLoadKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPagedKvCacheLoadOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltPagedKvCacheLoadOp {
    name: String,
    kernel: PagedKvCacheLoadKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltPagedKvCacheLoadOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, PagedKvCacheLoadKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// rows 行 kv 写进分页 cache。
pub fn paged_kv_cache_store(name: &str, kv: Tensor, rows: RowCountSource, block_size: u32, cache_format: &str, max_rows: u32) {
    let description = PagedKvCacheStoreOpDescription {
        config: PagedKvCacheStoreKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            block_size,
            cache_format: cache_format.to_string(),
            dtype: dsl::tensor_info(kv).dtype,
            max_tokens_per_rank: max_rows,
        },
        row_count_source: rows,
    };
    dsl::record_op(name, Box::new(description), vec![kv], vec![], vec![]);
}

struct PagedKvCacheStoreOpDescription {
    config: PagedKvCacheStoreKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for PagedKvCacheStoreOpDescription {
    fn fold_key(&self) -> String {
        format!("paged_kv_cache_store {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<PagedKvCacheStoreSpec>(call_name, config.compute_dtype())?;
        let kernel = PagedKvCacheStoreKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPagedKvCacheStoreOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltPagedKvCacheStoreOp {
    name: String,
    kernel: PagedKvCacheStoreKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltPagedKvCacheStoreOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, PagedKvCacheStoreKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// 每行的滑窗索引 [rows, window_size]（int32，借 Fp32 表示 4 字节）。
pub fn expand_swa_index(name: &str, rows: RowCountSource, window_size: u32, max_rows: u32) -> Tensor {
    let description = ExpandSwaIndexOpDescription {
        config: ExpandSwaIndexKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), window_size, max_tokens_per_rank: max_rows },
        row_count_source: rows,
    };
    let output = NewOutput { name: format!("{name}.window_index"), shape: rows_shape(rows, window_size), dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(description), vec![], vec![output], vec![])[0]
}

struct ExpandSwaIndexOpDescription {
    config: ExpandSwaIndexKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for ExpandSwaIndexOpDescription {
    fn fold_key(&self) -> String {
        format!("expand_swa_index {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<ExpandSwaIndexSpec>(call_name, config.compute_dtype())?;
        let kernel = ExpandSwaIndexKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltExpandSwaIndexOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltExpandSwaIndexOp {
    name: String,
    kernel: ExpandSwaIndexKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltExpandSwaIndexOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, ExpandSwaIndexKernelInput { num_rows: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// prefill 行的压缩：[kv, score] 按压缩比加权合并，压缩器状态（state_size 行）写回。返回压缩前行数口径的 kv [rows, head_dim]。
pub fn compress_state_prefill(name: &str, kv_score: Tensor, rows: RowCountSource, head_dim: Dim, compress_ratio: u32, state_size: u32, max_rows: u32) -> Tensor {
    let description = CompressStatePrefillOpDescription {
        config: CompressStatePrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            head_dim: head_dim.get(),
            compress_ratio,
            state_size,
            max_tokens_per_rank: max_rows,
        },
        row_count_source: rows,
    };
    let output = NewOutput { name: format!("{name}.compressed"), shape: rows_shape(rows, head_dim), dtype: DType::Bf16 };
    dsl::record_op(name, Box::new(description), vec![kv_score], vec![output], vec![])[0]
}

struct CompressStatePrefillOpDescription {
    config: CompressStatePrefillKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for CompressStatePrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("compress_state_prefill {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<CompressStatePrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = CompressStatePrefillKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltCompressStatePrefillOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltCompressStatePrefillOp {
    name: String,
    kernel: CompressStatePrefillKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltCompressStatePrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, CompressStatePrefillKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// 候选块方案的几何：每行 topk_blocks 个候选块，每块 block_size 个 key。
#[derive(Clone, Copy, Debug)]
pub struct CandidateBlocks {
    pub topk_blocks: u32,
    pub block_size: u32,
}

/// 每行候选块的有效长度。
pub fn candidate_compact_lens(name: &str, rows: RowCountSource, blocks: CandidateBlocks, max_rows: u32) -> Tensor {
    let description = CandidateCompactLensOpDescription {
        config: CandidateCompactLensKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            topk_blocks: blocks.topk_blocks,
            block_size: blocks.block_size,
            max_tokens_per_rank: max_rows,
        },
        row_count_source: rows,
    };
    let output = NewOutput { name: format!("{name}.lens"), shape: vec![Extent::BatchRows(rows)], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(description), vec![], vec![output], vec![])[0]
}

struct CandidateCompactLensOpDescription {
    config: CandidateCompactLensKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for CandidateCompactLensOpDescription {
    fn fold_key(&self) -> String {
        format!("candidate_compact_lens {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<CandidateCompactLensSpec>(call_name, config.compute_dtype())?;
        let kernel = CandidateCompactLensKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltCandidateCompactLensOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltCandidateCompactLensOp {
    name: String,
    kernel: CandidateCompactLensKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltCandidateCompactLensOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, CandidateCompactLensKernelInput { num_rows: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// 把压紧的候选里选出的 top-k 下标还原成原来的 key 下标。top_k 索引是 [rows, topk]。prefill 行每 chunk_rows 行一次发射，decode 行合成一次，
/// 时间相加；cost_log 的 Input 记 min(总行数, chunk_rows)。
pub fn candidate_index_restore(name: &str, topk_index: Tensor, prefill_rows: RowCountSource, decode_rows: RowCountSource, blocks: CandidateBlocks, chunk_rows: u32,
    max_rows: u32) -> Tensor {
    let index_info = dsl::tensor_info(topk_index);
    let description = CandidateIndexRestoreOpDescription {
        config: CandidateIndexRestoreKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            topk_tokens: index_info.last_fixed_dimension().get(),
            topk_blocks: blocks.topk_blocks,
            block_size: blocks.block_size,
            max_tokens_per_rank: max_rows.min(chunk_rows),
        },
        prefill_rows,
        decode_rows,
        chunk_rows,
    };
    let output = NewOutput { name: format!("{name}.index"), shape: index_info.shape.clone(), dtype: index_info.dtype };
    dsl::record_op(name, Box::new(description), vec![topk_index], vec![output], vec![])[0]
}

struct CandidateIndexRestoreOpDescription {
    config: CandidateIndexRestoreKernelConfig,
    prefill_rows: RowCountSource,
    decode_rows: RowCountSource,
    chunk_rows: u32,
}

impl OpDescription for CandidateIndexRestoreOpDescription {
    fn fold_key(&self) -> String {
        format!("candidate_index_restore {:?} prefill={:?} decode={:?} chunk={}", self.config, self.prefill_rows, self.decode_rows, self.chunk_rows)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<CandidateIndexRestoreSpec>(call_name, config.compute_dtype())?;
        let kernel = CandidateIndexRestoreKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltCandidateIndexRestoreOp { name, kernel, prefill_rows: self.prefill_rows, decode_rows: self.decode_rows, chunk_rows: self.chunk_rows }))
    }
}

struct BuiltCandidateIndexRestoreOp {
    name: String,
    kernel: CandidateIndexRestoreKernel,
    prefill_rows: RowCountSource,
    decode_rows: RowCountSource,
    chunk_rows: u32,
}

impl BuiltCandidateIndexRestoreOp {
    /// prefill 的每一块，然后是 decode 的全部行。
    fn launches(&self, batch: &IterationBatch) -> impl Iterator<Item = CandidateIndexRestoreKernelInput> {
        let (prefill, decode, chunk_rows) = (batch.resolve_row_count(self.prefill_rows), batch.resolve_row_count(self.decode_rows), self.chunk_rows);
        (0..prefill).step_by(chunk_rows as usize).map(move |start| chunk_rows.min(prefill - start)).chain((decode > 0).then_some(decode))
            .map(|num_rows| CandidateIndexRestoreKernelInput { num_rows })
    }
}

impl BuiltOp for BuiltCandidateIndexRestoreOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let mut metrics = LeafMetrics::ZERO;
        if active {
            self.launches(batch).for_each(|input| metrics.add_fanin(self.kernel.eval(&input)));
        }
        evaluator.push(metrics, || {
            let rows = batch.resolve_row_count(self.prefill_rows) + batch.resolve_row_count(self.decode_rows);
            CandidateIndexRestoreKernelInput { num_rows: rows.min(self.chunk_rows) }.into()
        });
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        self.launches(batch).next().is_some()
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<SlotLaunches> {
        Some(SlotLaunches { inputs: self.launches(batch).map(Into::into).collect(), repeat: 1, restricted_backends: Vec::new() })
    }
}

/// 滑窗索引和 top-k 索引拼成 attention 读的一份 [rows, window_size + topk]。
pub fn kv_index_cat(name: &str, topk_index: Tensor, rows: RowCountSource, window_size: u32, max_rows: u32) -> Tensor {
    let topk = dsl::tensor_info(topk_index).last_fixed_dimension().get();
    let description = KvIndexCatOpDescription {
        config: KvIndexCatKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), window_size, topk, max_tokens_per_rank: max_rows },
        row_count_source: rows,
    };
    let output = NewOutput { name: format!("{name}.index"), shape: rows_shape(rows, window_size + topk), dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(description), vec![topk_index], vec![output], vec![])[0]
}

struct KvIndexCatOpDescription {
    config: KvIndexCatKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for KvIndexCatOpDescription {
    fn fold_key(&self) -> String {
        format!("kv_index_cat {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<KvIndexCatSpec>(call_name, config.compute_dtype())?;
        let kernel = KvIndexCatKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltKvIndexCatOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltKvIndexCatOp {
    name: String,
    kernel: KvIndexCatKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltKvIndexCatOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, KvIndexCatKernelInput { num_rows: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}
