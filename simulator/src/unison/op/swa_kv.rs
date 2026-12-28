//! Cache reads and writes and index preparation for sliding-window + compressed KV: each function is one launch of one L1 kind.
//! The cache is not a DSL tensor, so ops that only write it have no output.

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

/// Zero-pads query to padded_heads heads and, in the same launch, inserts kv (norm, RoPE, MXFP8) into the sliding-window cache →
/// `q_pad_kv_rope_mxfp8_insert`. query is [rows, heads·head_dim]; when it already has padded_heads heads, only kv is inserted
/// (L1's padded_heads = 0) and query is returned as is. A launch that only writes the cache, without attention, has no query
/// (None). Returns the padded query.
pub fn q_pad_kv_rope_mxfp8_insert(name: &str, query: Option<Tensor>, kv: Tensor, heads: u32, padded_heads: u32, block_size: u32) -> Option<Tensor> {
    let kv_info = dsl::tensor_info(kv);
    let head_dim = kv_info.last_fixed_dimension().clone();
    let rows = kv_info.row_count_source();
    if let Some(query) = query {
        assert_eq!(query.last_dim().get(), heads * head_dim.get(), "{name}: query must be heads·head_dim wide");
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

/// One norm + RoPE + quantize launch: head geometry, whether to norm, the output format and destination (block_size when it
/// writes the paged cache directly, else 0).
#[derive(Clone, Debug)]
pub struct NormRopeCast {
    pub heads: u32,
    pub rope_dim: u32,
    pub norm: bool,
    pub cast_format: &'static str,
    /// L1's `output`: cache, cache_and_norm, cast_back, quantized.
    pub output: &'static str,
    pub block_size: u32,
}

/// input is [rows, heads·head_dim] bf16; it launches launched_rows rows (a row may write an entry only when it fills the
/// compression ratio; the deployment computes how many). Returns bf16 of the same width (cast_back, cache_and_norm); when it only
/// writes the cache or the quantized buffer, that output is still returned and the caller decides whether to read it.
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

/// Reads contiguous keys from the paged cache: loaded_keys keys in segments of segment_tokens, dequantized to bf16 [loaded_keys, head_dim].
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

/// Writes `rows` rows of kv to the paged cache.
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

/// Each row's sliding-window indices [rows, window_size] (int32, held as Fp32 for their 4 bytes).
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

/// Compresses the prefill rows: merges [kv, score] by weight at the compression ratio and writes back the compressor state
/// (state_size rows). Returns kv [rows, head_dim], with rows counted before compression.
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

/// Geometry of the candidate-block scheme: topk_blocks candidate blocks per row, block_size keys per block.
#[derive(Clone, Copy, Debug)]
pub struct CandidateBlocks {
    pub topk_blocks: u32,
    pub block_size: u32,
}

/// The valid length of each row's candidate blocks.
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

/// Maps the top-k indices selected among the compacted candidates back to the original key indices. topk_index is [rows, topk].
/// Prefill rows launch once per chunk_rows rows and decode rows launch together once; the times add up. The cost_log Input
/// records min(total rows, chunk_rows).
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
    /// Every prefill chunk, then all decode rows.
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

/// Concatenates the sliding-window and top-k indices into the [rows, window_size + topk] that attention reads.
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
