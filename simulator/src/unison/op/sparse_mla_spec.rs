//! Sparse MLA + DSA indexer under speculative verify: one causal-tail launch per prefill request; every decode request has a
//! fixed number of verify rows.
//!
//! - cache append: indexer key → L1 `dsa_index_cache_append`, MLA latent → L1 `mla_cache_append`;
//! - prefill indexer → `dsa_mqa_logits_prefill` + `dsa_topk_prefill` (one launch each per request, summed);
//! - decode indexer → `dsa_paged_mqa_logits_decode` (next_n = verify rows) and `dsa_persistent_topk_decode`;
//! - sparse attention: prefill → `dsa_sparse_mla_prefill`, decode → `dsa_sparse_mla_attention`;
//! - ShardQ's resharding across ranks → `sparse_mla_shard_q`;
//! - selected per-request indices to cache slots → `dsa_sparse_index_remap`; gathering the paged keys before prefill scoring →
//!   `elementwise`.
//!
//! Engines are aligned with different context coordinates and cost_log forms for the same launch: the `_with` functions let the deployment
//! choose ([`LaunchLog`], [`DecodeIndexing`], [`SparseDecodeContext`]); the others use the speculative verify deployment's choice.
//!
//! The deployment decides the path (which top-k kernel, whether to use ShardQ) and each rank's prefill blocks under ShardQ; the
//! model picks the path with `dsl::when` and switches to its share of the batch with `dsl::on_batch`. The ops here only see their
//! own batch's requests, and write zero in an iteration without matching ones.

use std::sync::Arc;

use crate::unison::op::compound::vllm_prefill_chunks::{PrefillChunk, VllmPrefillBudget, build_packed_topk, eval_chunk_topk, plan_prefill_chunks};
use crate::timing::bridge::DType;
use crate::timing::kernels::dsa_sparse_mla_attention::ValidCountsPattern;
use crate::timing::slot_input::{DsaIndexerPrefillLog, DsaSparseMlaDecodeLog, DsaSparseMlaPrefillLog};
use crate::timing::kernels::{
    DsaSparseIndexRemapKernel, DsaSparseIndexRemapKernelConfig, DsaSparseIndexRemapKernelInput, DsaSparseIndexRemapSpec, ElementwiseKernel, ElementwiseKernelConfig,
    ElementwiseKernelInput, ElementwiseSpec, DsaIndexCacheAppendKernel, DsaIndexCacheAppendKernelConfig, DsaIndexCacheAppendKernelInput, DsaIndexCacheAppendSpec, MlaCacheAppendKernel, MlaCacheAppendKernelConfig, MlaCacheAppendKernelInput, MlaCacheAppendSpec, DsaMqaLogitsPrefillKernel, DsaMqaLogitsPrefillKernelConfig, DsaMqaLogitsPrefillKernelInput, DsaMqaLogitsPrefillSpec, DsaTopkPrefillKernel, DsaTopkPrefillKernelConfig, DsaTopkPrefillKernelInput, DsaTopkPrefillSpec, DsaPagedMqaLogitsDecodeKernel, DsaPagedMqaLogitsDecodeKernelConfig, DsaPagedMqaLogitsDecodeKernelInput, DsaPagedMqaLogitsDecodeSpec, DsaPersistentTopkDecodeKernel, DsaPersistentTopkDecodeKernelConfig, DsaPersistentTopkDecodeKernelInput, DsaPersistentTopkDecodeSpec, DsaSparseMlaPrefillKernel, DsaSparseMlaPrefillKernelConfig, DsaSparseMlaPrefillKernelInput, DsaSparseMlaPrefillSpec, DsaSparseMlaAttentionKernel, DsaSparseMlaAttentionKernelConfig, DsaSparseMlaAttentionKernelInput, DsaSparseMlaAttentionSpec, SparseMlaShardQKernel, SparseMlaShardQKernelConfig, SparseMlaShardQKernelInput, SparseMlaShardQSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::math::OpMath;
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames};

/// The physical layout of indexer keys in the paged cache.
#[derive(Clone, Copy, Debug)]
pub struct PagedIndexCache {
    pub block_size: u32,
    pub quant_block_size: u32,
    pub cache_dtype: DType,
    pub append_scale_format: &'static str,
    pub cache_format: &'static str,
}

/// The DSA indexer's geometry: heads, head width, tokens to select, context limit.
#[derive(Clone, Debug)]
pub struct TokenIndexer {
    pub heads: Dim,
    pub head_dim: Dim,
    pub top_k: u32,
    pub max_model_len: u32,
    pub cache: PagedIndexCache,
    /// vLLM's logits budget, which packs and slices the prefill launches. None: one launch per prefill request.
    pub prefill_budget: Option<VllmPrefillBudget>,
}

/// How decode scoring and top-k on the paged index cache launch and how they are priced.
#[derive(Clone, Copy, Debug)]
pub struct DecodeIndexing {
    /// Rows per request: 1 for plain decode, draft count + 1 for speculative verify.
    pub rows_per_request: u32,
    /// Tokens pooled into one key in the cache; a key exists only once its pool is full, so the key count rounds down.
    pub tokens_per_key: u32,
    /// Which context scoring and top-k are each priced by.
    pub logits_context: DecodeContext,
    pub topk_context: DecodeContext,
    /// Which group of L1 rows each kernel uses, and how the cache pages are placed.
    pub logits_context_mode: &'static str,
    pub topk_context_mode: &'static str,
    pub page_mapping: &'static str,
}

/// Reduces decode contexts of different lengths to one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeContext {
    /// The mean, rounded up.
    Mean,
    Longest,
}

impl DecodeContext {
    fn of(self, batch: &IterationBatch) -> u32 {
        match self {
            DecodeContext::Mean => mean_context(batch),
            DecodeContext::Longest => batch.longest_decode_context().unwrap_or(0),
        }
    }
}

/// Sparse MLA's geometry: per token, the KV is one fp8 latent (latent_dim) plus a rope key (rope_dim); each row reads selected_k tokens.
#[derive(Clone, Debug)]
pub struct SparseLatentAttention {
    pub latent_dim: Dim,
    pub rope_dim: Dim,
    pub selected_k: u32,
    pub softmax_scale_denominator: u32,
    pub max_model_len: u32,
}

/// What a slot that launches once per prefill request writes to cost_log (does not affect the price).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchLog {
    /// The shape of the first launch.
    First,
    /// Every launch's (query, key).
    All,
}

/// The cache coordinate of a sparse MLA decode launch, and what cost_log records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseDecodeContext {
    /// The sum of the requests' contexts.
    Total,
    /// One equivalent context: the mean plus the mean absolute deviation (rounded); cost_log records each request's context.
    MeanPlusDeviation,
}

const INDEX_DTYPE: &str = "int32";
const RECENT_CONTIGUOUS: &str = "recent_contiguous";
const PAGED_LATENT_ROPE_LAYOUT: &str = "hnd_paged_mqa_fp8_latent_rope";

/// The sparse attention kernel multiplies query with the cache directly, so both have the same precision, which decides the cache layout.
fn latent_cache_layout(query_dtype: DType) -> &'static str {
    match query_dtype {
        DType::Fp8E4m3 => PAGED_LATENT_ROPE_LAYOUT,
        DType::Bf16 => "token_major_mqa_bf16_latent_rope",
        other => panic!("sparse MLA has no {other:?} latent cache"),
    }
}

/// The mean of the requests' contexts plus the mean absolute deviation, rounded; 0 without decode requests.
fn mean_plus_deviation_context(batch: &IterationBatch) -> u32 {
    if batch.decode_requests.is_empty() {
        return 0;
    }
    let request_count = batch.decode_requests.len() as f64;
    let mean = decode_context_sum(batch) as f64 / request_count;
    let deviation = batch.decode_requests.iter().map(|request| (f64::from(request.kv_len) - mean).abs()).sum::<f64>() / request_count;
    (mean + deviation).round() as u32
}

/// The decode requests' mean context, rounded up; 0 without decode requests.
fn mean_context(batch: &IterationBatch) -> u32 {
    decode_context_sum(batch).div_ceil(u64::from(batch.decode_request_count().max(1))) as u32
}

/// The sum of the decode requests' context lengths.
fn decode_context_sum(batch: &IterationBatch) -> u64 {
    batch.decode_requests.iter().map(|request| u64::from(request.kv_len)).sum()
}

// ───────────────────────── cache append ─────────────────────────

/// Writes the new tokens' indexer keys [rows, index_dim] to the paged cache (the cache is not a DSL tensor, so there is no output).
pub fn dsa_index_cache_append(name: &str, index_key: Tensor, cache: PagedIndexCache) {
    let key_info = dsl::tensor_info(index_key);
    let op_description = DsaIndexCacheAppendOpDescription {
        config: DsaIndexCacheAppendKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            index_dim: key_info.last_fixed_dimension().clone(),
            block_size: cache.block_size,
            quant_block_size: cache.quant_block_size,
            input_dtype: key_info.dtype,
            cache_dtype: cache.cache_dtype,
            scale_format: cache.append_scale_format.into(),
            cache_format: cache.cache_format.into(),
        },
        row_count_source: key_info.row_count_source(),
    };
    dsl::record_op(name, Box::new(op_description), vec![index_key], vec![], vec![]);
}

struct DsaIndexCacheAppendOpDescription {
    config: DsaIndexCacheAppendKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for DsaIndexCacheAppendOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_index_cache_append {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaIndexCacheAppendSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaIndexCacheAppendKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltDsaIndexCacheAppendOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltDsaIndexCacheAppendOp {
    name: String,
    kernel: DsaIndexCacheAppendKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltDsaIndexCacheAppendOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, DsaIndexCacheAppendKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// Writes the new tokens' MLA latents [rows, kv_lora_rank] and rope keys [rows, rope_dim] to the paged cache (no output).
pub fn mla_cache_append(name: &str, latent: Tensor, rope_key: Tensor, kv_dtype: DType, block_size: u32, cache_format: &str) {
    let latent_info = dsl::tensor_info(latent);
    let op_description = MlaCacheAppendOpDescription {
        config: MlaCacheAppendKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            kv_lora_rank: latent_info.last_fixed_dimension().clone(),
            rope_dim: dsl::tensor_info(rope_key).last_fixed_dimension().clone(),
            block_size,
            input_dtype: latent_info.dtype,
            kv_dtype,
            cache_format: cache_format.into(),
        },
        row_count_source: latent_info.row_count_source(),
    };
    dsl::record_op(name, Box::new(op_description), vec![latent, rope_key], vec![], vec![]);
}

struct MlaCacheAppendOpDescription {
    config: MlaCacheAppendKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MlaCacheAppendOpDescription {
    fn fold_key(&self) -> String {
        format!("mla_cache_append {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MlaCacheAppendSpec>(call_name, config.compute_dtype())?;
        let kernel = MlaCacheAppendKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMlaCacheAppendOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMlaCacheAppendOp {
    name: String,
    kernel: MlaCacheAppendKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMlaCacheAppendOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MlaCacheAppendKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

// ───────────────────────── prefill indexer ─────────────────────────

/// The prefill indexer's launches: packed and sliced by the logits budget, or one per prefill request without one.
fn prefill_launches(batch: &IterationBatch, budget: Option<&VllmPrefillBudget>) -> Vec<PrefillChunk> {
    match budget {
        Some(budget) => plan_prefill_chunks(&batch.prefill_chunk_pairs, budget).unwrap_or_else(|reason| panic!("invalid prefill indexer batch: {reason}")),
        None => batch.prefill_chunk_pairs.iter()
            .map(|&(prefix_tokens, appended_tokens)| {
                let keys = prefix_tokens + appended_tokens;
                PrefillChunk { rows: appended_tokens, keys, gathered_keys: keys, single_request: true }
            })
            .collect(),
    }
}

/// The (query, key) of every launch.
fn prefill_launch_log(launches: &[PrefillChunk]) -> DsaIndexerPrefillLog {
    DsaIndexerPrefillLog { prefill_query_key_pairs: launches.iter().map(|launch| (launch.rows, launch.keys)).collect() }
}

/// Before prefill scoring, gathers each request's keys from scattered cache pages into contiguous storage: one launch per request
/// over its context length in rows, summed.
/// With a logits budget it runs once per request pack, before the pack's first slice.
/// Per row it reads the fp8 key, its fp32 scale and a 4-byte slot index, and writes key and scale (the cache is not a DSL tensor:
/// no inputs or outputs).
pub fn gather_prefill_index_keys(name: &str, indexer: &TokenIndexer) {
    let key_row_bytes = indexer.head_dim.clone() * indexer.cache.cache_dtype.size_bytes() + DType::Fp32.size_bytes();
    let op_description = GatherPrefillIndexKeysOpDescription {
        config: ElementwiseKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), input_bytes_per_token: key_row_bytes.clone() + 4, output_bytes_per_token: key_row_bytes },
        prefill_budget: indexer.prefill_budget,
    };
    dsl::record_op(name, Box::new(op_description), vec![], vec![], vec![]);
}

struct GatherPrefillIndexKeysOpDescription {
    config: ElementwiseKernelConfig,
    prefill_budget: Option<VllmPrefillBudget>,
}

impl OpDescription for GatherPrefillIndexKeysOpDescription {
    fn approximation(&self) -> Option<dsl::Approximation> {
        Some(dsl::ONLY_BYTES_KNOWN)
    }
    fn fold_key(&self) -> String {
        format!("elementwise one_launch_per_prefill rows=context {:?} {:?}", self.config, self.prefill_budget)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<ElementwiseSpec>(call_name, config.compute_dtype())?;
        let kernel = ElementwiseKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGatherPrefillIndexKeysOp { name, kernel, prefill_budget: self.prefill_budget }))
    }
}

struct BuiltGatherPrefillIndexKeysOp {
    name: String,
    kernel: ElementwiseKernel,
    prefill_budget: Option<VllmPrefillBudget>,
}

impl BuiltOp for BuiltGatherPrefillIndexKeysOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let mut launches = prefill_launches(batch, self.prefill_budget.as_ref());
        launches.retain(|launch| launch.gathered_keys > 0);
        let mut metrics = LeafMetrics::ZERO;
        if active {
            launches.iter().for_each(|launch| metrics.add_fanin(self.kernel.eval(&ElementwiseKernelInput { num_tokens: launch.gathered_keys })));
        }
        evaluator.push(metrics, || DsaIndexerPrefillLog { prefill_query_key_pairs: launches.iter().map(|launch| (launch.rows, launch.gathered_keys)).collect() }.into());
    }
}

/// Prefill indexer scoring: one launch per request, its appended rows against the whole context (causal tail), summed. Returns
/// logits [rows, max_model_len].
/// A logits budget ([`TokenIndexer::prefill_budget`]) packs and slices these launches and the top-k's.
pub fn causal_tail_mqa_logits(name: &str, query: Tensor, weights: Tensor, indexer: &TokenIndexer) -> Tensor {
    causal_tail_mqa_logits_with(name, query, weights, indexer, LaunchLog::First)
}

/// [`causal_tail_mqa_logits`] with the cost_log form chosen by the deployment.
pub fn causal_tail_mqa_logits_with(name: &str, query: Tensor, weights: Tensor, indexer: &TokenIndexer, log: LaunchLog) -> Tensor {
    let op_description = CausalTailLogitsPrefillOpDescription {
        config: DsaMqaLogitsPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_sequences: 1,
            num_heads: indexer.heads.clone(),
            head_dim: indexer.head_dim.clone(),
            q_dtype: dsl::tensor_info(query).dtype,
            k_dtype: indexer.cache.cache_dtype,
            k_scale_dtype: DType::Fp32,
            weight_dtype: DType::Fp32,
            output_dtype: DType::Fp32,
            span_mode: "single_causal_tail".into(),
            clean_logits: false,
            queries_per_key: None,
        },
        log,
        prefill_budget: indexer.prefill_budget,
    };
    dsl::record_op(name, Box::new(op_description), vec![query, weights], vec![logits_output(name, query, indexer, 1)], vec![])[0]
}

struct CausalTailLogitsPrefillOpDescription {
    config: DsaMqaLogitsPrefillKernelConfig,
    log: LaunchLog,
    prefill_budget: Option<VllmPrefillBudget>,
}

impl OpDescription for CausalTailLogitsPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_mqa_logits_prefill one_launch_per_prefill {:?} {:?} {:?}", self.config, self.log, self.prefill_budget)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaMqaLogitsPrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaMqaLogitsPrefillKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltCausalTailLogitsPrefillOp { name, kernel, log: self.log, prefill_budget: self.prefill_budget }))
    }
}

struct BuiltCausalTailLogitsPrefillOp {
    name: String,
    kernel: DsaMqaLogitsPrefillKernel,
    log: LaunchLog,
    prefill_budget: Option<VllmPrefillBudget>,
}

impl BuiltOp for BuiltCausalTailLogitsPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let launches = prefill_launches(batch, self.prefill_budget.as_ref());
        let input = |launch: &PrefillChunk| DsaMqaLogitsPrefillKernelInput { num_queries: launch.rows, num_keys: launch.keys };
        let mut metrics = LeafMetrics::ZERO;
        if active {
            launches.iter().for_each(|launch| metrics.add_fanin(self.kernel.eval(&input(launch))));
        }
        evaluator.push(metrics, || match self.log {
            LaunchLog::First => launches.first().map_or(DsaMqaLogitsPrefillKernelInput { num_queries: 0, num_keys: 0 }, input).into(),
            LaunchLog::All => prefill_launch_log(&launches).into(),
        });
    }
}

/// Prefill top-k: one launch per request, summed. Writes the selected token indices to these rows of the batch's index buffer,
/// indices ([rows, top_k], int32, held as Fp32 for their 4 bytes).
pub fn causal_tail_topk(name: &str, logits: Tensor, indices: Tensor, indexer: &TokenIndexer) {
    causal_tail_topk_with(name, logits, indices, indexer, LaunchLog::First)
}

/// [`causal_tail_topk`] with the cost_log form chosen by the deployment.
pub fn causal_tail_topk_with(name: &str, logits: Tensor, indices: Tensor, indexer: &TokenIndexer, log: LaunchLog) {
    assert_eq!((indices.last_dim().get(), indices.dtype()), (indexer.top_k, DType::Fp32), "{name}: the index buffer must be [rows, top_k] with 4 bytes per element");
    let op_description = CausalTailTopkPrefillOpDescription {
        config: DsaTopkPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_sequences: 1,
            top_k: indexer.top_k,
            logits_dtype: dsl::tensor_info(logits).dtype,
            index_dtype: INDEX_DTYPE.into(),
            span_mode: "single_causal_tail".into(),
            queries_per_key: None,
        },
        log,
        prefill_budget: indexer.prefill_budget,
    };
    dsl::record_op(name, Box::new(op_description), vec![logits], vec![], vec![indices]);
}

struct CausalTailTopkPrefillOpDescription {
    config: DsaTopkPrefillKernelConfig,
    log: LaunchLog,
    prefill_budget: Option<VllmPrefillBudget>,
}

impl OpDescription for CausalTailTopkPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_topk_prefill one_launch_per_prefill {:?} {:?} {:?}", self.config, self.log, self.prefill_budget)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaTopkPrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaTopkPrefillKernel::build(name.clone(), config, bridge)?;
        // Only a budget packs several requests into one launch.
        let packed_kernel = match self.prefill_budget {
            Some(_) => build_packed_topk(&kernel, &name, bridge)?,
            None => None,
        };
        Ok(Box::new(BuiltCausalTailTopkPrefillOp { name, kernel, packed_kernel, log: self.log, prefill_budget: self.prefill_budget }))
    }
}

struct BuiltCausalTailTopkPrefillOp {
    name: String,
    kernel: DsaTopkPrefillKernel,
    /// The backends that take several requests in one launch; None when all of `kernel`'s do.
    packed_kernel: Option<Arc<DsaTopkPrefillKernel>>,
    log: LaunchLog,
    prefill_budget: Option<VllmPrefillBudget>,
}

impl BuiltOp for BuiltCausalTailTopkPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let launches = prefill_launches(batch, self.prefill_budget.as_ref());
        let mut metrics = LeafMetrics::ZERO;
        if active {
            launches.iter().for_each(|launch| metrics.add_fanin(eval_chunk_topk(&self.kernel, self.packed_kernel.as_deref(), launch)));
        }
        evaluator.push(metrics, || match self.log {
            LaunchLog::First => launches.first()
                .map_or(DsaTopkPrefillKernelInput { num_queries: 0, num_keys: 0 }, |launch| DsaTopkPrefillKernelInput { num_queries: launch.rows, num_keys: launch.keys })
                .into(),
            LaunchLog::All => prefill_launch_log(&launches).into(),
        });
    }
}

/// One column per key of the longest context, each key standing for `tokens_per_key` tokens.
fn logits_output(name: &str, query: Tensor, indexer: &TokenIndexer, tokens_per_key: u32) -> NewOutput {
    let max_model_len = Dim::param("max_model_len", indexer.max_model_len);
    let keys = if tokens_per_key == 1 { max_model_len } else { max_model_len / Dim::param("tokens_per_key", tokens_per_key) };
    NewOutput { name: format!("{name}.logits"), shape: vec![dsl::tensor_info(query).shape[0].clone(), Extent::Fixed(keys)], dtype: DType::Fp32 }
}

// ───────────────────────── Decode indexer (speculative verify) ─────────────────────────

/// The decode requests' indexer scoring in one launch: rows_per_request rows (next_n) per request, contexts of different lengths
/// reduced to one by decode.logits_context. Does not launch without decode.
pub fn paged_index_logits_decode(name: &str, query: Tensor, weights: Tensor, indexer: &TokenIndexer, decode: &DecodeIndexing) -> Tensor {
    let op_description = PagedIndexLogitsDecodeOpDescription {
        config: DsaPagedMqaLogitsDecodeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            next_n: decode.rows_per_request,
            max_model_len: indexer.max_model_len.into(),
            num_heads: indexer.heads.clone(),
            head_dim: indexer.head_dim.clone(),
            block_size: indexer.cache.block_size,
            q_dtype: dsl::tensor_info(query).dtype,
            cache_dtype: indexer.cache.cache_dtype,
            scale_dtype: DType::Fp32,
            weight_dtype: DType::Fp32,
            output_dtype: DType::Fp32,
            context_mode: decode.logits_context_mode.into(),
            page_mapping: decode.page_mapping.into(),
            cache_format: indexer.cache.cache_format.into(),
            clean_logits: false,
        },
        tokens_per_key: decode.tokens_per_key,
        context: decode.logits_context,
    };
    dsl::record_op(name, Box::new(op_description), vec![query, weights], vec![logits_output(name, query, indexer, decode.tokens_per_key)], vec![])[0]
}

struct PagedIndexLogitsDecodeOpDescription {
    config: DsaPagedMqaLogitsDecodeKernelConfig,
    tokens_per_key: u32,
    context: DecodeContext,
}

impl OpDescription for PagedIndexLogitsDecodeOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_paged_mqa_logits_decode {:?} tokens_per_key={} context={:?}", self.config, self.tokens_per_key, self.context)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaPagedMqaLogitsDecodeSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaPagedMqaLogitsDecodeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPagedIndexLogitsDecodeOp { name, kernel, tokens_per_key: self.tokens_per_key, context: self.context }))
    }
}

struct BuiltPagedIndexLogitsDecodeOp {
    name: String,
    kernel: DsaPagedMqaLogitsDecodeKernel,
    tokens_per_key: u32,
    context: DecodeContext,
}

impl BuiltOp for BuiltPagedIndexLogitsDecodeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let batch_size = batch.decode_request_count();
        let context_len = self.context.of(batch) / self.tokens_per_key;
        eval_atomic_op(&self.kernel, DsaPagedMqaLogitsDecodeKernelInput { batch_size, context_len }, active && batch_size > 0, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        batch.decode_request_count() > 0
    }
}

/// The decode requests' top-k in one launch, rows_per_request rows per request. The engine switches kernels by row count and
/// graph mode; each kernel has its own call in its own `dsl::when`, and the deployment sets the backend by call name. Writes the
/// decode rows of indices, the buffer [`causal_tail_topk`] also writes.
pub fn paged_index_topk_decode(name: &str, logits: Tensor, indices: Tensor, indexer: &TokenIndexer, decode: &DecodeIndexing) {
    let op_description = PagedIndexTopkDecodeOpDescription {
        config: DsaPersistentTopkDecodeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            next_n: decode.rows_per_request,
            max_model_len: indexer.max_model_len.into(),
            top_k: indexer.top_k,
            logits_row_stride: indexer.max_model_len.into(),
            logits_dtype: dsl::tensor_info(logits).dtype,
            index_dtype: INDEX_DTYPE.into(),
            context_mode: decode.topk_context_mode.into(),
        },
        tokens_per_key: decode.tokens_per_key,
        context: decode.topk_context,
    };
    dsl::record_op(name, Box::new(op_description), vec![logits], vec![], vec![indices]);
}

struct PagedIndexTopkDecodeOpDescription {
    config: DsaPersistentTopkDecodeKernelConfig,
    tokens_per_key: u32,
    context: DecodeContext,
}

impl OpDescription for PagedIndexTopkDecodeOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_persistent_topk_decode {:?} tokens_per_key={} context={:?}", self.config, self.tokens_per_key, self.context)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaPersistentTopkDecodeSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaPersistentTopkDecodeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPagedIndexTopkDecodeOp { name, kernel, tokens_per_key: self.tokens_per_key, context: self.context }))
    }
}

struct BuiltPagedIndexTopkDecodeOp {
    name: String,
    kernel: DsaPersistentTopkDecodeKernel,
    tokens_per_key: u32,
    context: DecodeContext,
}

impl BuiltOp for BuiltPagedIndexTopkDecodeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let batch_size = batch.decode_request_count();
        let context_len = self.context.of(batch) / self.tokens_per_key;
        eval_atomic_op(&self.kernel, DsaPersistentTopkDecodeKernelInput { batch_size, context_len }, active && batch_size > 0, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        batch.decode_request_count() > 0
    }
}

// ───────────────────────── Sparse attention ─────────────────────────

/// query: [rows, heads·(latent + rope)] in fp8 or bf16. Checks the width and returns the tensor info.
fn check_query(name: &str, query: Tensor, heads: &Dim, attention: &SparseLatentAttention) -> dsl::TensorInfo {
    let query_info = dsl::tensor_info(query);
    assert_eq!(query_info.last_fixed_dimension().get(), heads.get() * (attention.latent_dim.get() + attention.rope_dim.get()),
        "{name}: query must be heads·(latent + rope) wide");
    query_info
}

/// The prefill requests' sparse MLA, one launch with every (append, context). Returns [rows, heads·latent] bf16; [`sparse_mla_spec_verify`]
/// writes the decode rows of the same output.
pub fn sparse_mla_prefill(name: &str, query: Tensor, indices: Tensor, heads: Dim, attention: &SparseLatentAttention) -> Tensor {
    let query_info = check_query(name, query, &heads, attention);
    let op_description = SparseMlaPrefillOpDescription {
        config: DsaSparseMlaPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            max_model_len: attention.max_model_len,
            num_heads: heads.clone(),
            num_kv_heads: 1u32.into(),
            selected_k: attention.selected_k,
            latent_dim: attention.latent_dim.clone(),
            rope_dim: attention.rope_dim.clone(),
            value_dim: attention.latent_dim.clone(),
            softmax_scale_denominator: attention.softmax_scale_denominator,
            q_dtype: query_info.dtype,
            cache_dtype: DType::Fp8E4m3,
            index_dtype: INDEX_DTYPE.into(),
            output_dtype: DType::Bf16,
            index_distribution: RECENT_CONTIGUOUS.into(),
            cache_layout: PAGED_LATENT_ROPE_LAYOUT.into(),
        },
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![query_info.shape[0].clone(), Extent::Fixed(heads * attention.latent_dim.clone())], dtype: DType::Bf16 };
    dsl::record_op(name, Box::new(op_description), vec![query, indices], vec![output], vec![])[0]
}

struct SparseMlaPrefillOpDescription {
    config: DsaSparseMlaPrefillKernelConfig,
}

impl OpDescription for SparseMlaPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_sparse_mla_prefill {:?}", self.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaSparseMlaPrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaSparseMlaPrefillKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSparseMlaPrefillOp { name, kernel }))
    }
}

struct BuiltSparseMlaPrefillOp {
    name: String,
    kernel: DsaSparseMlaPrefillKernel,
}

impl BuiltOp for BuiltSparseMlaPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let runs = active && !batch.prefill_chunk_pairs.is_empty();
        let input = || DsaSparseMlaPrefillKernelInput {
            query_context_pairs: batch.prefill_chunk_pairs.iter().map(|&(prefix_tokens, appended_tokens)| (appended_tokens, prefix_tokens + appended_tokens)).collect(),
        };
        let metrics = if runs { self.kernel.eval(&input()) } else { LeafMetrics::ZERO };
        evaluator.push(metrics, || input().into());
    }
}

fn sparse_attention_config(query_info: &dsl::TensorInfo, heads: Dim, attention: &SparseLatentAttention, output_dtype: DType, valid_counts_pattern: ValidCountsPattern)
    -> DsaSparseMlaAttentionKernelConfig {
    DsaSparseMlaAttentionKernelConfig {
        backends: Vec::new(),
        gpu_name: dsl::gpu_name(),
        num_heads: heads,
        num_kv_heads: 1u32.into(),
        selected_k: attention.selected_k,
        latent_dim: attention.latent_dim.clone(),
        rope_dim: attention.rope_dim.clone(),
        value_dim: attention.latent_dim.clone(),
        softmax_scale_denominator: attention.softmax_scale_denominator,
        q_dtype: query_info.dtype,
        cache_dtype: query_info.dtype,
        index_dtype: INDEX_DTYPE.into(),
        output_dtype,
        valid_counts_pattern,
        index_distribution: RECENT_CONTIGUOUS.into(),
        cache_layout: latent_cache_layout(query_info.dtype).into(),
    }
}

/// The prefill requests' sparse MLA, one launch per request (causal tail, the same kernel as decode), summed. Output as in
/// [`sparse_mla_prefill`].
pub fn sparse_mla_causal_tail_prefill(name: &str, query: Tensor, indices: Tensor, heads: Dim, attention: &SparseLatentAttention) -> Tensor {
    let query_info = check_query(name, query, &heads, attention);
    let output = NewOutput { name: format!("{name}.output"), shape: vec![query_info.shape[0].clone(), Extent::Fixed(heads.clone() * attention.latent_dim.clone())], dtype: DType::Bf16 };
    let op_description = SparseMlaCausalTailPrefillOpDescription { config: sparse_attention_config(&query_info, heads, attention, DType::Bf16, ValidCountsPattern::CausalTail) };
    dsl::record_op(name, Box::new(op_description), vec![query, indices], vec![output], vec![])[0]
}

struct SparseMlaCausalTailPrefillOpDescription {
    config: DsaSparseMlaAttentionKernelConfig,
}

impl OpDescription for SparseMlaCausalTailPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_sparse_mla_attention one_launch_per_prefill {:?}", self.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaSparseMlaAttentionSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaSparseMlaAttentionKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSparseMlaCausalTailPrefillOp { name, kernel }))
    }
}

struct BuiltSparseMlaCausalTailPrefillOp {
    name: String,
    kernel: DsaSparseMlaAttentionKernel,
}

impl BuiltOp for BuiltSparseMlaCausalTailPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let pairs = || batch.prefill_chunk_pairs.iter().map(|&(prefix_tokens, appended_tokens)| (appended_tokens, prefix_tokens + appended_tokens));
        let mut metrics = LeafMetrics::ZERO;
        if active {
            pairs().for_each(|(num_queries, num_cache_tokens)| metrics.add_fanin(self.kernel.eval(&DsaSparseMlaAttentionKernelInput { num_queries, num_cache_tokens })));
        }
        evaluator.push(metrics, || DsaSparseMlaPrefillLog { prefill_query_cache_pairs: pairs().collect() }.into());
    }
}

/// The decode requests' sparse MLA in one launch: verify_width rows per request, each with the valid token count of its own
/// position's context. Writes output.
pub fn sparse_mla_spec_verify(name: &str, query: Tensor, indices: Tensor, output: Tensor, heads: Dim, attention: &SparseLatentAttention, verify_width: u32) {
    sparse_mla_spec_verify_with(name, query, indices, output, heads, attention, verify_width, SparseDecodeContext::Total);
}

/// [`sparse_mla_spec_verify`] with the cache coordinate chosen by the deployment.
#[allow(clippy::too_many_arguments)]
pub fn sparse_mla_spec_verify_with(name: &str, query: Tensor, indices: Tensor, output: Tensor, heads: Dim, attention: &SparseLatentAttention, verify_width: u32,
    context: SparseDecodeContext) {
    let query_info = check_query(name, query, &heads, attention);
    let op_description = SparseMlaSpecVerifyOpDescription {
        config: sparse_attention_config(&query_info, heads, attention, dsl::tensor_info(output).dtype,
            ValidCountsPattern::for_decode(verify_width).unwrap_or(ValidCountsPattern::UniformFull)),
        verify_width,
        context,
    };
    dsl::record_op(name, Box::new(op_description), vec![query, indices], vec![], vec![output]);
}

struct SparseMlaSpecVerifyOpDescription {
    config: DsaSparseMlaAttentionKernelConfig,
    verify_width: u32,
    context: SparseDecodeContext,
}

impl OpDescription for SparseMlaSpecVerifyOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_sparse_mla_attention {:?} verify_width={} {:?}", self.config, self.verify_width, self.context)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaSparseMlaAttentionSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaSparseMlaAttentionKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSparseMlaSpecVerifyOp { name, kernel, verify_width: self.verify_width, context: self.context }))
    }
}

struct BuiltSparseMlaSpecVerifyOp {
    name: String,
    kernel: DsaSparseMlaAttentionKernel,
    verify_width: u32,
    context: SparseDecodeContext,
}

impl BuiltOp for BuiltSparseMlaSpecVerifyOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_cache_tokens = match self.context {
            SparseDecodeContext::Total => u32::try_from(decode_context_sum(batch)).unwrap_or(u32::MAX),
            SparseDecodeContext::MeanPlusDeviation => mean_plus_deviation_context(batch),
        };
        let input = DsaSparseMlaAttentionKernelInput { num_queries: batch.decode_request_count() * self.verify_width, num_cache_tokens };
        let metrics = if active && !batch.decode_requests.is_empty() { self.kernel.eval(&input) } else { LeafMetrics::ZERO };
        evaluator.push(metrics, || match self.context {
            SparseDecodeContext::Total => input.into(),
            SparseDecodeContext::MeanPlusDeviation => {
                DsaSparseMlaDecodeLog { context_lens: batch.decode_kv_lens(), decode_next_n: self.verify_width, projected_context: num_cache_tokens }.into()
            }
        });
    }
}

// ───────────────────────── Indices to cache slots ─────────────────────────

/// Maps the selected per-request token indices [rows, k] to cache slots through each request's page table and counts the valid ones per
/// row: a row's causal position, at most k. A decode request has verify_width rows ending at its context. Returns the slots [rows, k].
pub fn sparse_index_remap(name: &str, indices: Tensor, max_model_len: u32, cache_block_size: u32, verify_width: u32) -> Tensor {
    let indices_info = dsl::tensor_info(indices);
    let selected_k = indices_info.last_fixed_dimension().get();
    let op_description = SparseIndexRemapOpDescription {
        config: DsaSparseIndexRemapKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            selected_k,
            block_size: cache_block_size,
            max_blocks_per_request: max_model_len.div_ceil(cache_block_size),
            index_distribution: RECENT_CONTIGUOUS.into(),
            page_table_mapping: "request_contiguous".into(),
            return_valid_counts: true,
            index_dtype: INDEX_DTYPE.into(),
        },
        verify_width,
    };
    let output = NewOutput { name: format!("{name}.slots"), shape: indices_info.shape.clone(), dtype: indices_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![indices], vec![output], vec![])[0]
}

struct SparseIndexRemapOpDescription {
    config: DsaSparseIndexRemapKernelConfig,
    verify_width: u32,
}

impl OpDescription for SparseIndexRemapOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_sparse_index_remap {:?} verify_width={}", self.config, self.verify_width)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaSparseIndexRemapSpec>(call_name, config.compute_dtype())?;
        let selected_k = config.selected_k;
        let kernel = DsaSparseIndexRemapKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSparseIndexRemapOp { name, kernel, selected_k, verify_width: self.verify_width }))
    }
}

struct BuiltSparseIndexRemapOp {
    name: String,
    kernel: DsaSparseIndexRemapKernel,
    selected_k: u32,
    verify_width: u32,
}

/// The sum of min(causal position, cap) over `rows` rows ending at context.
fn capped_span_total(rows: u32, context: u32, cap: u32) -> u64 {
    let (first, last, cap) = (u64::from(context - rows) + 1, u64::from(context), u64::from(cap));
    // Rows with a causal position up to cap form an arithmetic series; every other row counts cap.
    let ramp_end = last.min(cap).max(first - 1);
    (first + ramp_end) * (ramp_end + 1 - first) / 2 + (last - ramp_end) * cap
}

impl BuiltOp for BuiltSparseIndexRemapOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let decode_valid: u64 = batch.decode_requests.iter().map(|request| capped_span_total(self.verify_width, request.kv_len, self.selected_k)).sum();
        let prefill_valid: u64 = batch.prefill_chunk_pairs.iter()
            .map(|&(prefix_tokens, appended_tokens)| capped_span_total(appended_tokens, prefix_tokens + appended_tokens, self.selected_k)).sum();
        let num_queries = batch.decode_request_count() * self.verify_width + batch.prefill_token_count();
        let input = DsaSparseIndexRemapKernelInput { num_queries, total_valid_count: decode_valid + prefill_valid, workspace_query_rows: 0 };
        eval_atomic_op(&self.kernel, input, active && num_queries > 0, evaluator);
    }
}

// ───────────────────────── ShardQ ─────────────────────────

/// One ShardQ resharding across ranks (all-to-all).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryShardExchange {
    /// query sharded by head [T, heads/tp, width] → sharded by token with all heads [T/tp, heads, width].
    HeadsToTokens,
    /// Attention output back to sharding by head.
    TokensToHeads,
}

/// Resharding. heads_per_rank is a rank's head count when sharded by head; the whole group exchanges exchanged_tokens tokens;
/// afterwards this rank has output_rows rows and output_heads heads.
pub fn sparse_mla_shard_exchange(name: &str, input: Tensor, exchange: QueryShardExchange, rank_count: u32, heads_per_rank: Dim, head_width: Dim,
    exchanged_tokens: RowCountSource, output_rows: RowCountSource) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let gathered_heads = heads_per_rank.clone() * rank_count;
    let (direction, input_heads, output_heads) = match exchange {
        QueryShardExchange::HeadsToTokens => ("shard_q", heads_per_rank.clone(), gathered_heads),
        QueryShardExchange::TokensToHeads => ("unshard_out", gathered_heads, heads_per_rank.clone()),
    };
    assert!(input_info.last_fixed_dimension().get() >= input_heads.get() * head_width.get(), "{name}: the input is narrower than head count · head width");
    let op_description = SparseMlaShardExchangeOpDescription {
        config: SparseMlaShardQKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: rank_count,
            num_heads: heads_per_rank.get(),
            head_dim: head_width.clone(),
            dtype: input_info.dtype,
            direction: direction.into(),
        },
        row_count_source: exchanged_tokens,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(output_rows), Extent::Fixed(output_heads * head_width)], dtype: input_info.dtype };
    let math = OpMath::QueryShardExchange { direction: exchange, rank_count, heads_per_rank: heads_per_rank.get(), blocks_per_request: 2 * rank_count };
    dsl::record_op_with_math(name, Box::new(op_description), math, vec![input], vec![output], vec![])[0]
}

struct SparseMlaShardExchangeOpDescription {
    config: SparseMlaShardQKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for SparseMlaShardExchangeOpDescription {
    fn fold_key(&self) -> String {
        format!("sparse_mla_shard_q {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<SparseMlaShardQSpec>(call_name, config.compute_dtype())?;
        let kernel = SparseMlaShardQKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSparseMlaShardExchangeOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltSparseMlaShardExchangeOp {
    name: String,
    kernel: SparseMlaShardQKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltSparseMlaShardExchangeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, SparseMlaShardQKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capped_span_total_matches_the_row_by_row_sum() {
        for cap in [1, 64, 2_048] {
            for first in [1, 2, 63, 64, 65, 2_047, 2_048, 2_049, 5_000] {
                for rows in [1, 2, 3, 100, 4_096] {
                    let by_row: u64 = (first..first + rows).map(|position: u32| u64::from(position.min(cap))).sum();
                    assert_eq!(capped_span_total(rows, first + rows - 1, cap), by_row, "cap {cap}, rows {first}..{}", first + rows);
                }
            }
        }
    }
}
