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

use std::cell::LazyCell;
use std::sync::Arc;

use crate::compound::vllm_prefill_chunks::{PrefillChunk, VllmPrefillBudget, build_packed_topk, eval_chunk_topk, logits_input, plan_prefill_chunks, prefill_launch_log, fused_topk_input, topk_input, topk_launches};
use kernel::bridge::DType;
use kernel::kernels::dsa_sparse_mla_attention::ValidCountsPattern;
use kernel::kernels::dsa_sparse_mla_prefill::NVFP4_LATENT_CACHE_LAYOUT;
use kernel::slot_input::{DsaIndexerPrefillLog, DsaSparseMlaDecodeLog, DsaSparseMlaPrefillLog};
use kernel::kernels::{
    DsaMqaTopkPrefillKernel, DsaMqaTopkPrefillKernelConfig, DsaMqaTopkPrefillSpec,
    DsaSparseIndexRemapKernel, DsaSparseIndexRemapKernelConfig, DsaSparseIndexRemapKernelInput, DsaSparseIndexRemapSpec, ElementwiseKernel, ElementwiseKernelConfig,
    ElementwiseKernelInput, ElementwiseSpec, DsaIndexCacheAppendKernelConfig, DsaIndexCacheAppendKernelInput, DsaIndexCacheAppendSpec, MlaCacheAppendKernelConfig, MlaCacheAppendKernelInput, MlaCacheAppendSpec, DsaMqaLogitsPrefillKernel, DsaMqaLogitsPrefillKernelConfig, DsaMqaLogitsPrefillKernelInput, DsaMqaLogitsPrefillSpec, DsaTopkPrefillKernel, DsaTopkPrefillKernelConfig, DsaTopkPrefillKernelInput, DsaTopkPrefillSpec, DsaPagedMqaLogitsDecodeKernel, DsaPagedMqaLogitsDecodeKernelConfig, DsaPagedMqaLogitsDecodeKernelInput, DsaPagedMqaLogitsDecodeSpec, DsaPersistentTopkDecodeKernel, DsaPersistentTopkDecodeKernelConfig, DsaPersistentTopkDecodeRequests, DsaPersistentTopkDecodeSpec, DsaSparseMlaPrefillKernel, DsaSparseMlaPrefillKernelConfig, DsaSparseMlaPrefillKernelInput, DsaSparseMlaPrefillSpec, DsaSparseMlaAttentionKernel, DsaSparseMlaAttentionKernelConfig, DsaSparseMlaAttentionKernelInput, DsaSparseMlaAttentionSpec, sglang_flashmla_rows_at_once, SparseMlaShardQKernelConfig, SparseMlaShardQKernelInput, SparseMlaShardQSpec,
};
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge, Probe};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use language::math::{OpMath, QueryShardExchange};
use crate::{eval_atomic_op, sum_launches, BuiltOp, OpDescription, OperandNames, OpLaunches, SingleKernelOp};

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
    /// Which group of L1 rows each kernel uses, and how the cache pages are placed.
    pub logits_context_mode: &'static str,
    pub topk_context_mode: &'static str,
    pub page_mapping: &'static str,
}

/// Sparse MLA's geometry: per token, the KV is one latent (latent_dim) plus a rope key (rope_dim); each row reads selected_k tokens.
#[derive(Clone, Debug)]
pub struct SparseLatentAttention {
    /// How the cache stores the latent, which also decides its layout.
    pub cache_dtype: DType,
    pub latent_dim: Dim,
    pub rope_dim: Dim,
    pub selected_k: u32,
    pub softmax_scale_denominator: u32,
    pub max_model_len: u32,
    /// Where a whole-context prefill row's selected tokens lie: [`RECENT_CONTIGUOUS`] or [`UNIQUE_SCATTERED`].
    pub prefill_index_distribution: &'static str,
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
/// The latest tokens, next to each other, so that neighboring rows read the same ones.
pub const RECENT_CONTIGUOUS: &str = "recent_contiguous";
/// Tokens from all over the context, others in each row.
pub const UNIQUE_SCATTERED: &str = "unique_scattered_pages";
const PAGED_LATENT_ROPE_LAYOUT: &str = "hnd_paged_mqa_fp8_latent_rope";

fn latent_cache_layout(cache_dtype: DType) -> &'static str {
    match cache_dtype {
        DType::Fp8E4m3 => PAGED_LATENT_ROPE_LAYOUT,
        DType::Nvfp4E2m1 => NVFP4_LATENT_CACHE_LAYOUT,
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
    let op_description = DsaIndexCacheAppend {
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

#[derive(Clone, Debug)]
struct DsaIndexCacheAppend {
    config: DsaIndexCacheAppendKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for DsaIndexCacheAppend {
    type Spec = DsaIndexCacheAppendSpec;

    fn config(&self) -> &DsaIndexCacheAppendKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DsaIndexCacheAppendKernelInput {
        DsaIndexCacheAppendKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

/// Writes the new tokens' MLA latents [rows, kv_lora_rank] and rope keys [rows, rope_dim] to the paged cache (no output).
pub fn mla_cache_append(name: &str, latent: Tensor, rope_key: Tensor, kv_dtype: DType, block_size: u32, cache_format: &str) {
    let latent_info = dsl::tensor_info(latent);
    let op_description = MlaCacheAppend {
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

#[derive(Clone, Debug)]
struct MlaCacheAppend {
    config: MlaCacheAppendKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for MlaCacheAppend {
    type Spec = MlaCacheAppendSpec;

    fn config(&self) -> &MlaCacheAppendKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MlaCacheAppendKernelInput {
        MlaCacheAppendKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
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
                PrefillChunk { rows: appended_tokens, keys, matrix_keys: keys, gathered_keys: keys, single_request: true, fused: false }
            })
            .collect(),
    }
}

/// [`prefill_launches`] that score into a logits matrix and select from it.
fn dense_prefill_launches(batch: &IterationBatch, budget: Option<&VllmPrefillBudget>) -> Vec<PrefillChunk> {
    let mut launches = prefill_launches(batch, budget);
    launches.retain(|launch| !launch.fused);
    launches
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
        let launches = LazyCell::new(|| {
            let mut launches = prefill_launches(batch, self.prefill_budget.as_ref());
            launches.retain(|launch| launch.gathered_keys > 0);
            launches
        });
        let mut metrics = LeafMetrics::ZERO;
        if active {
            launches.iter().for_each(|launch| metrics.add_fanin(self.kernel.eval(&ElementwiseKernelInput { num_tokens: launch.gathered_keys })));
        }
        evaluator.push(metrics, || DsaIndexerPrefillLog { prefill_query_key_pairs: launches.iter().map(|launch| (launch.rows, launch.gathered_keys)).collect() }.into());
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        prefill_launches(batch, self.prefill_budget.as_ref()).iter().any(|launch| launch.gathered_keys > 0)
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        let launches = prefill_launches(batch, self.prefill_budget.as_ref());
        Some(OpLaunches::of(launches.iter().filter(|launch| launch.gathered_keys > 0).map(|launch| ElementwiseKernelInput { num_tokens: launch.gathered_keys })))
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
        let launches = dense_prefill_launches(batch, self.prefill_budget.as_ref());
        let metrics = if active { sum_launches(&self.kernel, launches.iter().map(logits_input)) } else { LeafMetrics::ZERO };
        evaluator.push(metrics, || match self.log {
            LaunchLog::First => launches.first().map_or(DsaMqaLogitsPrefillKernelInput { num_queries: 0, num_keys: 0 }, logits_input).into(),
            LaunchLog::All => prefill_launch_log(&launches).into(),
        });
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        !dense_prefill_launches(batch, self.prefill_budget.as_ref()).is_empty()
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of(dense_prefill_launches(batch, self.prefill_budget.as_ref()).iter().map(logits_input)))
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
        let launches = dense_prefill_launches(batch, self.prefill_budget.as_ref());
        let mut metrics = LeafMetrics::ZERO;
        if active {
            launches.iter().for_each(|launch| metrics.add_fanin(eval_chunk_topk(&self.kernel, self.packed_kernel.as_deref(), launch)));
        }
        evaluator.push(metrics, || match self.log {
            LaunchLog::First => launches.first().map_or(DsaTopkPrefillKernelInput { num_queries: 0, num_keys: 0 }, topk_input).into(),
            LaunchLog::All => prefill_launch_log(&launches).into(),
        });
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        !dense_prefill_launches(batch, self.prefill_budget.as_ref()).is_empty()
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(topk_launches(self.packed_kernel.as_deref(), &dense_prefill_launches(batch, self.prefill_budget.as_ref())))
    }
}

/// The prefill launches that score and select at once ([`FusedTopk`](crate::compound::vllm_prefill_chunks::FusedTopk)); the others are
/// [`causal_tail_mqa_logits`] and [`causal_tail_topk`]. Writes the selected token indices to `indices`, as they do.
pub fn fused_index_topk_prefill(name: &str, query: Tensor, weights: Tensor, indices: Tensor, indexer: &TokenIndexer) {
    assert_eq!((indices.last_dim().get(), indices.dtype()), (indexer.top_k, DType::Fp32), "{name}: the index buffer must be [rows, top_k] with 4 bytes per element");
    let op_description = FusedIndexTopkPrefillOpDescription {
        config: DsaMqaTopkPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: indexer.heads.clone(),
            head_dim: indexer.head_dim.clone(),
            top_k: indexer.top_k,
            dtype: indexer.cache.cache_dtype,
        },
        prefill_budget: indexer.prefill_budget.expect("the engine's budget decides which launches are fused"),
    };
    dsl::record_op(name, Box::new(op_description), vec![query, weights], vec![], vec![indices]);
}

struct FusedIndexTopkPrefillOpDescription {
    config: DsaMqaTopkPrefillKernelConfig,
    prefill_budget: VllmPrefillBudget,
}

impl OpDescription for FusedIndexTopkPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_mqa_topk_prefill {:?} {:?}", self.config, self.prefill_budget)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaMqaTopkPrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaMqaTopkPrefillKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltFusedIndexTopkPrefillOp { name, kernel, prefill_budget: self.prefill_budget }))
    }
}

struct BuiltFusedIndexTopkPrefillOp {
    name: String,
    kernel: DsaMqaTopkPrefillKernel,
    prefill_budget: VllmPrefillBudget,
}

impl BuiltFusedIndexTopkPrefillOp {
    fn launches(&self, batch: &IterationBatch) -> Vec<PrefillChunk> {
        let mut launches = prefill_launches(batch, Some(&self.prefill_budget));
        launches.retain(|launch| launch.fused);
        launches
    }
}

impl BuiltOp for BuiltFusedIndexTopkPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let launches = self.launches(batch);
        let metrics = if active { sum_launches(&self.kernel, launches.iter().map(fused_topk_input)) } else { LeafMetrics::ZERO };
        evaluator.push(metrics, || prefill_launch_log(&launches).into());
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        !self.launches(batch).is_empty()
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of(self.launches(batch).iter().map(fused_topk_input)))
    }
}

/// One column per key of the longest context, each key standing for `tokens_per_key` tokens.
fn logits_output(name: &str, query: Tensor, indexer: &TokenIndexer, tokens_per_key: u32) -> NewOutput {
    let max_model_len = Dim::param("max_model_len", indexer.max_model_len);
    let keys = if tokens_per_key == 1 { max_model_len } else { max_model_len / Dim::param("tokens_per_key", tokens_per_key) };
    NewOutput { name: format!("{name}.logits"), shape: vec![dsl::tensor_info(query).shape[0].clone(), Extent::Fixed(keys)], dtype: DType::Fp32 }
}

// ───────────────────────── Decode indexer (speculative verify) ─────────────────────────

/// The decode requests' indexer scoring in one launch: rows_per_request rows (next_n) per request, priced at the mean
/// context: DeepGEMM splits all requests' keys evenly over the SMs (`get_paged_mqa_logits_metadata`). Does not launch without decode.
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
    };
    dsl::record_op(name, Box::new(op_description), vec![query, weights], vec![logits_output(name, query, indexer, decode.tokens_per_key)], vec![])[0]
}

struct PagedIndexLogitsDecodeOpDescription {
    config: DsaPagedMqaLogitsDecodeKernelConfig,
    tokens_per_key: u32,
}

impl OpDescription for PagedIndexLogitsDecodeOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_paged_mqa_logits_decode {:?} tokens_per_key={}", self.config, self.tokens_per_key)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaPagedMqaLogitsDecodeSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaPagedMqaLogitsDecodeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPagedIndexLogitsDecodeOp { name, kernel, tokens_per_key: self.tokens_per_key }))
    }
}

struct BuiltPagedIndexLogitsDecodeOp {
    name: String,
    kernel: DsaPagedMqaLogitsDecodeKernel,
    tokens_per_key: u32,
}

impl BuiltOp for BuiltPagedIndexLogitsDecodeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let batch_size = batch.decode_request_count();
        let context_len = mean_context(batch) / self.tokens_per_key;
        eval_atomic_op(&self.kernel, DsaPagedMqaLogitsDecodeKernelInput { batch_size, context_len }, active && batch_size > 0, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        batch.decode_request_count() > 0
    }
}

/// The decode requests' top-k in one launch, rows_per_request rows per request, each over its own keys. The engine switches kernels by row count and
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
    };
    dsl::record_op(name, Box::new(op_description), vec![logits], vec![], vec![indices]);
}

struct PagedIndexTopkDecodeOpDescription {
    config: DsaPersistentTopkDecodeKernelConfig,
    tokens_per_key: u32,
}

impl OpDescription for PagedIndexTopkDecodeOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_persistent_topk_decode {:?} tokens_per_key={}", self.config, self.tokens_per_key)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaPersistentTopkDecodeSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaPersistentTopkDecodeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPagedIndexTopkDecodeOp { name, kernel, tokens_per_key: self.tokens_per_key }))
    }
}

struct BuiltPagedIndexTopkDecodeOp {
    name: String,
    kernel: DsaPersistentTopkDecodeKernel,
    tokens_per_key: u32,
}

impl BuiltOp for BuiltPagedIndexTopkDecodeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let requests = DsaPersistentTopkDecodeRequests { context_lens: batch.decode_requests.iter().map(|request| request.kv_len / self.tokens_per_key).collect() };
        eval_atomic_op(&self.kernel, requests, active && batch.decode_request_count() > 0, evaluator);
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
    record_sparse_mla_prefill(name, query, indices, heads, attention, PrefillReach::WholeContext)
}

/// [`sparse_mla_prefill`] where each row reads the selected_k tokens up to its own, so a request reads its last
/// `append + selected_k - 1` tokens at most.
pub fn sparse_mla_window_prefill(name: &str, query: Tensor, indices: Tensor, heads: Dim, attention: &SparseLatentAttention) -> Tensor {
    record_sparse_mla_prefill(name, query, indices, heads, attention, PrefillReach::Window(attention.selected_k))
}

/// The tokens of a request that its prefill rows read from.
#[derive(Clone, Copy, Debug)]
enum PrefillReach {
    WholeContext,
    /// Each row's own token and those before it, this many together.
    Window(u32),
}

impl PrefillReach {
    /// (rows, tokens they read from) of a request.
    fn query_context(self, (prefix_tokens, appended_tokens): (u32, u32)) -> (u32, u32) {
        let context = prefix_tokens + appended_tokens;
        (appended_tokens, match self {
            PrefillReach::WholeContext => context,
            PrefillReach::Window(window) => context.min(appended_tokens + window - 1),
        })
    }
}

fn record_sparse_mla_prefill(name: &str, query: Tensor, indices: Tensor, heads: Dim, attention: &SparseLatentAttention, reach: PrefillReach) -> Tensor {
    let query_info = check_query(name, query, &heads, attention);
    let index_distribution = match reach {
        PrefillReach::WholeContext => attention.prefill_index_distribution,
        PrefillReach::Window(_) => RECENT_CONTIGUOUS,
    };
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
            cache_dtype: attention.cache_dtype,
            index_dtype: INDEX_DTYPE.into(),
            output_dtype: DType::Bf16,
            index_distribution: index_distribution.into(),
            cache_layout: latent_cache_layout(attention.cache_dtype).into(),
        },
        reach,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![query_info.shape[0].clone(), Extent::Fixed(heads * attention.latent_dim.clone())], dtype: DType::Bf16 };
    dsl::record_op(name, Box::new(op_description), vec![query, indices], vec![output], vec![])[0]
}

struct SparseMlaPrefillOpDescription {
    config: DsaSparseMlaPrefillKernelConfig,
    reach: PrefillReach,
}

impl OpDescription for SparseMlaPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_sparse_mla_prefill {:?} {:?}", self.config, self.reach)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaSparseMlaPrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaSparseMlaPrefillKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSparseMlaPrefillOp { name, kernel, reach: self.reach }))
    }
}

struct BuiltSparseMlaPrefillOp {
    name: String,
    kernel: DsaSparseMlaPrefillKernel,
    reach: PrefillReach,
}

impl BuiltOp for BuiltSparseMlaPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let runs = active && self.launches_slot(batch, 0);
        let input = || DsaSparseMlaPrefillKernelInput {
            query_context_pairs: batch.prefill_chunk_pairs.iter().map(|&chunk| self.reach.query_context(chunk)).collect(),
        };
        let metrics = if runs { self.kernel.eval(&input()) } else { LeafMetrics::ZERO };
        evaluator.push(metrics, || input().into());
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        !batch.prefill_chunk_pairs.is_empty()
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
        cache_dtype: attention.cache_dtype,
        index_dtype: INDEX_DTYPE.into(),
        output_dtype,
        valid_counts_pattern,
        index_distribution: RECENT_CONTIGUOUS.into(),
        cache_layout: latent_cache_layout(attention.cache_dtype).into(),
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

impl BuiltSparseMlaCausalTailPrefillOp {
    /// One launch per prefill request.
    fn launches<'a>(&self, batch: &'a IterationBatch) -> impl Iterator<Item = DsaSparseMlaAttentionKernelInput> + 'a {
        batch.prefill_chunk_pairs.iter().map(|&(prefix_tokens, appended_tokens)| DsaSparseMlaAttentionKernelInput { num_queries: appended_tokens, num_cache_tokens: prefix_tokens + appended_tokens })
    }
}

impl BuiltOp for BuiltSparseMlaCausalTailPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let metrics = if active { sum_launches(&self.kernel, self.launches(batch)) } else { LeafMetrics::ZERO };
        evaluator.push(metrics, || DsaSparseMlaPrefillLog { prefill_query_cache_pairs: self.launches(batch).map(|launch| (launch.num_queries, launch.num_cache_tokens)).collect() }.into());
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        !batch.prefill_chunk_pairs.is_empty()
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of(self.launches(batch)))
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

impl BuiltSparseMlaSpecVerifyOp {
    /// The one launch with every decode row.
    fn launch(&self, batch: &IterationBatch) -> DsaSparseMlaAttentionKernelInput {
        let num_cache_tokens = match self.context {
            SparseDecodeContext::Total => u32::try_from(decode_context_sum(batch)).unwrap_or(u32::MAX),
            SparseDecodeContext::MeanPlusDeviation => mean_plus_deviation_context(batch),
        };
        DsaSparseMlaAttentionKernelInput { num_queries: batch.decode_request_count() * self.verify_width, num_cache_tokens }
    }
}

impl BuiltOp for BuiltSparseMlaSpecVerifyOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = self.launch(batch);
        let metrics = if active && self.launches_slot(batch, 0) { self.kernel.eval(&input) } else { LeafMetrics::ZERO };
        evaluator.push(metrics, || match self.context {
            SparseDecodeContext::Total => input.into(),
            SparseDecodeContext::MeanPlusDeviation => {
                DsaSparseMlaDecodeLog { context_lens: batch.decode_kv_lens(), decode_next_n: self.verify_width, projected_context: input.num_cache_tokens }.into()
            }
        });
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        !batch.decode_requests.is_empty()
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of([self.launch(batch)]))
    }
}

/// The prefill chunks' sparse MLA in one launch of all their rows: the packed form of [`sparse_mla_causal_tail_prefill`].
///
/// The kernel was measured on one request's rows. Chunks of several are priced as the one chunk of as many rows that reads as many tokens,
/// to which the time is proportional.
pub fn sparse_mla_packed_prefill(name: &str, query: Tensor, indices: Tensor, heads: Dim, attention: &SparseLatentAttention) -> Tensor {
    record_one_launch_attention(name, query, indices, heads, attention, ValidCountsPattern::CausalTail, AttentionRows::PackedPrefill)
}

/// The decode requests' sparse MLA in one launch with rows_per_request rows each. A request's last row reads its rows and at most
/// `most_context` tokens before them. Each row has an SM to itself, so rows that all run at once take as long as the longest request, and more
/// rows take their mean work, but never less than that request. FLOPs and bytes are always those of the mean. Output as in [`sparse_mla_prefill`].
#[allow(clippy::too_many_arguments)]
pub fn sparse_mla_request_groups(name: &str, query: Tensor, indices: Tensor, heads: Dim, attention: &SparseLatentAttention, rows_per_request: u32, most_context: u32) -> Tensor {
    record_one_launch_attention(name, query, indices, heads, attention, ValidCountsPattern::SpeculativeGroups { group_size: rows_per_request },
        AttentionRows::RequestGroups { rows_per_request, most_context })
}

fn record_one_launch_attention(name: &str, query: Tensor, indices: Tensor, heads: Dim, attention: &SparseLatentAttention, pattern: ValidCountsPattern, rows: AttentionRows) -> Tensor {
    let query_info = check_query(name, query, &heads, attention);
    let output = NewOutput { name: format!("{name}.output"), shape: vec![query_info.shape[0].clone(), Extent::Fixed(heads.clone() * attention.latent_dim.clone())], dtype: DType::Bf16 };
    let config = sparse_attention_config(&query_info, heads, attention, DType::Bf16, pattern);
    let rows_at_once = sglang_flashmla_rows_at_once(&config).unwrap_or_else(|error| panic!("{name}: {error}"));
    let op_description = OneLaunchSparseMla { config, rows, rows_at_once };
    dsl::record_op(name, Box::new(op_description), vec![query, indices], vec![output], vec![])[0]
}

/// The rows of one sparse MLA launch and the tokens they read.
#[derive(Clone, Copy, Debug)]
enum AttentionRows {
    PackedPrefill,
    RequestGroups { rows_per_request: u32, most_context: u32 },
}

#[derive(Clone, Debug)]
struct OneLaunchSparseMla {
    config: DsaSparseMlaAttentionKernelConfig,
    rows: AttentionRows,
    /// Rows the GPU's SMs work on at a time.
    rows_at_once: u32,
}

impl SingleKernelOp for OneLaunchSparseMla {
    type Spec = DsaSparseMlaAttentionSpec;

    fn config(&self) -> &DsaSparseMlaAttentionKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DsaSparseMlaAttentionKernelInput {
        match self.rows {
            AttentionRows::PackedPrefill => {
                let num_queries = batch.prefill_token_count();
                DsaSparseMlaAttentionKernelInput { num_queries, num_cache_tokens: num_queries + equivalent_prefix(&batch.prefill_chunk_pairs, self.config.selected_k) }
            }
            AttentionRows::RequestGroups { rows_per_request, most_context } => {
                let (mean, longest) = request_reads(batch, rows_per_request, most_context);
                let num_queries = batch.decode_request_count() * rows_per_request;
                let waves = num_queries.div_ceil(self.rows_at_once).max(1);
                DsaSparseMlaAttentionKernelInput { num_queries, num_cache_tokens: mean.max(longest.div_ceil(waves)) }
            }
        }
    }
    fn work_input(&self, batch: &IterationBatch) -> Option<DsaSparseMlaAttentionKernelInput> {
        let AttentionRows::RequestGroups { rows_per_request, most_context } = self.rows else { return None };
        let (mean, _) = request_reads(batch, rows_per_request, most_context);
        Some(DsaSparseMlaAttentionKernelInput { num_queries: batch.decode_request_count() * rows_per_request, num_cache_tokens: mean })
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        self.input(batch).num_queries > 0
    }
}

/// The tokens the last row of a decode request reads, its rows and at most `most_context` before them: the requests' mean and the longest.
fn request_reads(batch: &IterationBatch, rows_per_request: u32, most_context: u32) -> (u32, u32) {
    let read = || batch.decode_requests.iter().map(|request| request.kv_len.saturating_sub(rows_per_request).min(most_context) + rows_per_request);
    let requests = u64::from(batch.decode_request_count().max(1));
    (read().map(u64::from).sum::<u64>().div_ceil(requests) as u32, read().max().unwrap_or(0))
}

/// The prefix after which one chunk with the rows of all `chunks` reads as many tokens as they do: 0 when they read fewer than a chunk
/// without a prefix. When every row reads `most`, their mean prefix.
fn equivalent_prefix(chunks: &[(u32, u32)], most: u32) -> u32 {
    let rows: u32 = chunks.iter().map(|&(_, append)| append).sum();
    let read: u64 = chunks.iter().map(|&(prefix, append)| capped_span_total(append, prefix + append, most)).sum();
    if read == u64::from(rows) * u64::from(most) {
        let weighted: u64 = chunks.iter().map(|&(prefix, append)| u64::from(prefix) * u64::from(append)).sum();
        return (weighted / u64::from(rows.max(1))) as u32;
    }
    let (mut below, mut above) = (0, most);
    while above - below > 1 {
        let middle = below + (above - below) / 2;
        if capped_span_total(rows, middle + rows, most) <= read { below = middle } else { above = middle }
    }
    below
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
        eval_atomic_op(&self.kernel, input, active && self.launches_slot(batch, 0), evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        batch.decode_request_count() * self.verify_width + batch.prefill_token_count() > 0
    }
}

// ───────────────────────── ShardQ ─────────────────────────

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
    let op_description = SparseMlaShardExchange {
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

#[derive(Clone, Debug)]
struct SparseMlaShardExchange {
    config: SparseMlaShardQKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for SparseMlaShardExchange {
    type Spec = SparseMlaShardQSpec;

    fn config(&self) -> &SparseMlaShardQKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> SparseMlaShardQKernelInput {
        SparseMlaShardQKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input"], writes: &["output"] }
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

    #[test]
    fn packed_chunks_are_priced_as_one_chunk_that_reads_as_much() {
        // One chunk keeps its prefix, also past the point where every row reads the most.
        for prefix in [0, 1, 300, 2_047, 2_048, 90_000] {
            assert_eq!(equivalent_prefix(&[(prefix, 4_096)], 2_048), prefix);
        }
        // 100 rows at 1..=100 and 100 at 1001..=1100 read as 200 rows after 450 tokens.
        assert_eq!(equivalent_prefix(&[(0, 100), (1_000, 100)], 2_048), 450);
        assert_eq!(equivalent_prefix(&[(0, 100), (0, 100)], 2_048), 0);
    }

    #[test]
    fn request_groups_read_a_bounded_context_and_their_own_rows() {
        use language::batch::DecodeRequest;
        let attention = SparseLatentAttention {
            cache_dtype: DType::Bf16, latent_dim: 512.into(), rope_dim: 64.into(), selected_k: 2_176, softmax_scale_denominator: 16, max_model_len: 1 << 20,
            prefill_index_distribution: RECENT_CONTIGUOUS,
        };
        let recording = dsl::record("NVIDIA B200", || {
            let query = dsl::input_port("query", vec![Extent::BatchRows(RowCountSource::PaddedTokens), Extent::Fixed(Dim::lit(16 * 576))], DType::Bf16, false);
            let info = dsl::tensor_info(query);
            let op = OneLaunchSparseMla { config: sparse_attention_config(&info, 16.into(), &attention, DType::Bf16, ValidCountsPattern::SpeculativeGroups { group_size: 7 }),
                rows: AttentionRows::RequestGroups { rows_per_request: 7, most_context: 2_048 }, rows_at_once: 148 };
            let request = |kv_len| DecodeRequest { kv_len, query_len: 7, committed_rows: 0 };
            let input = |short, long| {
                let requests = [vec![request(107); short], vec![request(50_000); long]].concat();
                let batch = IterationBatch { decode_requests: requests, ..Default::default() };
                let (input, work) = (op.input(&batch), op.work_input(&batch).unwrap());
                assert_eq!(input.num_queries, work.num_queries);
                (input.num_queries, input.num_cache_tokens, work.num_cache_tokens)
            };
            // 14 rows run at once and the longest sets the time. 700 are five waves of the mean work; with one long request among them, a fifth of it.
            // The work is always the mean.
            assert_eq!(input(1, 1), (14, 2_055, 1_081));
            assert_eq!(input(50, 50), (700, 1_081, 1_081));
            assert_eq!(input(99, 1), (700, 411, 127));
        });
        drop(recording);
    }
}
