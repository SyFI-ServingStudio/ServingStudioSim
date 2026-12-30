//! Sparse GQA: the indexer picks token groups for each row and attention reads only those.
//! - [`sparse_attention_prepare`] → L1 `sparse_attention_prepare`: the norms, rotations and cache writes of both, in one launch.
//! - [`sparse_gqa_indexer`] → the composite L2 op `SparseGqaIndexerOp` (logits and top-k, decode rows then prefill rows).
//! - [`sparse_gqa_attention`] → the composite L2 op `SparseGqaAttentionOp` (one launch over the decode rows, one over the prefill rows).
//!
//! The requests are the current batch's `prefill_chunk_pairs` and `decode_requests`. Every decode request runs
//! [`SparseGqaDecode::query_len`] rows; the deployment puts requests with fewer rows into prefill. When the predicate does not
//! hold, the Inputs come from the two L2 ops' `plan`, and the slots are written as zero without timing.

use std::cell::LazyCell;

use crate::compound::sparse_gqa::{plan as attention_plan, RowGroups};
use crate::compound::sparse_gqa::{SparseGqaAttentionOp, SparseGqaAttentionOpConfig, SparseGqaAttentionOpInput, SparseGqaAttentionOpResolved};
use crate::compound::sparse_gqa_indexer::plan as indexer_plan;
use crate::compound::sparse_gqa_indexer::{SparseGqaIndexerOp, SparseGqaIndexerOpConfig, SparseGqaIndexerOpInput, SparseGqaIndexerOpResolved};
use kernel::bridge::DType;
use kernel::kernels::{
    BlockSparseGqaPrefillKernelInput, BlockSparseGqaPrefillSpec, DsaTopkPrefillSpec, SparseAttentionPrepareKernelConfig, SparseAttentionPrepareKernelInput, SparseAttentionPrepareSpec,
    SparseGqaPagedAttentionKernelInput, SparseGqaPagedAttentionSpec, SparseIndexerLogitsDecodeSpec, SparseIndexerLogitsPrefillSpec, SparseIndexerTopkSpec,
};
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::{AttentionHeads, BuiltOp, OpDescription, OpLaunches, PagedKvCache, SingleKernelOp};

/// How decode requests are launched.
#[derive(Clone, Copy, Debug)]
pub struct SparseGqaDecode {
    /// Query rows per decode request (1 + draft count under speculative verify).
    pub query_len: u32,
    /// Requests covered by the decode launches (including padding when a whole graph is replayed).
    pub launched_requests: RowCountSource,
}

/// The indexer's structure and deployment settings.
#[derive(Clone, Debug)]
pub struct SparseGqaIndexer {
    pub query_heads: u32,
    pub head_dim: u32,
    /// How many tokens' keys are compressed into one.
    pub compress_ratio: u32,
    /// Tokens selected per row.
    pub token_topk: u32,
    pub max_model_len: u32,
    pub kv_block_size: u32,
    /// dtype of the compressed keys in the cache.
    pub cache_dtype: DType,
}

/// What [`sparse_attention_prepare`] returns, each [rows, heads·head_dim].
pub struct PreparedSparseAttention {
    /// Normalized and rotated, in the KV cache's dtype.
    pub query: Tensor,
    pub gate: Tensor,
    /// The indexer's, in its cache's dtype.
    pub index_query: Tensor,
}

/// From one projection, everything both the attention and its indexer need. packed is the attention's gate, Q, K and V (2·query +
/// 2·kv wide) and then the indexer's Q and its one K head. Writes K and V to the KV cache and the pooled keys to the indexer's;
/// raw_key_ring holds each request's raw keys that do not fill a group yet, [Requests, ring, head_dim], updated in place.
pub fn sparse_attention_prepare(name: &str, packed: Tensor, raw_key_ring: Tensor, heads: &AttentionHeads, cache: &PagedKvCache, indexer: &SparseGqaIndexer) -> PreparedSparseAttention {
    let info = dsl::tensor_info(packed);
    let query_width = heads.query_heads.clone() * heads.head_dim.clone();
    let index_query_width = indexer.query_heads * indexer.head_dim;
    let width = 2 * query_width.get() + 2 * heads.kv_heads.get() * heads.head_dim.get() + index_query_width + indexer.head_dim;
    assert_eq!(info.last_fixed_dimension().get(), width, "{name}: the input must be 2·query + 2·kv + the indexer's query and key wide");
    let op_description = SparseAttentionPrepare {
        config: SparseAttentionPrepareKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_q_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            index_heads: indexer.query_heads.into(),
            index_head_dim: indexer.head_dim.into(),
            compress_ratio: indexer.compress_ratio,
            ring_size: dsl::tensor_info(raw_key_ring).shape[1].fixed().get(),
            input_dtype: info.dtype,
            kv_dtype: cache.dtype,
            index_dtype: indexer.cache_dtype,
        },
        row_count_source: info.row_count_source(),
    };
    let output = |part: &str, width: Dim, dtype: DType| NewOutput { name: format!("{name}.{part}"), shape: vec![info.shape[0].clone(), Extent::Fixed(width)], dtype };
    let outputs = vec![output("query", query_width.clone(), cache.dtype), output("gate", query_width, info.dtype), output("index_query", index_query_width.into(), indexer.cache_dtype)];
    let outputs = dsl::record_op(name, Box::new(op_description), vec![packed, raw_key_ring], outputs, vec![raw_key_ring]);
    PreparedSparseAttention { query: outputs[0], gate: outputs[1], index_query: outputs[2] }
}

#[derive(Clone, Debug)]
struct SparseAttentionPrepare {
    config: SparseAttentionPrepareKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for SparseAttentionPrepare {
    type Spec = SparseAttentionPrepareSpec;

    fn config(&self) -> &SparseAttentionPrepareKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> SparseAttentionPrepareKernelInput {
        SparseAttentionPrepareKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

/// Selects token_topk / compress_ratio groups for each row of index_query, [rows, query_heads·head_dim], against the compressed keys in
/// the cache. Returns group indices [rows, token_topk / compress_ratio] (int32, held as Fp32 for their 4 bytes).
pub fn sparse_gqa_indexer(name: &str, index_query: Tensor, indexer: &SparseGqaIndexer, decode: SparseGqaDecode) -> Tensor {
    let info = dsl::tensor_info(index_query);
    assert_eq!(info.last_fixed_dimension().get(), indexer.query_heads * indexer.head_dim, "{name}: the input must be query_heads·head_dim wide");
    let resolved = SparseGqaIndexerOp::resolve_config(&SparseGqaIndexerOpConfig {
        gpu_name: dsl::gpu_name(),
        num_heads: indexer.query_heads,
        head_dim: indexer.head_dim,
        compress_ratio: indexer.compress_ratio,
        token_topk: indexer.token_topk,
        decode_query_len: decode.query_len,
        max_model_len: indexer.max_model_len,
        kv_block_size: indexer.kv_block_size,
        cache_dtype: indexer.cache_dtype,
        logits_decode_backends: Vec::new(),
        logits_prefill_backends: Vec::new(),
        topk_decode_backends: Vec::new(),
        topk_prefill_backends: Vec::new(),
    });
    let op_description = SparseGqaIndexerOpDescription { resolved, launched_requests: decode.launched_requests };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![info.shape[0].clone(), Extent::Fixed(Dim::from(indexer.token_topk / indexer.compress_ratio))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(op_description), vec![index_query], vec![output], vec![])[0]
}

/// Each row attends to the token groups in selection, and its output is multiplied by sigmoid(gate). The keys and values are already in
/// the cache. The output buffer has output_rows rows (padded, in a graph); rows past the launched ones are not written. Returns
/// [output_rows, query_heads·head_dim] in the gate's dtype.
#[allow(clippy::too_many_arguments)]
pub fn sparse_gqa_attention(name: &str, query: Tensor, gate: Tensor, selection: Tensor, heads: &AttentionHeads, cache: &PagedKvCache, compress_ratio: u32,
    output_rows: RowCountSource, decode: SparseGqaDecode) -> Tensor {
    let query_width = heads.query_heads.clone() * heads.head_dim.clone();
    assert_eq!((query.last_dim().get(), gate.last_dim().get()), (query_width.get(), query_width.get()), "{name}: query / gate must be query_heads·head_dim wide");
    let resolved = SparseGqaAttentionOp::resolve_config(&SparseGqaAttentionOpConfig {
        gpu_name: dsl::gpu_name(),
        num_q_heads: heads.query_heads.get(),
        num_kv_heads: heads.kv_heads.get(),
        head_dim: heads.head_dim.get(),
        token_topk: selection.last_dim().get() * compress_ratio,
        compress_ratio,
        decode_query_len: decode.query_len,
        q_dtype: dsl::tensor_info(query).dtype,
        kv_dtype: cache.dtype,
        decode_backends: Vec::new(),
        prefill_backends: Vec::new(),
    });
    let op_description = SparseGqaAttentionOpDescription { resolved, launched_requests: decode.launched_requests };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(output_rows), Extent::Fixed(query_width)], dtype: dsl::tensor_info(gate).dtype };
    dsl::record_op(name, Box::new(op_description), vec![query, gate, selection], vec![output], vec![])[0]
}

struct SparseGqaIndexerOpDescription {
    resolved: SparseGqaIndexerOpResolved,
    launched_requests: RowCountSource,
}

impl OpDescription for SparseGqaIndexerOpDescription {
    fn fold_key(&self) -> String {
        format!("sparse_gqa_indexer {:?} launched_requests={:?}", self.resolved, self.launched_requests)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut resolved = self.resolved.clone();
        resolved.logits_decode.backends = backend_defaults.backends_for::<SparseIndexerLogitsDecodeSpec>(call_name, resolved.logits_decode.compute_dtype())?;
        resolved.topk_decode.backends = backend_defaults.backends_for::<SparseIndexerTopkSpec>(call_name, resolved.topk_decode.compute_dtype())?;
        resolved.logits_prefill.backends = backend_defaults.backends_for::<SparseIndexerLogitsPrefillSpec>(call_name, resolved.logits_prefill.compute_dtype())?;
        resolved.topk_prefill.backends = backend_defaults.backends_for::<DsaTopkPrefillSpec>(call_name, resolved.topk_prefill.compute_dtype())?;
        Ok(Box::new(BuiltSparseGqaIndexerOp { op: SparseGqaIndexerOp::build(name, resolved.clone(), bridge)?, resolved, launched_requests: self.launched_requests }))
    }
}

struct BuiltSparseGqaIndexerOp {
    op: SparseGqaIndexerOp,
    resolved: SparseGqaIndexerOpResolved,
    launched_requests: RowCountSource,
}

impl BuiltSparseGqaIndexerOp {
    fn input(&self, batch: &IterationBatch) -> SparseGqaIndexerOpInput {
        SparseGqaIndexerOpInput {
            decode_requests: batch.resolve_row_count(self.launched_requests),
            decode_kv_lens: batch.decode_kv_lens(),
            prefill_chunks: batch.prefill_chunk_pairs.clone(),
        }
    }
}

impl BuiltOp for BuiltSparseGqaIndexerOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.op.compile(builder)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        if active {
            return self.op.eval(&self.input(batch), evaluator);
        }
        // Slot order and Inputs as in SparseGqaIndexerOp::eval.
        let plan = LazyCell::new(|| indexer_plan(&self.resolved, &self.input(batch)));
        evaluator.push(LeafMetrics::ZERO, || plan.logits_decode_input(&self.resolved).into());
        evaluator.push(LeafMetrics::ZERO, || plan.topk_decode_input(&self.resolved).into());
        evaluator.push(LeafMetrics::ZERO, || plan.prefill_log().into());
        evaluator.push(LeafMetrics::ZERO, || plan.topk_prefill_input().into());
    }
    fn launches_slot(&self, batch: &IterationBatch, slot: usize) -> bool {
        let plan = indexer_plan(&self.resolved, &self.input(batch));
        if slot < 2 { plan.decode.is_some() } else { plan.prefill_topk.is_some() }
    }
    fn slot_launches(&self, batch: &IterationBatch, slot: usize) -> Option<OpLaunches> {
        self.op.slot_launches(&indexer_plan(&self.resolved, &self.input(batch)), slot)
    }
}

struct SparseGqaAttentionOpDescription {
    resolved: SparseGqaAttentionOpResolved,
    launched_requests: RowCountSource,
}

impl OpDescription for SparseGqaAttentionOpDescription {
    fn fold_key(&self) -> String {
        format!("sparse_gqa_attention {:?} launched_requests={:?}", self.resolved, self.launched_requests)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut resolved = self.resolved.clone();
        resolved.decode.backends = backend_defaults.backends_for::<SparseGqaPagedAttentionSpec>(call_name, resolved.decode.compute_dtype())?;
        resolved.prefill.backends = backend_defaults.backends_for::<BlockSparseGqaPrefillSpec>(call_name, resolved.prefill.compute_dtype())?;
        Ok(Box::new(BuiltSparseGqaAttentionOp { op: SparseGqaAttentionOp::build(name, resolved.clone(), bridge)?, resolved, launched_requests: self.launched_requests }))
    }
}

struct BuiltSparseGqaAttentionOp {
    op: SparseGqaAttentionOp,
    resolved: SparseGqaAttentionOpResolved,
    launched_requests: RowCountSource,
}

impl BuiltSparseGqaAttentionOp {
    fn input(&self, batch: &IterationBatch) -> SparseGqaAttentionOpInput {
        SparseGqaAttentionOpInput {
            decode_requests: batch.resolve_row_count(self.launched_requests),
            decode_kv_lens: batch.decode_kv_lens(),
            prefill_chunks: batch.prefill_chunk_pairs.clone(),
        }
    }
    fn launches(&self, batch: &IterationBatch) -> [RowGroups; 2] {
        let plan = attention_plan(&self.resolved, &self.input(batch));
        [plan.decode, plan.prefill]
    }
}

impl BuiltOp for BuiltSparseGqaAttentionOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.op.compile(builder)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        if active {
            return self.op.eval(&self.input(batch), evaluator);
        }
        // Slot order and Inputs as in SparseGqaAttentionOp::eval.
        let launches = LazyCell::new(|| self.launches(batch));
        for slot in 0..2 {
            evaluator.push(LeafMetrics::ZERO, || launches[slot].log().into());
        }
    }
    fn launches_slot(&self, batch: &IterationBatch, slot: usize) -> bool {
        self.launches(batch)[slot].num_rows > 0
    }
    fn slot_launches(&self, batch: &IterationBatch, slot: usize) -> Option<OpLaunches> {
        let RowGroups { num_rows, context_groups } = &self.launches(batch)[slot];
        let context_len = context_groups.iter().map(|&(_, context_len)| context_len).max().unwrap_or(0);
        let launch = match slot {
            0 => OpLaunches::of([SparseGqaPagedAttentionKernelInput { num_rows: *num_rows, context_len }]),
            _ => OpLaunches::of([BlockSparseGqaPrefillKernelInput { num_rows: *num_rows, context_len }]),
        };
        Some(if context_groups.len() > 1 { launch.priced_by("one launch, the mean of its rows' context groups weighted by rows") } else { launch })
    }
}
