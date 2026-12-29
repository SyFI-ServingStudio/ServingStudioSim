//! Sparse GQA: the indexer picks token groups for each row and attention reads only those → the composite L2 ops
//! `SparseGqaIndexerOp` (prepare, decode / prefill logits, top-k, expansion) and `SparseGqaAttentionOp` (KV write, output clear,
//! one sparse attention over all rows).
//!
//! The requests are the current batch's `prefill_chunk_pairs` and `decode_requests`. Every decode request runs
//! [`SparseGqaDecode::query_len`] rows; the deployment puts requests with fewer rows into prefill. When the predicate does not
//! hold, the Inputs come from the two L2 ops' `plan`, and the slots are written as zero without timing.

use std::cell::LazyCell;

use crate::compound::sparse_gqa::{SparseGqaAttentionPlan, plan as attention_plan};
use crate::compound::sparse_gqa_indexer::{TopkBackend, plan as indexer_plan};
use crate::compound::sparse_gqa::{SparseGqaAttentionOp, SparseGqaAttentionOpConfig, SparseGqaAttentionOpInput, SparseGqaAttentionOpResolved};
use crate::compound::sparse_gqa_indexer::{SparseGqaIndexerOp, SparseGqaIndexerOpConfig, SparseGqaIndexerOpInput, SparseGqaIndexerOpResolved};
use kernel::bridge::DType;
use kernel::kernels::{
    ElementwiseKernelInput, ElementwiseSpec, KvCacheAppendKernelInput, KvCacheAppendSpec, SparseGqaPagedAttentionKernelInput, SparseGqaPagedAttentionSpec, SparseIndexExpandKernelInput, SparseIndexExpandSpec,
    SparseIndexerLogitsDecodeKernelInput, SparseIndexerLogitsDecodeSpec, SparseIndexerLogitsPrefillSpec, SparseIndexerPrepareKernelInput, SparseIndexerPrepareSpec, SparseIndexerTopkSpec,
};
use kernel::slot_input::{SparseGqaAttentionLog, SparseIndexerTopkLog};
use kernel::{AttnPrefillLog, BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Approximation, Extent, NewOutput, Tensor};
use crate::{AttentionHeads, BuiltOp, OpDescription, OpLaunches, PagedKvCache};

/// How decode requests are launched.
#[derive(Clone, Copy, Debug)]
pub struct SparseGqaDecode {
    /// Query rows per decode request (1 + draft count under speculative verify).
    pub query_len: u32,
    /// The engine's longest decode query; when a step has a longer one, attention uses the prefill launch table.
    pub longest_query_len: u32,
    /// Requests covered by the indexer's decode launch (including padding when a whole graph is replayed).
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
    pub max_position_embeddings: u32,
    pub max_model_len: u32,
    pub kv_block_size: u32,
    /// dtype of the compressed keys in the cache.
    pub cache_dtype: DType,
    /// The cooperative top-k used for few rows; empty on platforms without that kernel. It is the same L1 kind as the regular
    /// top-k, whose backend is the one in the deployment's table.
    pub cooperative_topk_backends: Vec<&'static str>,
}

/// Selects token_topk tokens for each row. query_key is [rows, (query_heads + 1)·head_dim] (the key has one head). raw_key_ring
/// holds each request's raw keys that do not fill a group yet, [Requests, ring, head_dim], updated in place. Returns token
/// indices [rows, token_topk] (int32, held as Fp32 for their 4 bytes).
pub fn sparse_gqa_indexer(name: &str, query_key: Tensor, raw_key_ring: Tensor, indexer: &SparseGqaIndexer, decode: SparseGqaDecode) -> Tensor {
    let info = dsl::tensor_info(query_key);
    assert_eq!(info.last_fixed_dimension().get(), (indexer.query_heads + 1) * indexer.head_dim, "{name}: the input must be (query_heads + 1)·head_dim wide");
    let resolved = SparseGqaIndexerOp::resolve_config(&SparseGqaIndexerOpConfig {
        gpu_name: dsl::gpu_name(),
        num_heads: indexer.query_heads,
        head_dim: indexer.head_dim,
        compress_ratio: indexer.compress_ratio,
        token_topk: indexer.token_topk,
        ring_size: dsl::tensor_info(raw_key_ring).shape[1].fixed().get(),
        decode_query_len: decode.query_len,
        max_position_embeddings: indexer.max_position_embeddings,
        max_model_len: indexer.max_model_len,
        kv_block_size: indexer.kv_block_size,
        input_dtype: info.dtype,
        cache_dtype: indexer.cache_dtype,
        prepare_backends: Vec::new(),
        logits_decode_backends: Vec::new(),
        logits_prefill_backends: Vec::new(),
        topk_backends: Vec::new(),
        cooperative_topk_backends: indexer.cooperative_topk_backends.clone(),
        expand_backends: Vec::new(),
    });
    let op_description = SparseGqaIndexerOpDescription { resolved, row_count_source: info.row_count_source(), launched_requests: decode.launched_requests };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![info.shape[0].clone(), Extent::Fixed(Dim::from(indexer.token_topk))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(op_description), vec![query_key, raw_key_ring], vec![output], vec![raw_key_ring])[0]
}

/// Writes the new tokens' key/value to the KV cache, then each row attends only to the tokens in selection; one launch covers all rows.
/// The output buffer has output_rows rows (padded, in a graph) and is cleared first. Returns [output_rows, query_heads·head_dim].
#[allow(clippy::too_many_arguments)]
pub fn sparse_gqa_attention(name: &str, query: Tensor, key: Tensor, value: Tensor, selection: Tensor, heads: &AttentionHeads, cache: &PagedKvCache, compress_ratio: u32,
    output_rows: RowCountSource, decode: SparseGqaDecode) -> Tensor {
    let info = dsl::tensor_info(query);
    let query_width = heads.query_heads.clone() * heads.head_dim.clone();
    let kv_width = heads.kv_heads.get() * heads.head_dim.get();
    assert_eq!((query.last_dim().get(), key.last_dim().get(), value.last_dim().get()), (query_width.get(), kv_width, kv_width), "{name}: query / key / value must be head count · head_dim wide");
    let resolved = SparseGqaAttentionOp::resolve_config(&SparseGqaAttentionOpConfig {
        gpu_name: dsl::gpu_name(),
        num_q_heads: heads.query_heads.get(),
        num_kv_heads: heads.kv_heads.get(),
        head_dim: heads.head_dim.get(),
        token_topk: selection.last_dim().get(),
        compress_ratio,
        kv_block_size: cache.block_size,
        decode_query_len: decode.query_len,
        max_decode_query_len: decode.longest_query_len,
        activation_dtype: info.dtype,
        kv_dtype: cache.dtype,
        kv_append_backends: Vec::new(),
        zero_fill_backends: Vec::new(),
        attention_backends: Vec::new(),
    });
    assert_eq!((&resolved.kv_append.cache_layout, &resolved.kv_append.scale_granularity), (&cache.layout, &cache.scale_granularity), "{name}: this L2 op supports only one KV cache layout");
    let op_description = SparseGqaAttentionOpDescription { resolved, row_count_source: info.row_count_source(), output_rows };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(output_rows), Extent::Fixed(query_width)], dtype: info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![query, key, value, selection], vec![output], vec![])[0]
}

struct SparseGqaIndexerOpDescription {
    resolved: SparseGqaIndexerOpResolved,
    row_count_source: RowCountSource,
    launched_requests: RowCountSource,
}

impl OpDescription for SparseGqaIndexerOpDescription {
    fn fold_key(&self) -> String {
        format!("sparse_gqa_indexer {:?} rows={:?} launched_requests={:?}", self.resolved, self.row_count_source, self.launched_requests)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut resolved = self.resolved.clone();
        resolved.prepare.backends = backend_defaults.backends_for::<SparseIndexerPrepareSpec>(call_name, resolved.prepare.compute_dtype())?;
        resolved.logits_decode.backends = backend_defaults.backends_for::<SparseIndexerLogitsDecodeSpec>(call_name, resolved.logits_decode.compute_dtype())?;
        resolved.logits_prefill.backends = backend_defaults.backends_for::<SparseIndexerLogitsPrefillSpec>(call_name, resolved.logits_prefill.compute_dtype())?;
        for topk in [&mut resolved.topk_decode, &mut resolved.topk_prefill] {
            topk.backends = backend_defaults.backends_for::<SparseIndexerTopkSpec>(call_name, topk.compute_dtype())?;
        }
        resolved.expand.backends = backend_defaults.backends_for::<SparseIndexExpandSpec>(call_name, resolved.expand.compute_dtype())?;
        Ok(Box::new(BuiltSparseGqaIndexerOp {
            op: SparseGqaIndexerOp::build(name, resolved.clone(), bridge)?,
            resolved,
            row_count_source: self.row_count_source,
            launched_requests: self.launched_requests,
        }))
    }
}

struct BuiltSparseGqaIndexerOp {
    op: SparseGqaIndexerOp,
    resolved: SparseGqaIndexerOpResolved,
    row_count_source: RowCountSource,
    launched_requests: RowCountSource,
}

impl BuiltSparseGqaIndexerOp {
    fn input(&self, batch: &IterationBatch) -> SparseGqaIndexerOpInput {
        SparseGqaIndexerOpInput {
            num_rows: batch.resolve_row_count(self.row_count_source),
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
        let has_cooperative_topk = self.resolved.cooperative_topk_decode.is_some();
        let plan = LazyCell::new(|| indexer_plan(&self.resolved, &self.input(batch), has_cooperative_topk));
        evaluator.push(LeafMetrics::ZERO, || SparseIndexerPrepareKernelInput { num_tokens: plan.rows }.into());
        evaluator.push(LeafMetrics::ZERO, || {
            let (batch_size, num_keys) = plan.logits_decode.unwrap_or((0, 0));
            SparseIndexerLogitsDecodeKernelInput { batch_size, num_keys, logits_width: self.resolved.logits_width }.into()
        });
        evaluator.push(LeafMetrics::ZERO, || AttnPrefillLog { prefill_chunk_pairs: plan.prefill_chunks.clone() }.into());
        for backend in [has_cooperative_topk.then_some(TopkBackend::Cooperative), Some(TopkBackend::Persistent)].into_iter().flatten() {
            evaluator.push(LeafMetrics::ZERO, || {
                let decode = plan.decode_topk.filter(|(chosen, _)| *chosen == backend).map(|(_, cell)| (cell.batch, cell.context));
                let prefill = plan.prefill_topk.iter().filter(|(chosen, _)| *chosen == backend).flat_map(|(_, cells)| cells).map(|cell| (cell.batch, cell.context)).collect();
                SparseIndexerTopkLog { decode, prefill }.into()
            });
        }
        evaluator.push(LeafMetrics::ZERO, || SparseIndexExpandKernelInput { num_rows: plan.rows }.into());
    }
    fn launches_slot(&self, batch: &IterationBatch, slot: usize) -> bool {
        let has_cooperative_topk = self.resolved.cooperative_topk_decode.is_some();
        let plan = indexer_plan(&self.resolved, &self.input(batch), has_cooperative_topk);
        let runs_topk = |backend| plan.decode_topk.as_ref().is_some_and(|(chosen, _)| *chosen == backend)
            || plan.prefill_topk.as_ref().is_some_and(|(chosen, cells)| *chosen == backend && !cells.is_empty());
        match slot {
            1 => plan.logits_decode.is_some(),
            2 => !plan.prefill_chunks.is_empty(),
            3 if has_cooperative_topk => runs_topk(TopkBackend::Cooperative),
            _ if slot == 3 + usize::from(has_cooperative_topk) => runs_topk(TopkBackend::Persistent),
            // The first and the last, prepare and expand.
            _ => plan.rows > 0,
        }
    }
    fn slot_launches(&self, batch: &IterationBatch, slot: usize) -> Option<OpLaunches> {
        let plan = indexer_plan(&self.resolved, &self.input(batch), self.resolved.cooperative_topk_decode.is_some());
        self.op.slot_launches(&plan, slot)
    }
}

struct SparseGqaAttentionOpDescription {
    resolved: SparseGqaAttentionOpResolved,
    row_count_source: RowCountSource,
    output_rows: RowCountSource,
}

impl OpDescription for SparseGqaAttentionOpDescription {
    fn fold_key(&self) -> String {
        format!("sparse_gqa_attention {:?} rows={:?} output_rows={:?}", self.resolved, self.row_count_source, self.output_rows)
    }
    fn approximation(&self) -> Option<Approximation> {
        Some(Approximation::PriceOnly("the output's zero fill is priced by the bytes it writes; the cache write and the attention are measured"))
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut resolved = self.resolved.clone();
        resolved.kv_append.backends = backend_defaults.backends_for::<KvCacheAppendSpec>(call_name, resolved.kv_append.compute_dtype())?;
        resolved.out_zero.backends = backend_defaults.backends_for::<ElementwiseSpec>(call_name, resolved.out_zero.compute_dtype())?;
        for attention in [&mut resolved.attn_uniform, &mut resolved.attn_prefill_cfg] {
            attention.backends = backend_defaults.backends_for::<SparseGqaPagedAttentionSpec>(call_name, attention.compute_dtype())?;
        }
        Ok(Box::new(BuiltSparseGqaAttentionOp {
            op: SparseGqaAttentionOp::build(name, resolved.clone(), bridge)?,
            resolved,
            row_count_source: self.row_count_source,
            output_rows: self.output_rows,
        }))
    }
}

struct BuiltSparseGqaAttentionOp {
    op: SparseGqaAttentionOp,
    resolved: SparseGqaAttentionOpResolved,
    row_count_source: RowCountSource,
    output_rows: RowCountSource,
}

impl BuiltSparseGqaAttentionOp {
    fn input(&self, batch: &IterationBatch) -> SparseGqaAttentionOpInput {
        let rows = batch.resolve_row_count(self.row_count_source);
        SparseGqaAttentionOpInput {
            output_rows: batch.resolve_row_count(self.output_rows),
            append_rows: rows,
            attention_rows: rows,
            prefill_chunks: batch.prefill_chunk_pairs.clone(),
            decode_kv_lens: batch.decode_kv_lens(),
        }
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
        let plan: LazyCell<SparseGqaAttentionPlan, _> = LazyCell::new(|| attention_plan(&self.resolved, &self.input(batch)));
        evaluator.push(LeafMetrics::ZERO, || KvCacheAppendKernelInput { num_tokens: plan.append_rows }.into());
        evaluator.push(LeafMetrics::ZERO, || ElementwiseKernelInput { num_tokens: plan.output_rows }.into());
        for _launch_table in ["uniform", "prefill"] {
            evaluator.push(LeafMetrics::ZERO, || SparseGqaAttentionLog { num_rows: plan.attention_rows, context_groups: plan.context_groups }.into());
        }
    }
    fn launches_slot(&self, batch: &IterationBatch, slot: usize) -> bool {
        let plan = attention_plan(&self.resolved, &self.input(batch));
        match slot {
            0 => plan.append_rows > 0,
            1 => plan.output_rows > 0,
            2 => plan.attention_rows > 0 && !plan.prefill_config,
            _ => plan.attention_rows > 0 && plan.prefill_config,
        }
    }
    fn slot_launches(&self, batch: &IterationBatch, slot: usize) -> Option<OpLaunches> {
        let plan = attention_plan(&self.resolved, &self.input(batch));
        (slot >= 2).then(|| {
            let contexts: Vec<u32> = plan.context_groups.iter().filter(|(rows, _)| *rows > 0).map(|&(_, context_len)| context_len).collect();
            let launch = |context_len| SparseGqaPagedAttentionKernelInput { num_rows: plan.attention_rows, context_len };
            match contexts[..] {
                [context_len] => OpLaunches::of([launch(context_len)]),
                _ => OpLaunches::of([launch(contexts.into_iter().max().unwrap_or(0))]).priced_by("one launch, the mean of its rows' context groups weighted by rows"),
            }
        })
    }
}
