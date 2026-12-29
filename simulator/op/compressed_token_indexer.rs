//! Token indexer over compressed KV: each row scores the index keys it can see and takes the top-k, optionally through candidate blocks.
//! Each engine's implementation wraps one composite L2 op: vLLM → `PagedTokenIndexerOp`, DeepInfer → `ChunkedTokenIndexerOp`.

use crate::compound::chunked_token_indexer::{ChunkWork, DecodeWork, ChunkedTokenIndexerOpResolved, chunk_plan, decode_work};
pub use crate::compound::paged_token_indexer::CandidateRole;
use crate::compound::paged_token_indexer::{PagedTokenIndexerOp, PagedTokenIndexerOpConfig, PagedTokenIndexerOpInput, runs_cooperative};
use crate::compound::chunked_token_indexer::{
    ChunkedTokenIndexerOp, ChunkedTokenIndexerOpConfig, ChunkedTokenIndexerOpInput,
};
use kernel::bridge::DType;
use kernel::kernels::{
    CandidateBlockMaskSpec, CandidateBlockMaxKernelInput, CandidateBlockMaxSpec, CandidateBlockTopkSpec, DeepSelectTopkKernelInput, DeepSelectTopkSpec, DsaMqaLogitsPrefillSpec, DsaPagedMqaLogitsDecodeKernelInput,
    DsaPagedMqaLogitsDecodeSpec, DsaTopkPrefillSpec, SparseIndexerTopkSpec, ElementwiseKernelInput, ElementwiseSpec, MqaLogitsPrefillChunkKernelInput, MqaLogitsPrefillChunkSpec, PagedMqaLogitsMetadataKernelInput,
    SparseMqaLogitsDecodeKernelInput, SparseMqaLogitsDecodeMetadataKernelInput, SparseMqaLogitsMetadataKernelInput, SparseMqaLogitsPrefillKernelInput,
};
use kernel::{BackendDefaults, BuildError, CacheProbe, CostNode, CostTreeBuilder, Dim, Evaluator, PerfApiBridge, SlotInput};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::{BuiltOp, CandidateBlocks, OpDescription, OpLaunches};

/// Indexer geometry.
#[derive(Clone, Debug)]
pub struct CompressedTokenIndexer {
    pub heads: Dim,
    pub head_dim: Dim,
    pub top_k: u32,
    pub compress_ratio: u32,
    pub candidate: CandidateRole,
    pub max_model_len: u32,
}

/// DeepInfer's extra inputs: candidate-block geometry, whether this layer builds the step's schedule, rows per decode request, KV page
/// size.
#[derive(Clone, Debug)]
pub struct ChunkedIndexerSchedule {
    pub candidate_topk_blocks: u32,
    pub candidate_block_size: u32,
    pub builds_candidate_schedule: bool,
    pub builds_paged_schedule: bool,
    pub decode_rows_per_request: u32,
    pub kv_page_tokens: u32,
}

/// Prefill requests (query rows, context including the query), and the KV that already exists before each decode row.
fn split_requests(batch: &IterationBatch) -> (Vec<(u32, u32)>, Vec<u32>) {
    let prefill = batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| (append, prefix + append)).collect();
    let decode = batch.decode_requests.iter()
        .flat_map(|request| (0..request.query_len).map(|row| request.kv_len - request.query_len + row))
        .collect();
    (prefill, decode)
}

fn index_output(name: &str, query: Tensor, top_k: u32) -> NewOutput {
    // Indices are int32, which the Sim's DType lacks; Fp32 stands in for the 4 bytes.
    NewOutput { name: format!("{name}.topk_index"), shape: vec![dsl::tensor_info(query).shape[0].clone(), Extent::Fixed(top_k.into())], dtype: DType::Fp32 }
}

/// vLLM's indexer: prefill gathers keys, scores and takes the top-k per request; decode scores the paged cache, then top-k. query [rows,
/// heads·head_dim] is quantized with RoPE applied, weights are per head. Returns top-k indices [rows, top_k]. index_page_keys: keys per
/// page.
pub fn paged_token_indexer(name: &str, query: Tensor, weights: Tensor, indexer: &CompressedTokenIndexer, index_page_keys: u32,
    candidate_blocks: CandidateBlocks) -> Tensor {
    let description = PagedTokenIndexerOpDescription {
        config: PagedTokenIndexerOpConfig {
            gpu_name: dsl::gpu_name(),
            compress_ratio: indexer.compress_ratio,
            num_heads: indexer.heads.clone(),
            head_dim: indexer.head_dim.clone(),
            index_topk: indexer.top_k,
            page_block_size: index_page_keys,
            max_model_len: indexer.max_model_len,
            candidate: indexer.candidate,
            candidate_blocks,
            logits_prefill_backends: Vec::new(),
            logits_decode_backends: Vec::new(),
            topk_prefill_backends: Vec::new(),
            topk_decode_backends: Vec::new(),
            elementwise_backends: Vec::new(),
            candidate_topk_backends: Vec::new(),
            candidate_mask_backends: Vec::new(),
        },
    };
    dsl::record_op(name, Box::new(description), vec![query, weights], vec![index_output(name, query, indexer.top_k)], vec![])[0]
}

struct PagedTokenIndexerOpDescription {
    config: PagedTokenIndexerOpConfig,
}

impl OpDescription for PagedTokenIndexerOpDescription {
    fn fold_key(&self) -> String {
        format!("paged_token_indexer {:?}", self.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.logits_prefill_backends = backend_defaults.backends_for::<DsaMqaLogitsPrefillSpec>(call_name, Some(DType::Fp8E4m3))?;
        config.logits_decode_backends = backend_defaults.backends_for::<DsaPagedMqaLogitsDecodeSpec>(call_name, Some(DType::Fp8E4m3))?;
        config.topk_prefill_backends = backend_defaults.backends_for::<DsaTopkPrefillSpec>(call_name, None)?;
        config.topk_decode_backends = backend_defaults.backends_for::<SparseIndexerTopkSpec>(call_name, None)?;
        config.elementwise_backends = backend_defaults.backends_for::<ElementwiseSpec>(call_name, None)?;
        match config.candidate {
            CandidateRole::None => {}
            CandidateRole::Writer => config.candidate_topk_backends = backend_defaults.backends_for::<CandidateBlockTopkSpec>(call_name, None)?,
            CandidateRole::Consumer => config.candidate_mask_backends = backend_defaults.backends_for::<CandidateBlockMaskSpec>(call_name, None)?,
        }
        Ok(Box::new(BuiltPagedTokenIndexerOp { op: PagedTokenIndexerOp::build(name, PagedTokenIndexerOp::resolve(&config), bridge)? }))
    }
}

struct BuiltPagedTokenIndexerOp {
    op: PagedTokenIndexerOp,
}

impl BuiltPagedTokenIndexerOp {
    /// Launches of each slot, in the order `PagedTokenIndexerOp::compile` creates slots; empty means no launch.
    fn launches(&self, batch: &IterationBatch) -> Vec<OpLaunches> {
        let (prefill_query_context_pairs, decode_kv_lens) = split_requests(batch);
        let work = self.op.work(&PagedTokenIndexerOpInput { prefill_query_context_pairs, decode_kv_lens });
        let copy = |input: ElementwiseKernelInput| OpLaunches::of((input.num_tokens > 0).then_some(input));
        let mut slots = vec![
            copy(work.prefill_k_gather),
            OpLaunches::of(work.prefill_logits),
            OpLaunches::of(work.prefill_topk),
            OpLaunches::of(work.decode_logits),
        ];
        slots.extend(self.op.candidates.as_ref().map(|kernels| {
            let prefill = work.candidates.prefill.iter().map(|&call| (call.into(), Some(kernels.prefill_config())));
            let decode = work.candidates.decode.map(|call| (call.into(), None));
            OpLaunches::on_kernels(prefill.chain(decode))
        }));
        slots.push(OpLaunches::on_kernels(work.decode_topk.map(|topk| {
            let cooperative = runs_cooperative(&topk).then(|| self.op.decode_topk_cooperative.describe_config());
            (topk.into(), cooperative)
        })));
        slots
    }
}

impl BuiltOp for BuiltPagedTokenIndexerOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.op.compile(builder)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = if active {
            let (prefill_query_context_pairs, decode_kv_lens) = split_requests(batch);
            PagedTokenIndexerOpInput { prefill_query_context_pairs, decode_kv_lens }
        } else {
            // Not executed: for empty input this composite op writes zero in every slot without timing; Inputs record an empty step.
            PagedTokenIndexerOpInput::default()
        };
        self.op.eval(&input, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, slot: usize) -> bool {
        !self.launches(batch)[slot].inputs.is_empty()
    }
    fn slot_launches(&self, batch: &IterationBatch, slot: usize) -> Option<OpLaunches> {
        Some(self.launches(batch).swap_remove(slot))
    }
}

/// DeepInfer's indexer: prefill rows are chunked across requests for scoring (candidate layers score sparsely); decode has rows_per_request
/// rows per request. decode_rows is the rows the decode part launches (padded under a graph). Returns each row's top-k indices.
pub fn chunked_token_indexer(name: &str, query: Tensor, weights: Tensor, indexer: &CompressedTokenIndexer, schedule: &ChunkedIndexerSchedule,
    decode_rows: RowCountSource) -> Tensor {
    let description = ChunkedTokenIndexerOpDescription {
        config: ChunkedTokenIndexerOpConfig {
            gpu_name: dsl::gpu_name(),
            compress_ratio: indexer.compress_ratio,
            num_heads: indexer.heads.clone(),
            head_dim: indexer.head_dim.clone(),
            index_topk: indexer.top_k,
            candidate: indexer.candidate,
            candidate_metadata: schedule.builds_candidate_schedule,
            candidate_topk_blocks: schedule.candidate_topk_blocks,
            candidate_block_size: schedule.candidate_block_size,
            max_model_len: indexer.max_model_len,
            logits_backends: Vec::new(),
            candidate_block_max_backends: Vec::new(),
            topk_backends: Vec::new(),
            decode_logits_backends: Vec::new(),
            paged_metadata: schedule.builds_paged_schedule,
            decode_next_n: schedule.decode_rows_per_request,
            block_size: schedule.kv_page_tokens,
        },
        decode_rows,
    };
    dsl::record_op(name, Box::new(description), vec![query, weights], vec![index_output(name, query, indexer.top_k)], vec![])[0]
}

struct ChunkedTokenIndexerOpDescription {
    config: ChunkedTokenIndexerOpConfig,
    decode_rows: RowCountSource,
}

impl OpDescription for ChunkedTokenIndexerOpDescription {
    fn fold_key(&self) -> String {
        format!("chunked_token_indexer {:?} decode_rows={:?}", self.config, self.decode_rows)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        // Scoring and its schedule are one set of kernels and use the scoring kind's entry.
        config.logits_backends = backend_defaults.backends_for::<MqaLogitsPrefillChunkSpec>(call_name, None)?;
        config.candidate_block_max_backends = backend_defaults.backends_for::<CandidateBlockMaxSpec>(call_name, None)?;
        config.topk_backends = backend_defaults.backends_for::<DeepSelectTopkSpec>(call_name, None)?;
        config.decode_logits_backends = backend_defaults.backends_for::<DsaPagedMqaLogitsDecodeSpec>(call_name, None)?;
        let shape = ChunkedTokenIndexerOp::resolve(&config);
        Ok(Box::new(BuiltChunkedTokenIndexerOp {
            op: ChunkedTokenIndexerOp::build(name, shape.clone(), bridge)?,
            shape,
            decode_rows: self.decode_rows,
        }))
    }
}

struct BuiltChunkedTokenIndexerOp {
    op: ChunkedTokenIndexerOp,
    shape: ChunkedTokenIndexerOpResolved,
    decode_rows: RowCountSource,
}

impl BuiltChunkedTokenIndexerOp {
    /// Each slot's launches, in `ChunkedTokenIndexerOp::compile`'s slot order; empty means none. Prefill has one per chunk, decode
    /// one.
    fn launches(&self, batch: &IterationBatch) -> Vec<Vec<SlotInput>> {
        let (prefill_query_context_pairs, decode_kv_lens) = split_requests(batch);
        let input = ChunkedTokenIndexerOpInput { prefill_query_context_pairs, decode_kv_lens, decode_rows: batch.resolve_row_count(self.decode_rows) };
        let (op, shape) = (&self.op, &self.shape);
        let chunks: Vec<ChunkWork> = chunk_plan(&input.prefill_query_context_pairs, shape.chunk_rows).iter()
            .map(|pieces| ChunkWork::new(pieces, shape.compress_ratio, shape.candidate_tokens))
            .collect();
        let decode = decode_work(&input, shape);
        let block = shape.candidate_block.max(1);
        let mut slots: Vec<Vec<SlotInput>> = Vec::new();
        let mut prefill = |present: bool, launch: &dyn Fn(&ChunkWork) -> SlotInput| slots.extend(present.then(|| chunks.iter().map(launch).collect()));
        prefill(op.dense_logits.is_some(), &|chunk| MqaLogitsPrefillChunkKernelInput { num_queries: chunk.rows, context_len: chunk.context }.into());
        prefill(op.sparse_metadata.is_some(), &|chunk| SparseMqaLogitsMetadataKernelInput { num_queries: chunk.rows, context_len: chunk.context }.into());
        prefill(op.sparse_logits.is_some(), &|chunk| SparseMqaLogitsPrefillKernelInput { num_queries: chunk.rows, context_len: chunk.context }.into());
        prefill(op.candidate_block_max.is_some(), &|chunk| CandidateBlockMaxKernelInput { num_queries: chunk.rows, context_len: chunk.context }.into());
        prefill(op.candidate_topk.is_some(), &|chunk| DeepSelectTopkKernelInput { num_rows: chunk.rows, row_len: chunk.row_len.div_ceil(block) }.into());
        prefill(true, &|chunk| DeepSelectTopkKernelInput { num_rows: chunk.rows, row_len: chunk.row_len }.into());
        let mut decode = |present: bool, launch: &dyn Fn(&DecodeWork) -> SlotInput| slots.extend(present.then(|| decode.iter().map(launch).collect()));
        decode(op.decode_metadata.is_some(), &|work| PagedMqaLogitsMetadataKernelInput { batch_size: work.requests }.into());
        decode(op.decode_logits.is_some(), &|work| DsaPagedMqaLogitsDecodeKernelInput { batch_size: work.requests, context_len: work.keys }.into());
        decode(op.decode_sparse_metadata.is_some(), &|work| SparseMqaLogitsDecodeMetadataKernelInput { batch_size: work.requests, context_len: work.keys }.into());
        decode(op.decode_sparse_logits.is_some(), &|work| SparseMqaLogitsDecodeKernelInput { batch_size: work.requests, context_len: work.keys }.into());
        decode(op.decode_candidate_block_max.is_some(), &|work| CandidateBlockMaxKernelInput { num_queries: work.rows, context_len: work.context }.into());
        decode(op.decode_candidate_topk.is_some(), &|work| DeepSelectTopkKernelInput { num_rows: work.rows, row_len: work.keys.div_ceil(block) }.into());
        decode(true, &|work| DeepSelectTopkKernelInput { num_rows: work.rows, row_len: work.row_len }.into());
        slots
    }
}

impl BuiltOp for BuiltChunkedTokenIndexerOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.op.compile(builder)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = if active {
            let (prefill_query_context_pairs, decode_kv_lens) = split_requests(batch);
            ChunkedTokenIndexerOpInput { prefill_query_context_pairs, decode_kv_lens, decode_rows: batch.resolve_row_count(self.decode_rows) }
        } else {
            // Not executed: for empty input this composite op writes zero in every slot without timing; Inputs record an empty step.
            ChunkedTokenIndexerOpInput::default()
        };
        self.op.eval(&input, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, slot: usize) -> bool {
        !self.launches(batch)[slot].is_empty()
    }
    fn slot_launches(&self, batch: &IterationBatch, slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of(self.launches(batch).swap_remove(slot)))
    }
}
