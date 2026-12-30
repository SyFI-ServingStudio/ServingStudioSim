//! Builds the batches `forward` runs on from one iteration's input. The engine rules are all here: graph padding, the even split over TP
//! ranks, which top-k kernel runs, whether ShardQ applies, the draft's batch.

use model_shared::iterwise::sorted_capture_sizes;
use contract::{SpeculativeArchGroupInput, SpeculativeArchInput};
use crate::config::{KimiDsparkCfg, KimiK31ModelCfg, KimiK31Parallel, SHARED_STREAM_TOKENS};
use kernel::kernels::sparse_indexer_topk::COOPERATIVE_MAX_ROWS;
use language::batch::{fits_capture, BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};
use language::query_shard::QueryShardRule;

/// One per DP group: token_count is the real rows, padded_token_count the rows that enter attention (padded, then rounded up to TP).
pub const ATTENTION_GROUPS: &str = "attention_groups";
/// One per TP rank of a DP group (sequence parallel; all groups pad to the same rows, so one partition serves them all).
pub const TENSOR_PARALLEL_RANKS: &str = "tensor_parallel_ranks";
/// One per EP rank (sequence parallel).
pub const EXPERT_RANKS: &str = "expert_ranks";
/// One draft batch per DP group.
pub const DRAFT: &str = "draft";
/// In a DP group's batch: the prefill chunks this rank gets (all of the group's without ShardQ), and whether the iteration uses ShardQ.
pub use language::query_shard::{shard_q, PREFILL_SHARE};

/// Row counts in a DP group's batch.
pub const PREFILL_TOKENS: RowCountSource = RowCountSource::Named("prefill_tokens");
pub const PREFILL_REQUESTS: RowCountSource = RowCountSource::Named("prefill_requests");
/// Rows that need logits: every verify row, plus one per prefill chunk.
pub const LOGITS_ROWS: RowCountSource = RowCountSource::Named("logits_rows");
/// In the draft batch: rows the target computed in this step (written to the draft's KV), and those plus the draft block's rows.
pub const CONTEXT_ROWS: RowCountSource = RowCountSource::Named("context_rows");
pub const CONTEXT_AND_BLOCK_ROWS: RowCountSource = RowCountSource::Named("context_and_block_rows");
/// Row counts the batches built here give (some only the named batch they are counted on).
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    PREFILL_TOKENS, PREFILL_REQUESTS, LOGITS_ROWS, CONTEXT_ROWS, CONTEXT_AND_BLOCK_ROWS,
];

const SHARED_EXPERTS_ON_AUX_STREAM: &str = "shared_experts_on_aux_stream";
const COOPERATIVE_TOPK: &str = "cooperative_topk";
const PERSISTENT_TOPK: &str = "persistent_topk";
const GRAPH_TOPK: &str = "graph_topk";

/// The shared experts run on the aux stream beside the routed experts (at most [`SHARED_STREAM_TOKENS`] rows).
pub fn shared_experts_on_aux_stream() -> BatchPredicate {
    BatchPredicate::flag(SHARED_EXPERTS_ON_AUX_STREAM)
}

pub fn cooperative_topk() -> BatchPredicate {
    BatchPredicate::flag(COOPERATIVE_TOPK)
}

pub fn persistent_topk() -> BatchPredicate {
    BatchPredicate::flag(PERSISTENT_TOPK)
}

pub fn graph_topk() -> BatchPredicate {
    BatchPredicate::flag(GRAPH_TOPK)
}

pub fn has_rows(row_count_source: RowCountSource) -> BatchPredicate {
    BatchPredicate::row_count_at_most(row_count_source, 0).negated()
}

/// Deployment parameters the batches are built from.
pub struct BatchRules {
    pub tp_size: u32,
    pub dp_size: u32,
    pub draft_tokens: u32,
    pub max_model_len: u32,
    /// Ascending, no duplicates.
    pub capture_sizes: Vec<u32>,
    pub index_topk: u32,
    /// `attention_config.sparse_mla_shard_q_min_tokens`.
    pub shard_q_min_tokens: u32,
    /// The draft's block length per request.
    pub draft_block: u32,
}

impl BatchRules {
    pub fn new(model: &KimiK31ModelCfg, draft: &KimiDsparkCfg, parallel: &KimiK31Parallel) -> Self {
        BatchRules {
            tp_size: u32::from(parallel.tp_size),
            dp_size: u32::from(parallel.dp_size),
            draft_tokens: parallel.draft_tokens,
            max_model_len: parallel.max_model_len,
            capture_sizes: sorted_capture_sizes(&parallel.cudagraph_capture_sizes),
            index_topk: model.index_topk,
            shard_q_min_tokens: parallel.shard_q_min_tokens,
            draft_block: draft.block_size,
        }
    }

    /// Rows the engine launches per decode request; kernels launched per request keep this width even when a request verifies fewer rows.
    pub fn verify_width(&self) -> u32 {
        self.draft_tokens + 1
    }

    /// Checks the input and builds this iteration's batch.
    pub fn iteration_batch(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        if input.draft_tokens != self.draft_tokens {
            return Err(format!("built for {} draft tokens, got {}", self.draft_tokens, input.draft_tokens));
        }
        if input.groups.len() != self.dp_size as usize {
            return Err(format!("expected {} attention DP groups, got {}", self.dp_size, input.groups.len()));
        }
        for (index, group) in input.groups.iter().enumerate() {
            self.check_group(group).map_err(|reason| format!("group {index}: {reason}"))?;
        }
        if input.groups.iter().all(|group| group.batch_tokens == 0) {
            return Err("an iteration must carry at least one token".into());
        }
        // Every group pads to the busiest group's capture size; above the largest capture size, the busiest group's real rows are used.
        let padded_rows = input.groups.iter()
            .map(|group| IterationBatch { token_count: group.batch_tokens, ..Default::default() }.with_graph_padding(&self.capture_sizes).padded_token_count)
            .max().unwrap_or(0);
        // Sequence parallelism splits a group's rows evenly over the TP ranks; with TP only, every rank has all the rows.
        let sequence_parallel = self.dp_size > 1;
        let group_rows = if sequence_parallel { padded_rows.div_ceil(self.tp_size) * self.tp_size } else { padded_rows };
        let rows_per_gpu = if sequence_parallel { group_rows / self.tp_size } else { group_rows };
        // If one group has prefill or a verify clipped at the model limit, every group runs the piecewise graph with eager attention.
        let replays_full_graph = input.groups.iter()
            .all(|group| group.prefill_chunk_pairs.is_empty() && group.decode_requests.iter().all(|request| request.query_len == self.verify_width())
                && fits_capture(&self.capture_sizes, group.batch_tokens));

        let attention_groups = input.groups.iter().map(|group| self.attention_batch(group, group_rows, replays_full_graph)).collect();
        let draft = input.groups.iter().map(|group| self.draft_batch(group)).collect();
        let gpu_batch = IterationBatch { token_count: rows_per_gpu, padded_token_count: rows_per_gpu, replays_full_graph, ..Default::default() };
        let mut batch = gpu_batch.clone()
            .with_named_batch(ATTENTION_GROUPS, partition(attention_groups))
            .with_named_batch(DRAFT, partition(draft))
            .with_flag(SHARED_EXPERTS_ON_AUX_STREAM, rows_per_gpu <= SHARED_STREAM_TOKENS);
        if sequence_parallel {
            batch = batch
                .with_named_batch(TENSOR_PARALLEL_RANKS, partition(vec![gpu_batch.clone(); self.tp_size as usize]))
                .with_named_batch(EXPERT_RANKS, IterationBatch {
                    // The rows that go to experts; padding rows do not.
                    token_count: input.groups.iter().map(|group| group.batch_tokens).sum(),
                    ..partition(vec![gpu_batch; (self.tp_size * self.dp_size) as usize])
                });
        }
        Ok(batch)
    }

    fn check_group(&self, group: &SpeculativeArchGroupInput) -> Result<(), String> {
        for &(prefix_tokens, appended_tokens) in &group.prefill_chunk_pairs {
            if appended_tokens == 0 {
                return Err("a prefill chunk appends no tokens".into());
            }
            let context = prefix_tokens + appended_tokens;
            if context > self.max_model_len {
                return Err(format!("context {context} exceeds max_model_len"));
            }
        }
        if let Some(request) = group.decode_requests.iter().find(|request| !(1..=self.max_model_len).contains(&request.kv_len)) {
            return Err(format!("decode context {} out of range", request.kv_len));
        }
        let rows = group.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).sum::<u32>()
            + group.decode_requests.iter().map(|request| request.query_len).sum::<u32>();
        if rows != group.batch_tokens {
            return Err(format!("batch_tokens {} != rows {rows}", group.batch_tokens));
        }
        Ok(())
    }

    fn attention_batch(&self, group: &SpeculativeArchGroupInput, group_rows: u32, replays_full_graph: bool) -> IterationBatch {
        let mut batch = IterationBatch::from_speculative_group(group);
        batch.padded_token_count = group_rows;
        let logits_rows = batch.decode_row_count() + batch.prefill_chunk_pairs.len() as u32;
        if replays_full_graph {
            batch = batch.with_whole_graph_replay(self.verify_width());
        }
        let prefill_tokens = batch.prefill_token_count();
        let prefill_requests = batch.prefill_chunk_pairs.len() as u32;
        // vLLM `indexer_topk.py` picks the kernel by launched verify rows; a graph replays persistent top-k at its capture's max_seq_len.
        let verify_rows = batch.decode_request_count() * self.verify_width();
        let above_cooperative = verify_rows > COOPERATIVE_MAX_ROWS;
        QueryShardRule { tp_size: self.tp_size, index_topk: self.index_topk, min_prefill_tokens: self.shard_q_min_tokens, max_decode_rows: self.verify_width() }.attach_share_and_rows(batch)
            .with_row_count("prefill_tokens", prefill_tokens)
            .with_row_count("prefill_requests", prefill_requests)
            .with_row_count("logits_rows", logits_rows)
            .with_flag(COOPERATIVE_TOPK, verify_rows > 0 && !above_cooperative)
            .with_flag(PERSISTENT_TOPK, above_cooperative && !replays_full_graph)
            .with_flag(GRAPH_TOPK, above_cooperative && replays_full_graph)
    }

    /// Every request, prefill requests too, drafts a whole block; kv_len is the target's context after this step.
    fn draft_batch(&self, group: &SpeculativeArchGroupInput) -> IterationBatch {
        let contexts = group.prefill_chunk_pairs.iter().map(|&(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens)
            .chain(group.decode_requests.iter().map(|request| request.kv_len));
        let decode_requests: Vec<DecodeRequest> = contexts.map(|kv_len| DecodeRequest { kv_len, query_len: self.draft_block, committed_rows: 0 }).collect();
        let request_count = decode_requests.len() as u32;
        let block_rows = request_count * self.draft_block;
        IterationBatch { token_count: block_rows, padded_token_count: block_rows, request_count, decode_requests, ..Default::default() }
            .with_row_count("context_rows", group.batch_tokens)
            .with_row_count("context_and_block_rows", group.batch_tokens + block_rows)
    }
}

/// One way to split the rows over ranks. Only `rank_batches` is meaningful: the parts share the same tokens and do not add up to the
/// iteration's rows, so `from_rank_batches`, which sums them, is not used.
fn partition(rank_batches: Vec<IterationBatch>) -> IterationBatch {
    IterationBatch { rank_batches, ..Default::default() }
}
