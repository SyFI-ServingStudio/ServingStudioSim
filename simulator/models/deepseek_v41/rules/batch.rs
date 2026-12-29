//! Engine rules → this iteration's batch. The model holds no engine rules: padding, bounded replay, the deferred back pass and dummy
//! rows on empty ranks are worked out here into named batches, named row counts and predicates.
//!
//! The batch tree (TP has one group of requests; under DP every node also has `rank_batches`, one per rank):
//!
//! ```text
//! whole iteration       rows of the layers before the cut (of all layers without replay)
//! ├─ DRAFT              (speculation) the draft model's rows, and row counts of this step's sampling and bookkeeping
//! └─ LATE               rows of the cut layer and later: the last window rows of each request under replay, else the same rows
//!    └─ EVERY_ROW       (cut layer only) the rows before the cut: the cut layer writes their KV, then gathers the rows to keep
//! ```
//!
//! The rules are normalization functions in `config`, `data_parallel`, `dspark`, `deepinfer_dflash`; their results become batches here.

use contract::{SpeculativeArchInput, UnifiedArchInput};
use crate::kv_layout::{DeepseekV41KvGroups, KV_BLOCK_SIZE, SWA_BLOCK_SIZE};
use crate::rules::data_parallel::{DpStep, normalize_ranks};
use crate::rules::deepinfer_dflash::normalize_dp_dspark_input;
use crate::rules::dspark::{PlumbingShape, normalize_dspark_input};
use crate::rules::vllm::{
    BoundedReplay, DeepseekV41AttentionInput, DeepseekV41CudaGraphs, DeepseekV41Step, LayerInput, NormalizedInput, group_back_pairs, normalize_step, MAX_NUM_SEQS,
};
use language::batch::{BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};

/// Rows of the cut layer and the layers after it.
pub const LATE: &str = "late_layers";
/// Rows of the draft model; request_count is the draft graph's requests, padding included.
pub const DRAFT: &str = "draft";
/// Inside LATE: the rows before the cut.
pub const EVERY_ROW: &str = "every_row";

// ───── Predicates on a set of rows ─────

/// There are rows to run. A deferred back pass without a stash, or a step that is only a back pass, leaves one side of the cut empty.
pub const RUNS: &str = "runs";
/// A small batch's FULL graph: the mHC coefficients are computed on a side stream.
pub const MHC_OVERLAP: &str = "mhc_overlap";
/// Attention's aux stream is on (FULL graph).
pub const AUX_STREAM: &str = "aux_stream";
pub const HAS_DECODE: &str = "has_decode";
/// This step splits at the cut (inline replay or deferred back pass).
pub const SPLITS_AT_CUT: &str = "splits_at_cut";
/// The replayed rows are written back into the whole batch (not when deferred).
pub const SCATTERS: &str = "scatters";

// ───── Named row counts ─────

/// Rows the decode launches cover: padded rows in the FULL graph, otherwise the real decode rows.
pub const DECODE_LAUNCH_ROWS: RowCountSource = RowCountSource::Named("decode_launch_rows");
/// Padded rows minus the prefill rows; 0 without decode.
pub const DECODE_SEGMENT_ROWS: RowCountSource = RowCountSource::Named("decode_segment_rows");
pub const PREFILL_ROWS: RowCountSource = RowCountSource::Named("prefill_rows");
/// Rows of the prefill and decode segments; without padding when there is only prefill.
pub const SEGMENT_ROWS: RowCountSource = RowCountSource::Named("segment_rows");
/// Keys read from the sliding-window cache, summed over the prefill requests.
pub const WINDOW_KEYS: RowCountSource = RowCountSource::Named("window_keys");
/// Row counts of the parts of the head.
pub const HEAD_POST_ROWS: RowCountSource = RowCountSource::Named("head_post_rows");
pub const HEAD_ROWS: RowCountSource = RowCountSource::Named("head_rows");
pub const LOGITS_ROWS: RowCountSource = RowCountSource::Named("logits_rows");

// ───── Named row counts of the DRAFT batch ─────

/// Rows the target scheduled this step (their draft KV is written).
pub const CONTEXT_ROWS: RowCountSource = RowCountSource::Named("context_rows");
/// Rows the target ran, padding included.
pub const TARGET_ROWS: RowCountSource = RowCountSource::Named("target_rows");
/// Rows the target produced logits for this step.
pub const SAMPLED_ROWS: RowCountSource = RowCountSource::Named("sampled_rows");
/// Equal to SAMPLED_ROWS when rejection sampling runs; 0 without decode requests.
pub const REJECTION_ROWS: RowCountSource = RowCountSource::Named("rejection_rows");
/// Requests that are resampled (the decode requests).
pub const RESAMPLED_REQUESTS: RowCountSource = RowCountSource::Named("resampled_requests");
/// This step's real requests.
pub const STEP_REQUESTS: RowCountSource = RowCountSource::Named("step_requests");
/// One start offset per request, plus one end.
pub const REQUEST_OFFSETS: RowCountSource = RowCountSource::Named("request_offsets");
/// The token limit of a step, and the part of it that is unused.
pub const BATCH_CAPACITY_ROWS: RowCountSource = RowCountSource::Named("batch_capacity_rows");
pub const UNFILLED_ROWS: RowCountSource = RowCountSource::Named("unfilled_rows");
/// One token limit per KV group.
pub const KV_SLOT_ROWS: RowCountSource = RowCountSource::Named("kv_slot_rows");
/// The engine's request slots.
pub const SEQUENCE_SLOTS: RowCountSource = RowCountSource::Named("sequence_slots");
/// KV blocks held by all of this step's requests.
pub const BLOCK_TABLE_ENTRIES: RowCountSource = RowCountSource::Named("block_table_entries");
/// Row counts the batches built here give (some only the named batch they are counted on).
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    DECODE_LAUNCH_ROWS, DECODE_SEGMENT_ROWS, PREFILL_ROWS, SEGMENT_ROWS, WINDOW_KEYS, HEAD_POST_ROWS, HEAD_ROWS, LOGITS_ROWS, CONTEXT_ROWS,
    TARGET_ROWS, SAMPLED_ROWS, REJECTION_ROWS, RESAMPLED_REQUESTS, STEP_REQUESTS, REQUEST_OFFSETS, BATCH_CAPACITY_ROWS, UNFILLED_ROWS,
    KV_SLOT_ROWS, SEQUENCE_SLOTS, BLOCK_TABLE_ENTRIES, RowCountSource::Named("stored_keys_ratio1"),
    RowCountSource::Named("stored_keys_ratio2"), RowCountSource::Named("loaded_keys_ratio1"), RowCountSource::Named("loaded_keys_ratio2"),
];

/// Compressed KV entries written this step: a prefill chunk writes those it completes (at least one), a decode row one if it completes it.
pub fn stored_keys(compress_ratio: u32) -> RowCountSource {
    RowCountSource::Named(if compress_ratio == 2 { "stored_keys_ratio2" } else { "stored_keys_ratio1" })
}

/// Compressed KV entries in the prefill requests' contexts.
pub fn loaded_keys(compress_ratio: u32) -> RowCountSource {
    RowCountSource::Named(if compress_ratio == 2 { "loaded_keys_ratio2" } else { "loaded_keys_ratio1" })
}

pub fn has_rows(source: RowCountSource) -> BatchPredicate {
    BatchPredicate::row_count_at_most(source, 0).negated()
}

/// Number of KV cache groups: all of them, and the draft's among them.
#[derive(Clone, Copy, Debug)]
pub struct DraftGroups {
    pub(crate) kv: DeepseekV41KvGroups,
    pub draft_kv: u32,
}

/// Batch rules for speculation. `BatchRules::graphs` is then built for the verify width.
pub struct SpeculationRules {
    pub draft_tokens: u32,
    pub kv_groups: DraftGroups,
    pub max_num_batched_tokens: u32,
    /// Sizes of DeepInfer's target graph and draft graph; for vLLM both kinds are in `graphs`.
    pub deepinfer_graphs: Option<(Vec<u32>, Vec<u32>)>,
}

/// One rank's draft and sampling.
struct DraftStep<'a> {
    layer: &'a LayerInput,
    context_rows: u32,
    resampled_requests: u32,
    shape: &'a PlumbingShape,
}

/// The deployment's batch rules.
pub struct BatchRules {
    /// Number of DP ranks; None means one group of requests (TP).
    pub data_parallel: Option<u32>,
    pub graphs: DeepseekV41CudaGraphs,
    pub max_model_len: u32,
    pub sliding_window: u32,
    pub replay: Option<BoundedReplay>,
    pub speculation: Option<SpeculationRules>,
}

/// One step as one rank sees it.
pub struct RankStep<'a> {
    pub full: &'a LayerInput,
    pub late: Option<&'a LayerInput>,
    pub deferred: bool,
    pub logits_rows: u32,
}

impl BatchRules {
    pub fn iteration_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        match self.data_parallel {
            None => {
                let step = DeepseekV41Step::from_unified(input, self.max_model_len)?;
                let back = group_back_pairs(input, self.max_model_len)?;
                // One row of logits per request; without speculation a decode request has one row.
                let normalized = normalize_step(&self.graphs, &step, 1, step.request_count(), self.replay.as_ref(), back.as_deref());
                Ok(self.tensor_parallel_batch(&normalized))
            }
            Some(ranks) => {
                let step = normalize_ranks(&self.graphs, input, ranks as usize, self.max_model_len, self.replay.as_ref())?;
                Ok(self.data_parallel_batch(&step))
            }
        }
    }

    /// A speculative step: the target verifies, then the draft runs.
    pub fn speculative_batch(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        let speculation = self.speculation.as_ref().expect("the deployment has no speculation");
        if self.data_parallel.is_none() {
            let (target, resampled_requests, draft, shape) = normalize_dspark_input(&self.graphs, input, speculation.draft_tokens, self.max_model_len, self.replay.as_ref())?;
            let layer = LayerInput { rows: draft.rows, scheduled_rows: draft.scheduled_rows, attention: draft.attention };
            let draft = self.draft(speculation, &DraftStep { layer: &layer, context_rows: draft.context_tokens, resampled_requests, shape: &shape });
            return Ok(self.tensor_parallel_batch(&target).with_named_batch(DRAFT, draft));
        }
        let (target, ranks, _) = normalize_dp_dspark_input(&self.graphs, speculation.deepinfer_graphs.as_ref(), input, speculation.draft_tokens, self.max_model_len, self.replay.as_ref())?;
        let drafts = ranks.iter().map(|rank| self.draft(speculation, &DraftStep {
            layer: &rank.layer,
            context_rows: rank.context_tokens,
            resampled_requests: rank.decode_requests,
            shape: &rank.plumbing,
        })).collect();
        Ok(self.data_parallel_batch(&target).with_named_batch(DRAFT, over_ranks(drafts)))
    }

    fn draft(&self, rules: &SpeculationRules, step: &DraftStep) -> IterationBatch {
        let (shape, kv) = (step.shape, rules.kv_groups.kv);
        let capacity = rules.max_num_batched_tokens;
        let block_table_entries = shape.contexts.iter().map(|&kv_len| kv.swa * kv_len.div_ceil(SWA_BLOCK_SIZE) + kv.full * kv_len.div_ceil(KV_BLOCK_SIZE) + kv.ring).sum();
        let mut batch = self.rows(step.layer);
        batch.request_count = shape.draft_requests;
        batch.named_row_counts.extend([
            // Every draft row produces base logits.
            ("head_post_rows", step.layer.rows),
            ("head_rows", step.layer.rows),
            ("logits_rows", step.layer.rows),
            ("context_rows", step.context_rows),
            ("target_rows", shape.padded_tokens),
            ("sampled_rows", shape.logits_rows),
            ("rejection_rows", if step.resampled_requests == 0 { 0 } else { shape.logits_rows }),
            ("resampled_requests", step.resampled_requests),
            ("step_requests", shape.requests),
            ("request_offsets", if shape.requests == 0 { 0 } else { shape.requests + 1 }),
            ("batch_capacity_rows", capacity),
            ("unfilled_rows", capacity.saturating_sub(shape.padded_tokens)),
            ("kv_slot_rows", (kv.swa + kv.full + kv.ring) * capacity),
            ("sequence_slots", MAX_NUM_SEQS),
            ("block_table_entries", block_table_entries),
        ]);
        batch
    }

    pub fn tensor_parallel_batch(&self, step: &NormalizedInput) -> IterationBatch {
        let rank = RankStep { full: &step.full, late: step.replay.as_ref(), deferred: step.deferred, logits_rows: step.logits_rows };
        self.front(&rank).with_named_batch(LATE, self.late(&rank))
    }

    pub(crate) fn data_parallel_batch(&self, step: &DpStep) -> IterationBatch {
        let ranks: Vec<RankStep> = step.full.ranks.iter().enumerate().map(|(rank, full)| RankStep {
            full,
            late: step.replay.as_ref().map(|late| &late.ranks[rank]),
            deferred: step.deferred,
            logits_rows: step.logits_rows[rank],
        }).collect();
        let late = over_ranks(ranks.iter().map(|rank| self.late(rank)).collect());
        over_ranks(ranks.iter().map(|rank| self.front(rank)).collect()).with_named_batch(LATE, late)
    }

    /// Rows before the cut, and the row counts of the parts of the head.
    fn front(&self, rank: &RankStep) -> IterationBatch {
        let post_rows = rank.late.map_or(rank.full.rows, |late| late.rows);
        let head_rows = if rank.deferred { post_rows } else { rank.full.rows };
        self.rows(rank.full)
            .with_flag(SCATTERS, rank.late.is_some() && !rank.deferred)
            .with_row_count("head_post_rows", post_rows)
            .with_row_count("head_rows", head_rows)
            .with_row_count("logits_rows", rank.logits_rows)
    }

    fn late(&self, rank: &RankStep) -> IterationBatch {
        self.rows(rank.late.unwrap_or(rank.full))
            .with_flag(SPLITS_AT_CUT, rank.late.is_some())
            .with_named_batch(EVERY_ROW, self.rows(rank.full))
    }

    /// Rows one set of layers runs.
    pub fn rows(&self, layer: &LayerInput) -> IterationBatch {
        let attention = &layer.attention;
        let pairs = &attention.prefill_query_context_pairs;
        let live_decode_rows = attention.decode_kv_lens.len() as u32;
        let prefill_rows: u32 = pairs.iter().map(|&(query, _)| query).sum();
        let stored = |ratio: u32| stored_key_count(attention, ratio);
        let loaded = |ratio: u32| pairs.iter().map(|&(_, context)| (context / ratio).max(1)).sum::<u32>();
        let decode_segment_rows = if live_decode_rows == 0 { 0 } else { layer.rows.saturating_sub(prefill_rows) };
        IterationBatch {
            token_count: layer.scheduled_rows,
            padded_token_count: layer.rows,
            request_count: pairs.len() as u32 + live_decode_rows,
            prefill_chunk_pairs: pairs.iter().map(|&(query, context)| (context - query, query)).collect(),
            // Each speculative verify row is an entry of its own: the decode segment flattens them to one row per request.
            decode_requests: attention.decode_kv_lens.iter().map(|&kv| DecodeRequest::single(kv + 1)).collect(),
            replays_full_graph: attention.full_graph,
            rank_batches: Vec::new(),
            named_batches: Vec::new(),
            query_shard: None,
            named_row_counts: vec![
                ("decode_launch_rows", if attention.full_graph { layer.rows } else { live_decode_rows }),
                ("decode_segment_rows", decode_segment_rows),
                ("segment_rows", prefill_rows + decode_segment_rows),
                ("prefill_rows", prefill_rows),
                ("window_keys", pairs.len() as u32 * self.sliding_window),
                ("stored_keys_ratio1", stored(1)),
                ("stored_keys_ratio2", stored(2)),
                ("loaded_keys_ratio1", loaded(1)),
                ("loaded_keys_ratio2", loaded(2)),
            ],
            flags: vec![
                (RUNS, layer.rows > 0),
                (MHC_OVERLAP, layer.rows > 0 && attention.mhc_overlap),
                (AUX_STREAM, attention.aux_stream_live),
                (HAS_DECODE, live_decode_rows > 0),
            ],
        }
    }
}

/// Keys written this step: one when the last of its `ratio` tokens is written. A decode row writes position kv, so it completes a key at
/// (kv + 1) % ratio == 0 (DeepInfer `compress_and_update_state_decode`: `abs_pos % compress_ratio == compress_ratio - 1`).
fn stored_key_count(attention: &DeepseekV41AttentionInput, ratio: u32) -> u32 {
    attention.prefill_query_context_pairs.iter().map(|&(query, context)| (context / ratio - (context - query) / ratio).max(1)).sum::<u32>()
        + attention.decode_kv_lens.iter().filter(|&&kv| (kv + 1) % ratio == 0).count() as u32
}

/// Joins the ranks' batches; the group runs when any rank has rows.
pub fn over_ranks(ranks: Vec<IterationBatch>) -> IterationBatch {
    let runs = ranks.iter().any(|rank| rank.flag(RUNS));
    IterationBatch::from_rank_batches(ranks).with_flag(RUNS, runs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Positions 6 and 7: at ratio 2 only position 7 completes a key, the pair (6, 7). A prefill of positions 0..=6 completes three.
    #[test]
    fn a_decode_row_stores_a_key_when_it_writes_the_last_of_its_tokens() {
        let decode = |kv| DeepseekV41AttentionInput { decode_kv_lens: vec![kv], ..Default::default() };
        assert_eq!((stored_key_count(&decode(6), 2), stored_key_count(&decode(7), 2)), (0, 1));
        assert_eq!((stored_key_count(&decode(6), 1), stored_key_count(&decode(7), 1)), (1, 1));
        let prefill = DeepseekV41AttentionInput { prefill_query_context_pairs: vec![(7, 7)], ..Default::default() };
        assert_eq!(stored_key_count(&prefill, 2), 3);
    }
}
