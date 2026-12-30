//! Engine rules: turn the scheduler's input into each iteration's batches (padding to capture sizes, short appends run as decode, even
//! split over ranks, which projection path runs, balanced decode for mixed-KV global attention). Model code only uses the names defined here.
//!
//! The batch tree:
//! ```text
//! whole iteration
//! ├─ rank_batches[g]      projection group g (an attention DP group): Tokens are real rows, PaddedTokens the padded rows
//! │  └─ DECODE_*          one generation launch, or up to three for mixed-KV global attention
//! └─ EXPERT_RANK          sequence parallel only. The busiest group determines PaddedTokens and real Tokens per EP rank
//!                         (vLLM marks padding rows `is_padding`, and the router gives them expert id -1)
//! ```

use contract::{SpeculativeArchInput, UnifiedArchInput, split_short_appends};
use crate::config::{ErgoParallel, ResidualLayout, TargetAttention};
use language::batch::{BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};
use model_shared::cuda_graphs::GraphMode;
use model_shared::dspark_draft::{busiest_rank_sampled_rows, context_in_window, logits_rows_per_request, with_draft_rows};

// ───── Batch names ─────
pub const EXPERT_RANK: &str = "expert_rank";
/// Global attention's decode: most requests share one launch; the longest one, and up to 3 next longest, each get a launch of their own.
pub const DECODE_MAIN: &str = "decode_main";
pub const DECODE_LONGEST: &str = "decode_longest";
pub const DECODE_LONG: &str = "decode_long";

// ───── Row counts of a group's batch ─────
/// Each rank's share of the padded rows: of a sequence-parallel residual, or those it routes
/// when the MoE kernel exchanges them.
pub const SHARD_ROWS: RowCountSource = RowCountSource::Named("shard_rows");
/// Real rows sent to experts per EP rank, excluding graph padding.
pub const ROUTED_ROWS: RowCountSource = RowCountSource::Named("routed_rows");
/// A shared and a routed expert result per row, reduced together during verification.
pub const PACKED_ROWS: RowCountSource = RowCountSource::Named("packed_rows");
/// Two paths for the QKV projection, chosen by a row threshold; the path not taken has 0 rows: all-gather (each rank's rows) then GEMM
/// (all rows), or one fused launch (all rows, padded to a multiple of the rank count).
pub const GATHERED_SHARD_ROWS: RowCountSource = RowCountSource::Named("gathered_shard_rows");
pub const GATHERED_ROWS: RowCountSource = RowCountSource::Named("gathered_rows");
pub const FUSED_GATHER_ROWS: RowCountSource = RowCountSource::Named("fused_gather_rows");
/// The output projection's two paths, chosen the same way: GEMM (all rows) then reduce-scatter (each rank's rows), or one fused launch.
pub const SCATTERED_ROWS: RowCountSource = RowCountSource::Named("scattered_rows");
pub const SCATTERED_SHARD_ROWS: RowCountSource = RowCountSource::Named("scattered_shard_rows");
pub const FUSED_SCATTER_ROWS: RowCountSource = RowCountSource::Named("fused_scatter_rows");
/// Sum of the prefill requests' cached prefixes.
pub const CACHED_PREFIX_ROWS: RowCountSource = RowCountSource::Named("cached_prefix_rows");
/// Rows that need logits: every decode verify row, plus one row per prefill request.
pub const LOGITS_ROWS: RowCountSource = RowCountSource::Named("logits_rows");
/// [`LOGITS_ROWS`] where the LM head and the gather of its logits run inside the CUDA graph: a decode-only step takes the graph's rows.
pub const GRAPH_LOGITS_ROWS: RowCountSource = RowCountSource::Named("graph_logits_rows");
/// Sampling is split over the group's ranks by batch: rows sampled and requests reported by the busiest rank.
pub const SAMPLED_ROWS: RowCountSource = RowCountSource::Named("sampled_rows");
pub const SAMPLED_REQUESTS: RowCountSource = RowCountSource::Named("sampled_requests");
/// Row counts the batches built here give (some only the named batch they are counted on).
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    SHARD_ROWS, ROUTED_ROWS, PACKED_ROWS, GATHERED_SHARD_ROWS, GATHERED_ROWS, FUSED_GATHER_ROWS, SCATTERED_ROWS, SCATTERED_SHARD_ROWS, FUSED_SCATTER_ROWS,
    CACHED_PREFIX_ROWS, LOGITS_ROWS, GRAPH_LOGITS_ROWS, SAMPLED_ROWS, SAMPLED_REQUESTS,
];

/// The current batch has rows (a group without requests, or a path not taken, writes zero throughout).
pub fn has_rows(rows: RowCountSource) -> BatchPredicate {
    BatchPredicate::row_count_at_most(rows, 0).negated()
}

/// The deployment numbers the batches depend on.
#[derive(Clone, Debug)]
pub struct BatchRules {
    pub parallel: ErgoParallel,
    pub draft_window: u32,
}

impl BatchRules {
    /// No speculation: one row per decode request.
    pub fn iterwise(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        self.iteration(input.groups.iter().map(IterationBatch::from_group).collect())
    }

    pub fn speculative(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        if input.draft_tokens != self.parallel.draft_tokens {
            return Err(format!("built for {} draft tokens, got {}", self.parallel.draft_tokens, input.draft_tokens));
        }
        self.iteration(input.groups.iter().map(IterationBatch::from_speculative_group).collect())
    }

    /// Rejects a wrong number of groups, invalid requests and an empty iteration.
    fn iteration(&self, groups: Vec<IterationBatch>) -> Result<IterationBatch, String> {
        let expected = usize::from(self.parallel.dp_size);
        if groups.len() != expected {
            return Err(format!("expected {expected} DP group(s), got {}", groups.len()));
        }
        for group in &groups {
            check_group(group, self.parallel.max_model_len)?;
        }
        if groups.iter().all(|group| group.token_count == 0) {
            return Err("an iteration must carry at least one token".into());
        }
        let verify_width = self.parallel.draft_tokens + 1;
        let groups: Vec<_> = groups.into_iter().map(|group| if group.token_count == 0 { IterationBatch::dummy_decode(verify_width) } else { group }).collect();
        let (mode, padded_rows) = self.graph(&groups, verify_width);
        let busiest = padded_rows.iter().copied().max().unwrap_or(0);
        // No row of a dummy batch, which has no request, goes to an expert.
        let busiest_routed = groups.iter().filter(|group| group.request_count > 0).map(|group| group.token_count).max().unwrap_or(0);
        let groups = groups.into_iter().zip(padded_rows).map(|(group, rows)| self.group(group, rows, mode)).collect();
        let per_rank = |rows: u32| rows.div_ceil(u32::from(self.parallel.tp_size));
        let expert_rank = IterationBatch { token_count: per_rank(busiest_routed), padded_token_count: per_rank(busiest), ..IterationBatch::default() };
        Ok(IterationBatch::from_rank_batches(groups).with_named_batch(EXPERT_RANK, expert_rank))
    }

    fn graph(&self, groups: &[IterationBatch], verify_width: u32) -> (GraphMode, Vec<u32>) {
        let graphs = &self.parallel.graphs;
        // A paged FP8 extend is a context launch even if every chunk has the verify width.
        if self.parallel.attention == TargetAttention::PagedFp8 && groups.iter().any(|g| !g.is_pure_decode()) {
            let busiest = groups.iter().map(|g| g.token_count).max().unwrap_or(0);
            return match graphs.piecewise_rows(busiest) {
                Some(rows) => (GraphMode::Piecewise, vec![rows; groups.len()]),
                None => (GraphMode::Eager, groups.iter().map(|g| g.token_count).collect()),
            };
        }
        let query_lens: Vec<Vec<u32>> = groups.iter().map(|group| {
            let prefills = group.prefill_chunk_pairs.iter().map(|&(_, append)| append);
            prefills.chain(group.decode_requests.iter().map(|request| request.query_len)).collect()
        }).collect();
        graphs.data_parallel_step(&query_lens, verify_width)
    }

    /// Only the target's decode attention runs the graph's padding requests.
    /// The draft and sampler use the original requests.
    fn attention_batch(&self, mut batch: IterationBatch, mode: GraphMode) -> IterationBatch {
        let width = self.parallel.draft_tokens + 1;
        let full = mode == GraphMode::Full;
        match self.parallel.attention {
            TargetAttention::PagedFp8 => {
                // Retain real query lengths, including a clipped final verify. Only the
                // generation kernel's price uses a fixed width of k + 1 queries.
                let rows = batch.decode_row_count();
                let decode = IterationBatch {
                    decode_requests: batch.decode_requests.clone(),
                    request_count: batch.decode_request_count().min(batch.request_count),
                    token_count: rows,
                    padded_token_count: if full { batch.padded_token_count } else { rows },
                    ..IterationBatch::default()
                };
                batch.with_named_batch(DECODE_MAIN, if full { decode.with_whole_graph_replay(width) } else { decode })
            }
            TargetAttention::MixedKv => {
                let (prefills, short_appends) = split_short_appends(&batch.prefill_chunk_pairs);
                batch.prefill_chunk_pairs = prefills;
                batch.decode_requests.extend(short_appends.into_iter().map(|context| DecodeRequest::single(context.max(width))));
                let contexts = if full && batch.is_pure_decode() {
                    batch.clone().with_whole_graph_replay(width).decode_kv_lens()
                } else {
                    batch.decode_kv_lens()
                };
                let launch = |contexts: Vec<u32>| {
                    let rows = contexts.len() as u32 * width;
                    IterationBatch { token_count: rows, padded_token_count: rows, decode_requests: contexts.into_iter().map(DecodeRequest::single).collect(), ..IterationBatch::default() }
                };
                let (main, longest, long) = split_balanced_decode(&contexts);
                let prefixes = batch.prefill_chunk_pairs.iter().fold(0_u32, |sum, &(prefix, _)| sum.saturating_add(prefix));
                batch
                    .with_row_count("cached_prefix_rows", prefixes)
                    .with_named_batch(DECODE_MAIN, launch(main))
                    .with_named_batch(DECODE_LONGEST, launch(longest))
                    .with_named_batch(DECODE_LONG, launch(long))
            }
        }
    }

    /// One projection group's step, padded to the selected graph.
    fn group(&self, mut batch: IterationBatch, padded_rows: u32, mode: GraphMode) -> IterationBatch {
        let parallel = &self.parallel;
        let ranks = u32::from(parallel.tp_size);
        let rows_per_request = logits_rows_per_request(&batch);
        let logits_rows = rows_per_request.iter().sum();
        let decodes_only = logits_rows > 0 && batch.prefill_chunk_pairs.is_empty();
        let draft_context = context_in_window(&batch, self.draft_window);

        batch.padded_token_count = padded_rows;
        let batch = self.attention_batch(batch, mode);
        let rows = batch.padded_token_count;
        let shard_rows = rows.div_ceil(ranks);
        let sampled_requests = if logits_rows == 0 { 0 } else { batch.request_count.div_ceil(ranks).max(1) };
        let batch = if parallel.layout() == ResidualLayout::Replicated {
            // Only the fused expert launch reads the real per-shard count. TP reductions carry padding.
            let routed = batch.token_count.div_ceil(ranks);
            batch
                .with_row_count("routed_rows", routed)
                .with_row_count("packed_rows", rows.saturating_mul(2))
        } else {
            let even_rows = shard_rows * ranks;
            let fuses_gather = ranks > 1 && rows > 0 && even_rows >= parallel.fused_ag_min_rows;
            let fuses_scatter = ranks > 1 && rows > 0 && rows >= parallel.fused_rs_min_rows;
            let taken = |path: bool, rows: u32| if path { rows } else { 0 };
            batch
                .with_row_count("gathered_shard_rows", taken(!fuses_gather, shard_rows))
                .with_row_count("gathered_rows", taken(!fuses_gather, rows))
                .with_row_count("fused_gather_rows", taken(fuses_gather, even_rows))
                .with_row_count("scattered_rows", taken(!fuses_scatter, rows))
                .with_row_count("scattered_shard_rows", taken(!fuses_scatter, shard_rows))
                .with_row_count("fused_scatter_rows", taken(fuses_scatter, rows))
        };
        let batch = batch
            .with_row_count("shard_rows", shard_rows)
            .with_row_count("logits_rows", logits_rows)
            .with_row_count("graph_logits_rows", if decodes_only { rows } else { logits_rows })
            .with_row_count("sampled_rows", busiest_rank_sampled_rows(rows_per_request, ranks))
            .with_row_count("sampled_requests", sampled_requests);
        with_draft_rows(batch, draft_context, parallel.draft_tokens, ranks)
    }
}

/// Checks one group's input.
fn check_group(batch: &IterationBatch, max_model_len: u32) -> Result<(), String> {
    for &(prefix, append) in &batch.prefill_chunk_pairs {
        if append == 0 {
            return Err("a prefill chunk appends no tokens".into());
        }
        prefix.checked_add(append).filter(|&context| context <= max_model_len)
            .ok_or_else(|| format!("prefill context {prefix} + {append} exceeds max_model_len"))?;
    }
    for request in &batch.decode_requests {
        if !(1..=max_model_len).contains(&request.kv_len) {
            return Err(format!("decode context {} out of range", request.kv_len));
        }
    }
    let rows = batch.prefill_token_count() + batch.decode_row_count();
    if rows != batch.token_count {
        return Err(format!("batch_tokens {} != prefill+decode rows {rows}", batch.token_count));
    }
    Ok(())
}

/// vLLM `flashinfer.py` balanced-decode thresholds for global attention.
pub const BALANCED_DECODE_MOVE: u64 = 2;

pub const BALANCED_DECODE_TIER0: usize = 1;

pub const BALANCED_DECODE_TIER1: usize = 3;

/// Split global decode request KV lengths into `(main, tier0, tier1)` matching
/// `vllm/v1/attention/backends/flashinfer.py::plan_balanced_decode`.
///
/// A row moves out of `main` when `seq_len > BALANCED_DECODE_MOVE * mean(seq_lens)`
/// (integer floor mean), capped at `(rows - 1) / BALANCED_DECODE_MOVE` and at
/// `BALANCED_DECODE_TIER0 + BALANCED_DECODE_TIER1 = 4` longest rows.
pub fn split_balanced_decode(kv_lens: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let n = kv_lens.len();
    if n < 3 {
        return (kv_lens.to_vec(), Vec::new(), Vec::new());
    }
    let sum: u64 = kv_lens.iter().map(|&x| u64::from(x)).sum();
    let max_move = ((n - 1) / (BALANCED_DECODE_MOVE as usize))
        .min(BALANCED_DECODE_TIER0 + BALANCED_DECODE_TIER1);
    if max_move == 0 || sum == 0 {
        return (kv_lens.to_vec(), Vec::new(), Vec::new());
    }
    // Condition: len > 2 * (sum / n)  <=>  len * n > 2 * sum.
    let mut indexed: Vec<(usize, u32)> = kv_lens.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut moved_indices = Vec::new();
    for &(idx, len) in &indexed {
        if moved_indices.len() >= max_move {
            break;
        }
        if u64::from(len) * (n as u64) > BALANCED_DECODE_MOVE * sum {
            moved_indices.push((idx, len));
        } else {
            break;
        }
    }
    if moved_indices.is_empty() {
        return (kv_lens.to_vec(), Vec::new(), Vec::new());
    }
    let mut is_moved = vec![false; n];
    for &(idx, _) in &moved_indices {
        is_moved[idx] = true;
    }
    let main: Vec<u32> = kv_lens
        .iter()
        .enumerate()
        .filter(|&(i, _)| !is_moved[i])
        .map(|(_, &len)| len)
        .collect();
    let tier0: Vec<u32> = moved_indices
        .iter()
        .take(BALANCED_DECODE_TIER0)
        .map(|&(_, len)| len)
        .collect();
    let tier1: Vec<u32> = moved_indices
        .iter()
        .skip(BALANCED_DECODE_TIER0)
        .take(BALANCED_DECODE_TIER1)
        .map(|&(_, len)| len)
        .collect();
    (main, tier0, tier1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 512 and 4096 tokens in a 2048-token window: (512 + 2048) / 2, plus the block.
    #[test]
    fn the_draft_reads_each_context_in_its_window() {
        let batch = IterationBatch { token_count: 2, decode_requests: vec![DecodeRequest::single(512), DecodeRequest::single(4096)], request_count: 2, ..IterationBatch::default() };
        let batch = with_draft_rows(batch.clone(), context_in_window(&batch, 2048), 7, 8);
        assert_eq!(batch.resolve_row_count(RowCountSource::Named("draft_kv_len")), 1280 + 7);
        // Two requests over eight ranks: the busiest rank picks the tokens of one.
        assert_eq!(batch.resolve_row_count(RowCountSource::Named("draft_own_query_rows")), 7);
    }

    #[test]
    fn balanced_decode_splits_skewed_global_batches_only() {
        // Uniform batch: no row > 2 * mean -> all stay in main.
        let (main, t0, t1) = split_balanced_decode(&[4096; 16]);
        assert_eq!(main.len(), 16);
        assert!(t0.is_empty());
        assert!(t1.is_empty());

        // Skewed batch: 4 very long requests among 16 short ones.
        let mut skewed = vec![512u32; 16];
        skewed[2] = 65536;
        skewed[5] = 40000;
        skewed[9] = 35000;
        skewed[12] = 30000;
        let (main, t0, t1) = split_balanced_decode(&skewed);
        assert_eq!(t0, vec![65536]);
        assert_eq!(t1, vec![40000, 35000, 30000]);
        assert_eq!(main.len(), 12);
    }
}
