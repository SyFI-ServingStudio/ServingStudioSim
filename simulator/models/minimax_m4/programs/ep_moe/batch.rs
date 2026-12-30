//! Engine rules: turn the scheduler's input for one iteration into its batches (padding, short appends, rows per rank, the draft's rows).
//! The model code only refers to the names defined here.
//!
//! The tree of batches:
//! ```text
//! whole iteration
//! ├─ rank_batches[g]      projection group g (a DP group when head-parallel); has its own rank_batches[r] if the ranks' rows differ
//! ├─ EXPERT_RANKS         the MoE's split: rank_batches are all EP ranks, its own PaddedTokens those of the rank with the most rows
//! ├─ HOST_KV_READERS      on each attention DP group, with the K/V cache in host memory: its decode requests
//! └─ REDISTRIBUTED_PREFIXES  prefixes copied to every rank: broadcast (context-parallel prefill) or read from the host tiers (TP prefill)
//! ```

use contract::{PrefixRedistribution, SpeculativeArchInput, UnifiedArchInput, split_short_appends};
use crate::config::{AttentionPlacement, MinimaxM4Parallel};
use language::batch::{graph_padded_tokens, BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};
use model_shared::dspark_draft::{busiest_rank_sampled_rows, context_in_window, logits_rows_per_request, with_draft_rows};

// ───── Batch names ─────
pub const EXPERT_RANKS: &str = "expert_ranks";
pub const REDISTRIBUTED_PREFIXES: &str = "redistributed_prefixes";
/// With the K/V cache in host memory: the decode requests of an attention DP group, whose selected blocks may have to be copied. A prefill
/// chunk is not one, short or long: `hisparse_prefill` says how it gets its prefix.
pub const HOST_KV_READERS: &str = "host_kv_readers";
/// In a group's batch: the requests of the rank with the most work when the indexer's rows are split over the ranks.
pub const INDEXER_SLICE: &str = "indexer_slice";
/// In a group's batch, decode context parallel: the contexts in one rank's shard of the cache / the blocks attention reads.
pub const LOCAL_CONTEXTS: &str = "local_contexts";
pub const ATTENDED_CONTEXTS: &str = "attended_contexts";

// ───── Row counts of a group's batch (PaddedTokens is all the group's rows, Tokens those before padding) ─────
/// Residual-stream rows on the group's busiest rank.
pub const SHARD_ROWS: RowCountSource = RowCountSource::Named("shard_rows");
/// Total rows with every rank padded to SHARD_ROWS: prices the kernels that fuse communication into the GEMM.
pub const EVEN_GROUP_ROWS: RowCountSource = RowCountSource::Named("even_group_rows");
/// Rows that need logits: every decode verify row, plus one per prefill request.
pub const LOGITS_ROWS: RowCountSource = RowCountSource::Named("logits_rows");
/// Sampling is split by batch over the group's ranks: the rows the busiest rank samples and the requests it reports.
pub const SAMPLED_ROWS: RowCountSource = RowCountSource::Named("sampled_rows");
pub const SAMPLED_REQUESTS: RowCountSource = RowCountSource::Named("sampled_requests");
/// The busiest rank's rows when the indexer's rows are split over the ranks.
pub const INDEXER_SLICE_ROWS: RowCountSource = RowCountSource::Named("indexer_slice_rows");
/// Decode context parallelism: the rows each rank writes to its cache, and the row length when candidates are merged.
pub const OWN_CACHE_ROWS: RowCountSource = RowCountSource::Named("own_cache_rows");
pub const MERGED_CANDIDATES: RowCountSource = RowCountSource::Named("merged_candidates");
/// In an EP rank's batch: the index keys this rank completes in the iteration.
pub const INDEX_KEYS: RowCountSource = RowCountSource::Named("index_keys");
/// Row counts the batches built here give (some only the named batch they are counted on).
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    SHARD_ROWS, EVEN_GROUP_ROWS, LOGITS_ROWS, SAMPLED_ROWS, SAMPLED_REQUESTS, INDEXER_SLICE_ROWS, OWN_CACHE_ROWS, MERGED_CANDIDATES,
    INDEX_KEYS,
];

/// The current batch has rows (a group with no requests writes zero throughout).
pub fn has_rows(rows: RowCountSource) -> BatchPredicate {
    BatchPredicate::row_count_at_most(rows, 0).negated()
}

/// The deployment's numbers that the batches depend on.
#[derive(Clone, Debug)]
pub struct BatchRules {
    pub parallel: MinimaxM4Parallel,
    pub block_tokens: u32,
    pub selected_blocks: u32,
    pub index_pool_tokens: u32,
    pub draft_window: u32,
    /// The K/V cache is in host memory (`hisparse_*`).
    pub kv_in_host_memory: bool,
}

/// The rows of one projection group or one rank: the batch itself and its requests' [`context_in_window`], which the draft reads.
struct Step {
    batch: IterationBatch,
    /// The rows of each request that need logits.
    logits_rows_per_request: Vec<u32>,
    draft_context: u64,
}

impl Step {
    /// The rows that go to experts. A dummy batch has rows and no request; the engine marks its rows as padding.
    fn routed_rows(&self) -> u32 {
        if self.batch.request_count == 0 { 0 } else { self.batch.token_count }
    }
}

impl BatchRules {
    fn tensor_parallel_size(&self) -> u32 {
        u32::from(self.parallel.tp_size)
    }

    fn rows_per_request(&self) -> u32 {
        self.parallel.draft_tokens + 1
    }

    /// One iteration of speculative decoding (or of plain decoding, draft_tokens = 0).
    pub fn speculative(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        self.with_tier_reads(input, &[])
    }

    /// [`Self::speculative`] of a step that also read these prefixes (tokens) from the host tiers.
    pub fn with_tier_reads(&self, input: &SpeculativeArchInput, reads: &[u32]) -> Result<IterationBatch, String> {
        let batch = self.groups(input)?;
        if !reads.is_empty() && self.parallel.prefix_redistribution() == PrefixRedistribution::None {
            return Err("this layout redistributes no prefixes read from the host tiers".into());
        }
        // Each read is part of another request's prefix: the longest read fits the longest prefix, the next the next.
        let descending = |mut lengths: Vec<u32>| { lengths.sort_unstable_by(|a, b| b.cmp(a)); lengths };
        let mut prefixes_left = descending(input.groups.iter().flat_map(|group| &group.prefill_chunk_pairs).map(|&(prefix, _)| prefix).collect()).into_iter();
        for read in descending(reads.to_vec()) {
            if prefixes_left.next().is_none_or(|prefix| read > prefix) {
                return Err(format!("a tier read of {read} tokens fits no request's prefix that is still without a read"));
            }
        }
        if self.kv_in_host_memory && !reads.is_empty() {
            return Err("prefixes read from the host tiers under tensor parallelism are not modeled with hisparse_*: which bytes the ranks exchange is undecided".into());
        }
        Ok(batch.with_named_batch(REDISTRIBUTED_PREFIXES, prefixes(reads)))
    }

    fn groups(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        let parallel = &self.parallel;
        if input.draft_tokens != parallel.draft_tokens {
            return Err(format!("built for {} draft tokens, got {}", parallel.draft_tokens, input.draft_tokens));
        }
        if parallel.attention == AttentionPlacement::ContextParallel {
            return Err("context-parallel prefill takes the iter-wise input".into());
        }
        let expected = usize::from(parallel.attn_dp_groups());
        if input.groups.len() != expected {
            return Err(format!("expected {expected} attention DP group(s), got {}", input.groups.len()));
        }
        let mut steps = input.groups.iter().map(|group| self.attention_step(IterationBatch::from_speculative_group(group))).collect::<Result<Vec<_>, _>>()?;
        if steps.iter().all(|step| step.batch.token_count == 0) {
            return Err("an iteration must carry at least one token".into());
        }
        let tensor_parallel_size = self.tensor_parallel_size();
        // What each rank brings to MegaMoE, which is slow when one rank is almost empty. No engine runs this layout, so the rules are our
        // choice: a rank enters with its own rows, padded to its own graph if it has one, and a DP rank without requests enters with one
        // dummy request, as in vLLM. vLLM would pad all ranks to the busiest one's graph (`dp_utils.py`, `sync_cudagraph_and_dp_padding`).
        // A GPU that owns none of its group's requests enters with no rows.
        // A DP rank is one of these steps, or, when each GPU owns requests, the steps of a tensor-parallel group.
        let steps_per_group = if parallel.attention == AttentionPlacement::RequestOwned { tensor_parallel_size as usize } else { 1 };
        for idle in steps.chunks_mut(steps_per_group).filter(|group| group.iter().all(|step| step.batch.token_count == 0)) {
            idle[0] = self.attention_step(IterationBatch::dummy_decode(self.rows_per_request()))?;
        }
        if parallel.attention == AttentionPlacement::RequestOwned {
            let expert_ranks = steps.iter().map(|step| expert_rank(step.routed_rows(), step.batch.padded_token_count)).collect();
            let groups = into_chunks(steps, tensor_parallel_size as usize).into_iter().map(|owners| self.finish_group(merge_ranks(owners))).collect();
            return Ok(iteration(groups, expert_ranks));
        }
        let expert_ranks = steps.iter()
            .flat_map(|step| {
                let [routed, entered] = [step.routed_rows(), step.batch.padded_token_count].map(|rows| rows.div_ceil(tensor_parallel_size));
                std::iter::repeat_n(expert_rank(routed, entered), tensor_parallel_size as usize)
            })
            .collect();
        Ok(iteration(steps.into_iter().map(|step| self.finish_group(step)).collect(), expert_ranks))
    }

    /// One attention DP group's own step: checks it, turns short appends into decode requests, pads to a capture size.
    fn attention_step(&self, batch: IterationBatch) -> Result<Step, String> {
        let max_model_len = self.parallel.max_model_len;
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
        let logits_rows_per_request = logits_rows_per_request(&batch);
        let draft_context = context_in_window(&batch, self.draft_window);
        // A short append runs as decode: it takes k + 1 row positions like a decode request, so its context is at least that long.
        let (prefills, short_appends) = split_short_appends(&batch.prefill_chunk_pairs);
        let decode_context_parallel = matches!(self.parallel.attention, AttentionPlacement::DecodeContextParallel);
        if decode_context_parallel && !prefills.is_empty() {
            return Err("decode context parallelism runs decode rows only, got a prefill chunk".into());
        }
        let mut batch = batch;
        if self.kv_in_host_memory {
            let readers = IterationBatch { decode_requests: batch.decode_requests.clone(), ..IterationBatch::default() };
            batch = batch.with_named_batch(HOST_KV_READERS, readers);
        }
        batch.prefill_chunk_pairs = prefills;
        batch.decode_requests.extend(short_appends.into_iter().map(|context| DecodeRequest::single(context.max(self.rows_per_request()))));
        // A GPU that owns none of its group's requests has no rows to pad.
        if rows > 0 {
            batch.padded_token_count = graph_padded_tokens(&self.parallel.cudagraph_capture_sizes, rows);
        }
        Ok(Step { batch, logits_rows_per_request, draft_context })
    }

    /// Gives a projection group the row counts and sub-batches the model refers to.
    fn finish_group(&self, step: Step) -> IterationBatch {
        let tensor_parallel_size = self.tensor_parallel_size();
        let Step { batch, logits_rows_per_request, draft_context } = step;
        let logits_rows = logits_rows_per_request.iter().sum();
        let shard_rows = match batch.rank_batches.iter().map(|rank_batch| rank_batch.padded_token_count).max() {
            Some(busiest) => busiest,
            None => batch.padded_token_count.div_ceil(tensor_parallel_size),
        };
        let sampled_requests = if logits_rows == 0 { 0 } else { batch.request_count.div_ceil(tensor_parallel_size).max(1) };
        let batch = with_draft_rows(batch, draft_context, self.parallel.draft_tokens, tensor_parallel_size)
            .with_row_count(name(SHARD_ROWS), shard_rows)
            .with_row_count(name(EVEN_GROUP_ROWS), shard_rows * tensor_parallel_size)
            .with_row_count(name(LOGITS_ROWS), logits_rows)
            .with_row_count(name(SAMPLED_ROWS), busiest_rank_sampled_rows(logits_rows_per_request, tensor_parallel_size))
            .with_row_count(name(SAMPLED_REQUESTS), sampled_requests);
        match self.parallel.attention {
            AttentionPlacement::HeadParallel => self.with_indexer_slice(batch),
            AttentionPlacement::DecodeContextParallel => self.with_context_shards(batch),
            AttentionPlacement::RequestOwned | AttentionPlacement::ContextParallel => batch,
        }
    }

    /// Every rank of the group stores all the keys, and the indexer's rows are split over the ranks. Each prefill chunk is cut into
    /// contiguous ranges, with a full range and the longest context for the last rank. Decode requests are dealt in turn, longest context
    /// first, starting from the last rank. The last rank therefore has the most work.
    fn with_indexer_slice(&self, batch: IterationBatch) -> IterationBatch {
        let ranks = self.tensor_parallel_size();
        let last = ranks as usize - 1;
        let mut rank_rows = vec![0_u32; ranks as usize];
        let mut slice = IterationBatch::default();
        for &(prefix, append) in &batch.prefill_chunk_pairs {
            let rows = append.div_ceil(ranks);
            let mut left = append;
            for rank in rank_rows.iter_mut().rev() {
                let taken = rows.min(left);
                *rank += taken;
                left -= taken;
            }
            slice.prefill_chunk_pairs.push((prefix + append - rows, rows));
        }
        let mut longest_first = batch.decode_requests.clone();
        longest_first.sort_unstable_by_key(|request| std::cmp::Reverse(request.kv_len));
        for (index, request) in longest_first.into_iter().enumerate() {
            let rank = last - index % ranks as usize;
            rank_rows[rank] += self.rows_per_request();
            if rank == last {
                slice.decode_requests.push(request);
            }
        }
        batch.with_named_batch(INDEXER_SLICE, slice)
            .with_row_count(name(INDEXER_SLICE_ROWS), rank_rows.into_iter().max().unwrap_or(0))
    }

    /// Splits each request's KV and index keys by selected block over the group's ranks.
    fn with_context_shards(&self, batch: IterationBatch) -> IterationBatch {
        let ranks = self.tensor_parallel_size();
        let with_contexts = |context: &dyn Fn(u32) -> u32| IterationBatch {
            decode_requests: batch.decode_requests.iter().map(|request| DecodeRequest { kv_len: context(request.kv_len), ..*request }).collect(),
            ..IterationBatch::default()
        };
        let local = with_contexts(&|kv_len| kv_len.div_ceil(ranks));
        let attended = with_contexts(&|kv_len| self.block_tokens * kv_len.div_ceil(self.block_tokens).min(self.selected_blocks).div_ceil(ranks));
        let merged_candidates = batch.decode_requests.iter()
            .map(|request| ranks * request.kv_len.div_ceil(self.block_tokens).div_ceil(ranks).min(self.selected_blocks))
            .max().unwrap_or(0).max(1);
        let own_cache_rows = batch.padded_token_count.div_ceil(ranks);
        batch.with_named_batch(LOCAL_CONTEXTS, local)
            .with_named_batch(ATTENDED_CONTEXTS, attended)
            .with_row_count(name(MERGED_CANDIDATES), merged_candidates)
            .with_row_count(name(OWN_CACHE_ROWS), own_cache_rows)
    }

    /// One iteration of context-parallel prefill: one attention group's prefill batch, split by row over all ranks; only the rank where a
    /// chunk ends samples.
    pub fn context_parallel(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        let parallel = &self.parallel;
        let [group] = input.groups.as_slice() else {
            return Err("context-parallel prefill is one attention group".into());
        };
        if !group.decode_kv_lens.is_empty() || group.decode_tokens != 0 {
            return Err("context-parallel prefill runs prefill rows only".into());
        }
        let mut total = 0_u32;
        for &(prefix, append) in &group.prefill_chunk_pairs {
            if append == 0 || prefix.checked_add(append).is_none_or(|end| end > parallel.max_model_len) {
                return Err(format!("invalid prefill chunk ({prefix}, {append})"));
            }
            total = total.saturating_add(append);
        }
        if total == 0 || total != group.batch_tokens || total != group.prefill_tokens || total > parallel.max_batch_tokens {
            return Err(format!("{total} prefill rows do not make the declared batch of {} (budget {})", group.batch_tokens, parallel.max_batch_tokens));
        }
        let mut resident: Vec<u32> = group.prefill_chunk_pairs.iter().map(|&(prefix, _)| prefix).collect();
        for &prefix in &input.redistributed_prefix_tokens {
            let request = resident.iter().position(|&resident| resident == prefix && prefix > 0)
                .ok_or_else(|| format!("prefix broadcast of {prefix} tokens matches no request's prefix"))?;
            resident.swap_remove(request);
        }
        let ranks = self.split_chunks(&group.prefill_chunk_pairs, usize::from(parallel.ep_size()));
        let expert_ranks = ranks.iter()
            .map(|rank| {
                let keys = rank.batch.prefill_chunk_pairs.iter()
                    .map(|&(prefix, append)| (prefix + append) / self.index_pool_tokens - prefix / self.index_pool_tokens).sum();
                expert_rank(rank.batch.token_count, rank.batch.padded_token_count).with_row_count(name(INDEX_KEYS), keys)
            })
            .collect();
        let groups = into_chunks(ranks, usize::from(parallel.tp_size)).into_iter().map(|ranks| self.finish_group(merge_ranks(ranks))).collect();
        Ok(iteration(groups, expert_ranks).with_named_batch(REDISTRIBUTED_PREFIXES, prefixes(&input.redistributed_prefix_tokens)))
    }

    /// Splits each chunk into rank_count contiguous row ranges, with boundaries rounded down to the index key's pooling window (no window
    /// spans two ranks). Request i starts at rank i, which spreads the uneven ranges. A request counts on the rank where it ends.
    fn split_chunks(&self, chunks: &[(u32, u32)], rank_count: usize) -> Vec<Step> {
        let mut ranks = vec![IterationBatch::default(); rank_count];
        for (request, &(prefix, append)) in chunks.iter().enumerate() {
            let end = prefix + append;
            let mut start = prefix;
            for segment in 1..=rank_count {
                let even = (u64::from(append) * segment as u64 / rank_count as u64) as u32;
                let stop = if segment == rank_count { end } else { ((prefix + even) / self.index_pool_tokens * self.index_pool_tokens).max(start) };
                if stop > start {
                    let rank = &mut ranks[(request + segment - 1) % rank_count];
                    rank.prefill_chunk_pairs.push((start, stop - start));
                    rank.token_count += stop - start;
                    rank.padded_token_count += stop - start;
                    rank.request_count += u32::from(stop == end);
                    start = stop;
                }
            }
        }
        ranks.into_iter().map(|batch| Step { logits_rows_per_request: vec![1; batch.request_count as usize], batch, draft_context: 0 }).collect()
    }
}

/// Merges the ranks' steps into one projection group: requests stay in the ranks' batches, group-level kernels see their union.
fn merge_ranks(ranks: Vec<Step>) -> Step {
    Step {
        logits_rows_per_request: ranks.iter().flat_map(|rank| &rank.logits_rows_per_request).copied().collect(),
        draft_context: ranks.iter().map(|rank| rank.draft_context).sum(),
        batch: IterationBatch::from_rank_batches(ranks.into_iter().map(|rank| rank.batch).collect()),
    }
}

fn into_chunks(steps: Vec<Step>, size: usize) -> Vec<Vec<Step>> {
    let mut steps = steps.into_iter();
    let mut chunks = Vec::new();
    while steps.len() > 0 {
        chunks.push(steps.by_ref().take(size).collect());
    }
    chunks
}

fn prefixes(tokens: &[u32]) -> IterationBatch {
    IterationBatch { prefill_chunk_pairs: tokens.iter().map(|&prefix| (prefix, 0)).collect(), ..IterationBatch::default() }
}

/// What one EP rank brings to the MoE: `entered` rows, of which `routed` go to experts (padding rows do not).
fn expert_rank(routed: u32, entered: u32) -> IterationBatch {
    IterationBatch { token_count: routed, padded_token_count: entered, ..IterationBatch::default() }
}

fn iteration(groups: Vec<IterationBatch>, expert_ranks: Vec<IterationBatch>) -> IterationBatch {
    let busiest = |rows: fn(&IterationBatch) -> u32| expert_ranks.iter().map(rows).max().unwrap_or(0);
    let busiest_rank = expert_rank(busiest(|rank| rank.token_count), busiest(|rank| rank.padded_token_count));
    let expert_ranks = IterationBatch { rank_batches: expert_ranks, ..busiest_rank };
    IterationBatch::from_rank_batches(groups).with_named_batch(EXPERT_RANKS, expert_ranks)
}

fn name(source: RowCountSource) -> &'static str {
    match source {
        RowCountSource::Named(name) => name,
        other => panic!("{other:?} is not a row count the deployment provides"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use language::batch::BatchStep;
    use crate::tests::parallel;

    fn rules(tensor_parallel_size: u16, draft_tokens: u32) -> BatchRules {
        let parallel = MinimaxM4Parallel { draft_tokens, ..parallel(tensor_parallel_size, 1) };
        BatchRules { parallel, block_tokens: 16, selected_blocks: 128, index_pool_tokens: 4, draft_window: 2048, kv_in_host_memory: false }
    }

    fn decodes(contexts: &[u32]) -> Vec<DecodeRequest> {
        contexts.iter().map(|&context| DecodeRequest::single(context)).collect()
    }

    /// Segments tile each chunk in order, never split a compressor window, and start one rank later per request.
    #[test]
    fn chunks_split_on_index_windows_and_rotate_over_the_ranks() {
        let ranks: Vec<_> = rules(8, 0).split_chunks(&[(100, 64), (6, 17), (40, 1)], 8).into_iter().map(|step| step.batch).collect();
        assert_eq!(ranks[0].prefill_chunk_pairs, [(100, 8), (20, 3)]);
        assert_eq!(ranks[7].prefill_chunk_pairs, [(156, 8), (16, 4)]);
        // The one-row chunk is its last segment.
        assert_eq!(ranks[1].prefill_chunk_pairs.last(), Some(&(40, 1)));
        assert_eq!(ranks.iter().map(|rank| rank.token_count).sum::<u32>(), 64 + 17 + 1);
        assert_eq!(ranks.iter().map(|rank| rank.request_count).collect::<Vec<_>>(), [1, 1, 0, 0, 0, 0, 0, 1]);
        let mut second: Vec<(u32, u32)> = ranks.iter().flat_map(|rank| rank.prefill_chunk_pairs.iter().copied()).filter(|chunk| (6..23).contains(&chunk.0)).collect();
        second.sort_unstable();
        let mut next = 6;
        for (start, rows) in second {
            assert_eq!(start, next);
            assert!(start == 6 || start % 4 == 0);
            next = start + rows;
        }
        assert_eq!(next, 6 + 17);
    }

    /// 512 and 4096 tokens in a 2048-token window: (512 + 2048) / 2, plus the block.
    #[test]
    fn the_draft_reads_each_context_in_its_window() {
        let step = rules(1, 7).attention_step(IterationBatch { decode_requests: decodes(&[512, 4096]), token_count: 2, request_count: 2, ..IterationBatch::default() }).unwrap();
        assert_eq!(rules(1, 7).finish_group(step).resolve_row_count(RowCountSource::Named("draft_kv_len")), 1280 + 7);
    }

    /// The last rank's slice reaches the end of every chunk and takes the longest decode request of each round.
    #[test]
    fn rows_split_prices_the_last_slice_at_full_context() {
        // ceil(100 / 8) = 13 rows up to context 1100, and one of the 5 rows up to context 5.
        let chunks = IterationBatch { prefill_chunk_pairs: vec![(1000, 100), (0, 5)], ..IterationBatch::default() };
        let batch = rules(8, 0).with_indexer_slice(chunks);
        assert_eq!(batch.step(BatchStep::Named(INDEXER_SLICE)).prefill_chunk_pairs, [(1087, 13), (4, 1)]);
        assert_eq!(batch.resolve_row_count(INDEXER_SLICE_ROWS), 14);
        // Five requests of two rows on four ranks: the last rank takes the longest and, one round later, the shortest.
        let batch = rules(4, 1).with_indexer_slice(IterationBatch { decode_requests: decodes(&[10, 50, 30, 20, 40]), ..IterationBatch::default() });
        assert_eq!(batch.step(BatchStep::Named(INDEXER_SLICE)).decode_kv_lens(), [50, 10]);
        assert_eq!(batch.resolve_row_count(INDEXER_SLICE_ROWS), 4);
        // One rank keeps the whole step.
        let batch = rules(1, 0).with_indexer_slice(IterationBatch { prefill_chunk_pairs: vec![(7, 64)], ..IterationBatch::default() });
        assert_eq!(batch.step(BatchStep::Named(INDEXER_SLICE)).prefill_chunk_pairs, [(7, 64)]);
    }

    /// 262144 tokens = 16384 blocks, 2048 per rank; top-128 spreads 16 selected blocks (256 tokens) per rank. A 640-token context: 40
    /// blocks, 5 per rank, all selected.
    #[test]
    fn local_shares_follow_the_block_sharding() {
        let batch = rules(8, 7).with_context_shards(IterationBatch { decode_requests: decodes(&[262_144, 640]), padded_token_count: 16, ..IterationBatch::default() });
        let contexts = |name| batch.step(BatchStep::Named(name)).decode_kv_lens();
        assert_eq!(contexts(LOCAL_CONTEXTS), [32_768, 80]);
        assert_eq!(contexts(ATTENDED_CONTEXTS), [256, 80]);
        // The merge sees 8 lists of min(2048, 128) candidates.
        assert_eq!(batch.resolve_row_count(MERGED_CANDIDATES), 1024);
        assert_eq!(batch.resolve_row_count(OWN_CACHE_ROWS), 2);
    }
}
