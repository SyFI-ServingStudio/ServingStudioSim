//! vLLM's ShardQ (`attention_config.sparse_mla_shard_q`): sparse MLA's prefill queries are split over the TP group by token, not head.
//! This file has the deployment rules: which iterations use it and which rows a rank gets. GLM-5.3-Flash and Kimi K3.1 share it.
//!
//! Source (vLLM 5629b2614): `build_shardq_split` and `zigzag_split` in `v1/attention/ops/shardq.py`, the same in Kimi's engine c5db9bd35.

use crate::batch::{BatchPredicate, IterationBatch, RowCountSource};

/// Default of `attention_config.sparse_mla_shard_q_min_tokens`.
pub const DEFAULT_MIN_PREFILL_TOKENS: u32 = 1024;

/// The prefill chunks one rank gets ([`QueryShardRule::rank_share`]), without decode requests.
pub const PREFILL_SHARE: &str = "prefill_share";
/// Prefill rows one rank gets; all prefill rows when the iteration does not use ShardQ.
pub const SHARED_PREFILL_ROWS: RowCountSource = RowCountSource::Named("shared_prefill_rows");
/// All decode rows, then the prefill rows this rank gets.
pub const DECODE_AND_SHARED_ROWS: RowCountSource = RowCountSource::Named("decode_and_shared_rows");

/// Row counts every batch gets from [`QueryShardRule::attach_share_and_rows`].
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[SHARED_PREFILL_ROWS, DECODE_AND_SHARED_ROWS];

const SHARD_Q: &str = "shard_q";

/// This iteration reshards its prefill queries by token.
pub fn shard_q() -> BatchPredicate {
    BatchPredicate::flag(SHARD_Q)
}

#[derive(Clone, Copy, Debug)]
pub struct QueryShardRule {
    pub tp_size: u32,
    pub index_topk: u32,
    /// `attention_config.sparse_mla_shard_q_min_tokens`.
    pub min_prefill_tokens: u32,
    /// A request with at most this many rows in the step is a decode, neither sharded nor counted: 1 + num_speculative_tokens. The engine
    /// sorts them before the prefills (by rows, V2 model runner `sort_batch_req_ids`); `split_decodes_and_prefills` looks at rows only.
    pub max_decode_rows: u32,
}

/// Consecutive prefill rows one rank gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ShardedRows {
    /// Index of the prefill request.
    pub request: u32,
    /// Counted from the iteration's first prefill row.
    pub first_row: u32,
    pub rows: u32,
}

impl QueryShardRule {
    /// Enough prefill rows, a prefill context longer than top-k, and at least one row per rank. Pairs are (prefix, rows now).
    pub fn applies(&self, prefill_chunk_pairs: &[(u32, u32)]) -> bool {
        let prefills: Vec<(u32, u32)> = prefill_chunk_pairs.iter().copied().filter(|&(_, appended_tokens)| !self.runs_as_decode(appended_tokens)).collect();
        self.tp_size > 1
            && prefills.iter().map(|&(_, appended_tokens)| appended_tokens).sum::<u32>() >= self.min_prefill_tokens
            && prefills.iter().any(|&(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens > self.index_topk)
            && self.rows_by_rank(&prefills).iter().all(|rows| !rows.is_empty())
    }

    /// The engine runs a request with this few rows as a decode request, so it is not sharded.
    pub fn runs_as_decode(&self, appended_tokens: u32) -> bool {
        appended_tokens <= self.max_decode_rows
    }

    pub fn blocks_per_request(&self) -> u32 {
        2 * self.tp_size
    }

    /// The rows each rank really gets, in ascending order: a request's `len` rows are cut into 2·tp blocks, block b is [⌊b·len/2tp⌋,
    /// ⌊(b+1)·len/2tp⌋) and goes to rank min(b, 2tp−1−b). Empty blocks and requests that run as decodes ([`Self::runs_as_decode`]) are left
    /// out, also of first_row.
    pub fn rows_by_rank(&self, prefill_chunk_pairs: &[(u32, u32)]) -> Vec<Vec<ShardedRows>> {
        let blocks = self.blocks_per_request();
        let mut ranks = vec![Vec::new(); self.tp_size as usize];
        let mut request_start = 0;
        for (request, &(_, appended_tokens)) in prefill_chunk_pairs.iter().enumerate().filter(|(_, &(_, appended_tokens))| !self.runs_as_decode(appended_tokens)) {
            let block_start = |block: u32| (u64::from(block) * u64::from(appended_tokens) / u64::from(blocks)) as u32;
            for block in 0..blocks {
                let rows = block_start(block + 1) - block_start(block);
                if rows > 0 {
                    let owner = block.min(blocks - 1 - block) as usize;
                    ranks[owner].push(ShardedRows { request: request as u32, first_row: request_start + block_start(block), rows });
                }
            }
            request_start += appended_tokens;
        }
        ranks
    }

    /// The prefill chunks one rank gets; all of them when `sharded` is false. A chunk that runs as a decode ([`Self::runs_as_decode`]) is
    /// not sharded: every rank has all its rows. Zigzag keeps a chunk's mean causal span
    /// (`context − append/2`), so a rank's share equals one chunk of `q' = ceil(append / tp)` queries that ends at
    /// `context − append/2 + q'/2`.
    pub fn rank_share(&self, batch: &IterationBatch, sharded: bool) -> IterationBatch {
        let prefill_chunk_pairs: Vec<(u32, u32)> = batch.prefill_chunk_pairs.iter()
            .map(|&(prefix_tokens, appended_tokens)| {
                if !sharded || self.runs_as_decode(appended_tokens) {
                    return (prefix_tokens, appended_tokens);
                }
                share_of_chunk(prefix_tokens, appended_tokens, appended_tokens.div_ceil(self.tp_size))
            })
            .collect();
        Self::share_batch(batch, prefill_chunk_pairs)
    }

    fn share_batch(batch: &IterationBatch, prefill_chunk_pairs: Vec<(u32, u32)>) -> IterationBatch {
        let token_count = prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).sum();
        IterationBatch { token_count, padded_token_count: token_count, request_count: batch.request_count, prefill_chunk_pairs, ..Default::default() }
    }

    /// Adds to the batch whether the iteration uses ShardQ ([`shard_q`]) and one rank's share ([`PREFILL_SHARE`]).
    pub fn attach_share(&self, batch: IterationBatch) -> IterationBatch {
        let sharded = self.applies(&batch.prefill_chunk_pairs);
        let share = self.rank_share(&batch, sharded);
        let batch = batch.with_named_batch(PREFILL_SHARE, share).with_flag(SHARD_Q, sharded);
        IterationBatch { query_shard: sharded.then_some(*self), ..batch }
    }

    /// [`Self::attach_share`], plus [`SHARED_PREFILL_ROWS`] and [`DECODE_AND_SHARED_ROWS`] for shapes written in rows.
    pub fn attach_share_and_rows(&self, batch: IterationBatch) -> IterationBatch {
        let decode_rows = batch.decode_row_count();
        let batch = self.attach_share(batch);
        let shared_rows = batch.named_batches.iter().find(|(name, _)| *name == PREFILL_SHARE).expect("just added").1.token_count;
        batch.with_row_count("shared_prefill_rows", shared_rows).with_row_count("decode_and_shared_rows", decode_rows + shared_rows)
    }
}

/// A rank's `share` rows of a chunk, as one chunk with the same mean causal span.
fn share_of_chunk(prefix_tokens: u32, appended_tokens: u32, share: u32) -> (u32, u32) {
    let context = (prefix_tokens + appended_tokens - appended_tokens / 2 + share / 2).max(share);
    (context - share, share)
}

/// The iteration as `rank` launches it. Pricing gives every rank the same share ([`QueryShardRule::rank_share`]); the ranks'
/// real shares differ by a few rows. None when this iteration is not sharded.
pub fn batch_of_rank(batch: &IterationBatch, rank: u32) -> Option<IterationBatch> {
    let rule = batch.query_shard?;
    // A chunk that runs as a decode is whole on every rank.
    let mut rows_of_request: Vec<u32> = batch.prefill_chunk_pairs.iter()
        .map(|&(_, appended_tokens)| if rule.runs_as_decode(appended_tokens) { appended_tokens } else { 0 }).collect();
    for segment in rule.rows_by_rank(&batch.prefill_chunk_pairs).get(rank as usize)? {
        rows_of_request[segment.request as usize] += segment.rows;
    }
    let chunks = batch.prefill_chunk_pairs.iter().zip(&rows_of_request).filter(|(_, &rows)| rows > 0)
        .map(|(&(prefix_tokens, appended_tokens), &rows)| share_of_chunk(prefix_tokens, appended_tokens, rows)).collect();
    let share = QueryShardRule::share_batch(batch, chunks);
    let shared_rows = share.token_count;
    let mut own = batch.clone();
    for (name, rows) in &mut own.named_row_counts {
        match RowCountSource::Named(name) {
            SHARED_PREFILL_ROWS => *rows = shared_rows,
            DECODE_AND_SHARED_ROWS => *rows = batch.decode_row_count() + shared_rows,
            _ => {}
        }
    }
    own.named_batches.iter_mut().find(|(name, _)| *name == PREFILL_SHARE)?.1 = share;
    Some(own)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::DecodeRequest;

    const RULE: QueryShardRule = QueryShardRule { tp_size: 4, index_topk: 2048, min_prefill_tokens: DEFAULT_MIN_PREFILL_TOKENS, max_decode_rows: 1 };

    fn batch(prefill_chunk_pairs: Vec<(u32, u32)>, decode_requests: usize) -> IterationBatch {
        let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|&(_, tokens)| tokens).sum();
        let token_count = prefill_tokens + decode_requests as u32;
        IterationBatch { token_count, padded_token_count: token_count, request_count: (prefill_chunk_pairs.len() + decode_requests) as u32, prefill_chunk_pairs,
            decode_requests: vec![DecodeRequest::single(3000); decode_requests], ..Default::default() }
    }

    /// As the engine's `zigzag_split` computes it: the block of each row.
    fn engine_owners(chunk_rows: &[u32], tp_size: u32) -> Vec<u32> {
        chunk_rows.iter()
            .flat_map(|&rows| (0..rows).map(move |position| {
                let block = ((position + 1) * 2 * tp_size - 1) / rows;
                block.min(2 * tp_size - 1 - block)
            }))
            .collect()
    }

    #[test]
    fn applies_only_to_large_prefills_past_the_top_k() {
        assert!(RULE.applies(&[(2048, 2048)]));
        assert!(RULE.applies(&[(2048, 1024)]));
        assert!(!RULE.applies(&[(2048, 1023)]), "fewer than 1024 rows");
        assert!(!RULE.applies(&[(0, 2048)]), "context within top-k");
        assert!(!RULE.applies(&[]), "no prefill");
        assert!(!QueryShardRule { tp_size: 1, ..RULE }.applies(&[(2048, 2048)]), "TP1");
        assert!(!shard_q().is_met(&RULE.attach_share_and_rows(batch(vec![(2048, 1023)], 64))), "decode rows do not count");
        assert!(QueryShardRule { min_prefill_tokens: 512, ..RULE }.applies(&[(2048, 512)]));
        assert!(!QueryShardRule { min_prefill_tokens: 2049, ..RULE }.applies(&[(2048, 2048)]));
    }

    /// With every chunk shorter than 2·tp rows, what counts is whether some rank gets no row: at TP4, chunks of 4, 6 and 7 rows reach every
    /// rank, 5 rows miss rank 2, and 2 or 3 rows miss more.
    #[test]
    fn short_chunks_apply_when_every_rank_owns_a_row() {
        let chunks = |rows: u32| vec![(3000, rows); 1024_u32.div_ceil(rows) as usize];
        for (rows, expected) in [(2, false), (3, false), (4, true), (5, false), (6, true), (7, true), (8, true)] {
            assert_eq!(RULE.applies(&chunks(rows)), expected, "{rows} rows");
        }
        // Exactly 1024 rows in total, and one chunk less.
        assert!(RULE.applies(&vec![(3000, 4); 256]) && !RULE.applies(&vec![(3000, 4); 255]));
        // Another chunk gives that rank a row.
        assert!(RULE.applies(&[chunks(5), vec![(3000, 4)]].concat()));
    }

    #[test]
    fn rows_by_rank_match_the_engine_formula() {
        for tp_size in [2, 4, 8, 16] {
            let rule = QueryShardRule { tp_size, ..RULE };
            let chunk_rows: Vec<u32> = (2..=40).chain([1000, 2048]).collect();
            let pairs: Vec<(u32, u32)> = chunk_rows.iter().map(|&rows| (0, rows)).collect();
            let mut owners = vec![u32::MAX; chunk_rows.iter().sum::<u32>() as usize];
            for (rank, segments) in rule.rows_by_rank(&pairs).iter().enumerate() {
                assert!(segments.windows(2).all(|pair| pair[0].first_row + pair[0].rows <= pair[1].first_row), "rows in ascending order");
                for segment in segments {
                    owners[segment.first_row as usize..(segment.first_row + segment.rows) as usize].fill(rank as u32);
                }
            }
            assert_eq!(owners, engine_owners(&chunk_rows, tp_size), "TP{tp_size}");
        }
    }

    /// Requests with at most max_decode_rows rows are decodes in the engine: neither their rows nor their long contexts count.
    #[test]
    fn requests_short_enough_to_decode_do_not_count() {
        assert!(!RULE.applies(&[(5000, 1), (2048, 1023)]), "1023 rows + a 1-row continuation");
        assert!(!RULE.applies(&[(2048, 1023), (0, 1)]), "the same for a new one-token request");
        assert!(!RULE.applies(&[(5000, 1), (0, 2048)]), "only the continued request's context exceeds top-k");
        assert!(RULE.applies(&[(5000, 1), (2048, 1024)]));
        // 7 draft tokens: up to 8 rows is a decode.
        let speculative = QueryShardRule { max_decode_rows: 8, ..RULE };
        assert!(!speculative.applies(&[(3000, 8); 256]) && speculative.applies(&[(3000, 9); 256]));
        assert!(!speculative.applies(&[(5000, 8), (2048, 1016)]));
    }

    /// The ranks' real rows: neither equal nor bounded by the priced share. A request that runs as a decode is whole on every rank.
    #[test]
    fn each_rank_launches_its_own_rows() {
        let priced = RULE.attach_share_and_rows(batch(vec![(4096, 1027), (0, 1)], 8));
        let ranks: Vec<IterationBatch> = (0..4).map(|rank| batch_of_rank(&priced, rank).unwrap()).collect();
        assert_eq!(ranks.iter().map(|own| own.resolve_row_count(SHARED_PREFILL_ROWS)).collect::<Vec<_>>(), [258, 257, 259, 257]);
        for own in &ranks {
            let share = own.step(crate::batch::BatchStep::Named(PREFILL_SHARE));
            assert_eq!(share.token_count, own.resolve_row_count(SHARED_PREFILL_ROWS));
            assert_eq!(share.prefill_chunk_pairs[1], (0, 1));
            assert_eq!(own.resolve_row_count(DECODE_AND_SHARED_ROWS), 8 + share.token_count);
        }
        assert!(batch_of_rank(&RULE.attach_share_and_rows(batch(vec![(0, 100)], 8)), 0).is_none());
    }

    /// 1024 sharded rows at TP4 are 256 per rank; the 4-row continuation, a decode for 7 draft tokens, stays whole.
    #[test]
    fn a_chunk_that_runs_as_a_decode_is_whole_in_every_share() {
        let sharded = QueryShardRule { max_decode_rows: 8, ..RULE }.attach_share_and_rows(batch(vec![(2048, 1024), (5000, 4)], 0));
        assert_eq!(sharded.resolve_row_count(SHARED_PREFILL_ROWS), 260);
        for rank in 0..4 {
            let own = batch_of_rank(&sharded, rank).unwrap();
            assert_eq!(own.resolve_row_count(SHARED_PREFILL_ROWS), 260);
            assert_eq!(own.step(crate::batch::BatchStep::Named(PREFILL_SHARE)).prefill_chunk_pairs[1], (5000, 4));
        }
    }

    #[test]
    fn a_share_keeps_the_mean_causal_span() {
        let sharded = RULE.attach_share_and_rows(batch(vec![(2048, 2048), (100, 10)], 64));
        assert!(shard_q().is_met(&sharded));
        // 512 rows with mean position 2048 + 1024, the same as the whole chunk.
        assert_eq!(sharded.step(crate::batch::BatchStep::Named(PREFILL_SHARE)).prefill_chunk_pairs, [(2816, 512), (103, 3)]);
        assert_eq!((sharded.resolve_row_count(SHARED_PREFILL_ROWS), sharded.resolve_row_count(DECODE_AND_SHARED_ROWS)), (515, 579));
        let whole = RULE.attach_share_and_rows(batch(vec![(0, 2000)], 3));
        assert!(!shard_q().is_met(&whole));
        assert_eq!(whole.resolve_row_count(SHARED_PREFILL_ROWS), 2000);
    }
}
