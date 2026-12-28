//! vLLM 的 ShardQ（`attention_config.sparse_mla_shard_q`）：稀疏 MLA 的 prefill query 按 token 而不是按头分给 TP 组。
//! 这里是部署规则：哪些迭代走它、一个 rank 分到哪些行。GLM-5.3-Flash 和 Kimi K3.1 共用。
//!
//! 出处（vLLM 5629b2614）：`v1/attention/ops/shardq.py` 的 `build_shardq_split`、`zigzag_split`。Kimi 的参考引擎 c5db9bd35 里这两个函数逐行相同。

use crate::unison::batch::{BatchPredicate, IterationBatch, RowCountSource};

/// `attention_config.sparse_mla_shard_q_min_tokens` 的默认值。
pub const DEFAULT_MIN_PREFILL_TOKENS: u32 = 1024;

/// 一个 rank 分到的 prefill 块（[`QueryShardRule::rank_share`]），没有 decode 请求。
pub const PREFILL_SHARE: &str = "prefill_share";
/// 一个 rank 分到的 prefill 行数；不走 ShardQ 的迭代是全部 prefill 行。
pub const SHARED_PREFILL_ROWS: RowCountSource = RowCountSource::Named("shared_prefill_rows");
/// 全部 decode 行，后面接这个 rank 分到的 prefill 行。
pub const DECODE_AND_SHARED_ROWS: RowCountSource = RowCountSource::Named("decode_and_shared_rows");

/// Row counts every batch gets from [`QueryShardRule::attach_share_and_rows`].
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[SHARED_PREFILL_ROWS, DECODE_AND_SHARED_ROWS];

const SHARD_Q: &str = "shard_q";

/// 这一迭代的 prefill query 按 token 重新分片。
pub fn shard_q() -> BatchPredicate {
    BatchPredicate::flag(SHARD_Q)
}

#[derive(Clone, Copy, Debug)]
pub struct QueryShardRule {
    pub tp_size: u32,
    pub index_topk: u32,
    /// `attention_config.sparse_mla_shard_q_min_tokens`。
    pub min_prefill_tokens: u32,
    /// 这一步不超过这么多行的请求算 decode，不分片也不计入行数：1 + num_speculative_tokens。引擎把它们排在 prefill 之前
    /// （V2 model runner 的 `sort_batch_req_ids` 按行数排），`split_decodes_and_prefills` 只看行数，不看请求有没有前文。
    pub max_decode_rows: u32,
}

/// 一个 rank 分到的一段连续的 prefill 行。
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ShardedRows {
    /// 第几个 prefill 请求。
    pub request: u32,
    /// 从这一迭代的第一个 prefill 行数起。
    pub first_row: u32,
    pub rows: u32,
}

impl QueryShardRule {
    /// prefill 行够多、有 prefill 请求的上下文超过 top-k、每个 rank 至少分到一行。prefill_chunk_pairs 是 (前文, 这一步的行数)。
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

    /// 每个 rank 真正分到的行，按行号升序：每个请求的 len 行切成 2·tp 块，第 b 块是 [⌊b·len/2tp⌋, ⌊(b+1)·len/2tp⌋)，归第 min(b, 2tp−1−b) 个 rank。
    /// 空块和当 decode 跑的请求（[`Self::runs_as_decode`]）不列；first_row 只数其余的请求。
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

    /// 一个 rank 分到的 prefill 块；sharded 为假时是全部 prefill 块。每块的 query 按 zigzag 分给各 rank，平均因果跨度不变
    /// （`上下文 − append/2`），所以一个 rank 的那份等价于 `q' = ceil(append / tp)` 个 query、结尾在 `上下文 − append/2 + q'/2` 的一块。
    pub fn rank_share(&self, batch: &IterationBatch, sharded: bool) -> IterationBatch {
        let prefill_chunk_pairs: Vec<(u32, u32)> = batch.prefill_chunk_pairs.iter()
            .map(|&(prefix_tokens, appended_tokens)| {
                if !sharded {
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

    /// 把这一迭代走不走 ShardQ（[`shard_q`]）和一个 rank 的那份（[`PREFILL_SHARE`]）加进批次。
    pub fn attach_share(&self, batch: IterationBatch) -> IterationBatch {
        let sharded = self.applies(&batch.prefill_chunk_pairs);
        let share = self.rank_share(&batch, sharded);
        let batch = batch.with_named_batch(PREFILL_SHARE, share).with_flag(SHARD_Q, sharded);
        IterationBatch { query_shard: sharded.then_some(*self), ..batch }
    }

    /// [`Self::attach_share`]，另外给出按行数写 shape 要的 [`SHARED_PREFILL_ROWS`] 和 [`DECODE_AND_SHARED_ROWS`]。
    pub fn attach_share_and_rows(&self, batch: IterationBatch) -> IterationBatch {
        let decode_rows = batch.decode_row_count();
        let batch = self.attach_share(batch);
        let shared_rows = batch.named_batches.iter().find(|(name, _)| *name == PREFILL_SHARE).expect("刚加的").1.token_count;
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
    let mut rows_of_request = vec![0; batch.prefill_chunk_pairs.len()];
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
    use crate::unison::batch::DecodeRequest;

    const RULE: QueryShardRule = QueryShardRule { tp_size: 4, index_topk: 2048, min_prefill_tokens: DEFAULT_MIN_PREFILL_TOKENS, max_decode_rows: 1 };

    fn batch(prefill_chunk_pairs: Vec<(u32, u32)>, decode_requests: usize) -> IterationBatch {
        let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|&(_, tokens)| tokens).sum();
        let token_count = prefill_tokens + decode_requests as u32;
        IterationBatch { token_count, padded_token_count: token_count, request_count: (prefill_chunk_pairs.len() + decode_requests) as u32, prefill_chunk_pairs,
            decode_requests: vec![DecodeRequest::single(3000); decode_requests], ..Default::default() }
    }

    /// 引擎 `zigzag_split` 的写法：逐行算它在哪一块。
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
        assert!(!RULE.applies(&[(2048, 1023)]), "少于 1024 行");
        assert!(!RULE.applies(&[(0, 2048)]), "上下文不超过 top-k");
        assert!(!RULE.applies(&[]), "没有 prefill");
        assert!(!QueryShardRule { tp_size: 1, ..RULE }.applies(&[(2048, 2048)]), "TP1");
        assert!(!shard_q().is_met(&RULE.attach_share_and_rows(batch(vec![(2048, 1023)], 64))), "decode 行不算");
        assert!(QueryShardRule { min_prefill_tokens: 512, ..RULE }.applies(&[(2048, 512)]));
        assert!(!QueryShardRule { min_prefill_tokens: 2049, ..RULE }.applies(&[(2048, 2048)]));
    }

    /// 全部块都短于 2·tp 行时，看的是有没有 rank 一行也分不到：TP4 的 4、6、7 行每个 rank 都有，5 行缺第 2 个 rank，2、3 行缺更多。
    #[test]
    fn short_chunks_apply_when_every_rank_owns_a_row() {
        let chunks = |rows: u32| vec![(3000, rows); 1024_u32.div_ceil(rows) as usize];
        for (rows, expected) in [(2, false), (3, false), (4, true), (5, false), (6, true), (7, true), (8, true)] {
            assert_eq!(RULE.applies(&chunks(rows)), expected, "{rows} 行");
        }
        // 合计刚好 1024 行和少一块。
        assert!(RULE.applies(&vec![(3000, 4); 256]) && !RULE.applies(&vec![(3000, 4); 255]));
        // 别的块给那个 rank 补上一行。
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
                assert!(segments.windows(2).all(|pair| pair[0].first_row + pair[0].rows <= pair[1].first_row), "行号升序");
                for segment in segments {
                    owners[segment.first_row as usize..(segment.first_row + segment.rows) as usize].fill(rank as u32);
                }
            }
            assert_eq!(owners, engine_owners(&chunk_rows, tp_size), "TP{tp_size}");
        }
    }

    /// 行数不超过 max_decode_rows 的请求在引擎里算 decode：不计入 prefill 行数，它的长上下文也不算。
    #[test]
    fn requests_short_enough_to_decode_do_not_count() {
        assert!(!RULE.applies(&[(5000, 1), (2048, 1023)]), "1023 + 1 行的续接");
        assert!(!RULE.applies(&[(2048, 1023), (0, 1)]), "1 个 token 的新请求也一样");
        assert!(!RULE.applies(&[(5000, 1), (0, 2048)]), "只有那个续接的上下文超过 top-k");
        assert!(RULE.applies(&[(5000, 1), (2048, 1024)]));
        // 7 个 draft token：8 行以内算 decode。
        let speculative = QueryShardRule { max_decode_rows: 8, ..RULE };
        assert!(!speculative.applies(&[(3000, 8); 256]) && speculative.applies(&[(3000, 9); 256]));
        assert!(!speculative.applies(&[(5000, 8), (2048, 1016)]));
    }

    /// The ranks' real rows: neither equal nor bounded by the priced share, and without the requests that run as decodes.
    #[test]
    fn each_rank_launches_its_own_rows() {
        let priced = RULE.attach_share_and_rows(batch(vec![(4096, 1027), (0, 1)], 8));
        let ranks: Vec<IterationBatch> = (0..4).map(|rank| batch_of_rank(&priced, rank).unwrap()).collect();
        assert_eq!(ranks.iter().map(|own| own.resolve_row_count(SHARED_PREFILL_ROWS)).collect::<Vec<_>>(), [257, 256, 258, 256]);
        for own in &ranks {
            let share = own.step(crate::unison::batch::BatchStep::Named(PREFILL_SHARE));
            assert_eq!(share.token_count, own.resolve_row_count(SHARED_PREFILL_ROWS));
            assert_eq!(share.prefill_chunk_pairs.len(), 1, "the one-token request runs as a decode");
            assert_eq!(own.resolve_row_count(DECODE_AND_SHARED_ROWS), 8 + share.token_count);
        }
        assert!(batch_of_rank(&RULE.attach_share_and_rows(batch(vec![(0, 100)], 8)), 0).is_none());
    }

    #[test]
    fn a_share_keeps_the_mean_causal_span() {
        let sharded = RULE.attach_share_and_rows(batch(vec![(2048, 2048), (100, 10)], 64));
        assert!(shard_q().is_met(&sharded));
        // 512 行，位置平均值 2048 + 1024：和整块相同。
        assert_eq!(sharded.step(crate::unison::batch::BatchStep::Named(PREFILL_SHARE)).prefill_chunk_pairs, [(2816, 512), (103, 3)]);
        assert_eq!((sharded.resolve_row_count(SHARED_PREFILL_ROWS), sharded.resolve_row_count(DECODE_AND_SHARED_ROWS)), (515, 579));
        let whole = RULE.attach_share_and_rows(batch(vec![(0, 2000)], 3));
        assert!(!shard_q().is_met(&whole));
        assert_eq!(whole.resolve_row_count(SHARED_PREFILL_ROWS), 2000);
    }
}
