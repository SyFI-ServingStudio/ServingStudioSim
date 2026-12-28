//! 批次：录制时只有符号，求值时代入这一迭代的具体值。
//!
//! 录制（forward 只跑一次）拿不到具体批次，所以 shape 里每迭代变化的维度写成 [`RowCountSource`] 符号，
//! 读请求列表的 kernel（attention）写 [`RequestSet`] 符号。每次迭代由部署从 `UnifiedArchInput`
//! 构造一个 [`IterationBatch`]，kernel 的 Input 表达式在它上面求值。
//!
//! 一个迭代可以带多份批次，成一棵树：
//! - `rank_batches[r]`：第 r 个 rank 的批次，`dsl::per_rank_with_local_batch` 里的调用用它；
//! - `named_batches`：部署按引擎规则另外算出的批次（例如 bounded replay 每个请求只留最后 128 行、draft 模型自己的批次、
//!   同一批 token 按另一种 rank 划分），`dsl::on_batch(名字, …)` 里的调用用它。
//!
//! 两种区域可以任意嵌套，每个调用记下从整个迭代的批次走到自己那份的路径（[`BatchPath`]）。DSL 只写“用哪份批次”，
//! 怎么算出这份批次是部署的事，模型代码里没有引擎规则。行数和条件同样可以引用部署给的命名值
//! （[`RowCountSource::Named`]、[`BatchPredicate::flag`]）。

use crate::arch::contract::{split_short_appends, ArchGroupInput, SpeculativeArchGroupInput};
use crate::unison::model::query_shard::QueryShardRule;

/// 每迭代变化的行数。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RowCountSource {
    /// 这一迭代的真实 token 数（`ArchGroupInput::batch_tokens`）。行序同 vLLM：先各 decode 请求的行，再各 prefill 请求的行。
    Tokens,
    /// CUDA graph 补齐后的 token 数：图里的 kernel 按它发射。部署给出捕获尺寸（[`IterationBatch::with_graph_padding`]）。
    PaddedTokens,
    /// 请求数：每个请求一行（lm_head 只算每个请求的最后一个 token）。
    Requests,
    /// decode 请求数（混合批次里 prefill 请求不算）。
    DecodeRequests,
    /// The decode requests' rows: more than the requests when a request verifies draft tokens.
    DecodeRows,
    /// prefill（含 chunked）请求这一迭代的新 token 数。
    PrefillTokens,
    /// prefill 请求已经在 cache 里的前文 token 数之和。
    PrefillPrefixTokens,
    /// EP all-gather 收齐的 token 数：各 DP rank 的 PaddedTokens 之和（[`IterationBatch::rank_batches`]）。
    GatheredTokens,
    /// Tokens 按固定大小切块后的一块（分块的 cross entropy）：行数 = min(chunk_tokens, Tokens)。块数由录制时已知的
    /// token 数决定（训练的 micro-batch 固定），录制方保证 Tokens 能被 chunk_tokens 整除。
    TokenChunk { chunk_tokens: u32 },
    /// 部署给的行数（[`IterationBatch::with_row_count`]），例如要算 logits 的行数。
    Named(&'static str),
}

/// 每迭代的请求集合。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RequestSet {
    /// 全部 prefill（含 chunked）请求和全部 decode 请求。
    All,
}

/// 一个 decode 请求这一迭代的形状。普通解码算 1 行、接受 1 行；投机验证算 draft 数 + 1 行，接受其中几行由部署给。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DecodeRequest {
    /// 最后一行能看到的上下文长度，含这一迭代的全部行。
    pub kv_len: u32,
    pub query_len: u32,
    pub committed_rows: u32,
}

impl DecodeRequest {
    /// 普通解码：一行。
    pub fn single(kv_len: u32) -> Self {
        DecodeRequest { kv_len, query_len: 1, committed_rows: 1 }
    }
}

/// 从一份批次走到它的一份子批次。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BatchStep {
    /// `rank_batches[r]`。
    Rank(u32),
    /// `named_batches` 里叫这个名字的。
    Named(&'static str),
}

/// 从整个迭代的批次走到某份批次的路径；空路径就是整个迭代。
pub type BatchPath = Vec<BatchStep>;

/// 一次迭代的具体批次。
#[derive(Clone, Debug, Default)]
pub struct IterationBatch {
    pub token_count: u32,
    /// 补齐后的 token 数；没有 CUDA graph 时等于 token_count。
    pub padded_token_count: u32,
    pub request_count: u32,
    /// 每个 prefill / chunked 请求的 `(prefix_len, append_len)`。
    pub prefill_chunk_pairs: Vec<(u32, u32)>,
    pub decode_requests: Vec<DecodeRequest>,
    /// 整个迭代重放一张捕获好的 CUDA graph（attention 也在图里）：host 侧按批次内容走的捷径都不生效。
    pub replays_full_graph: bool,
    /// DP attention 时每个 rank 的批次（按 rank 编号）；只有一个组的部署为空。
    pub rank_batches: Vec<IterationBatch>,
    /// 部署另外算出的批次，按名字取。
    pub named_batches: Vec<(&'static str, IterationBatch)>,
    /// 部署给的行数和条件，按名字取。
    pub named_row_counts: Vec<(&'static str, u32)>,
    pub flags: Vec<(&'static str, bool)>,
    /// How the prefill queries of this iteration are sharded over the ranks. The batch holds one priced share for all ranks;
    /// `query_shard::batch_of_rank` gives the rows of each.
    pub query_shard: Option<QueryShardRule>,
}

impl IterationBatch {
    pub fn from_group(group: &ArchGroupInput) -> Self {
        IterationBatch {
            token_count: group.batch_tokens,
            padded_token_count: group.batch_tokens,
            request_count: group.request_count(),
            prefill_chunk_pairs: group.prefill_chunk_pairs.clone(),
            decode_requests: group.decode_kv_lens.iter().map(|&kv_len| DecodeRequest::single(kv_len)).collect(),
            ..Default::default()
        }
    }

    /// 投机解码的一组：token_count 含每个 decode 请求的全部验证行，request_count 仍是请求数。
    pub fn from_speculative_group(group: &SpeculativeArchGroupInput) -> Self {
        IterationBatch {
            token_count: group.batch_tokens,
            padded_token_count: group.batch_tokens,
            request_count: group.request_count(),
            prefill_chunk_pairs: group.prefill_chunk_pairs.clone(),
            decode_requests: group.decode_requests.iter()
                .map(|request| DecodeRequest { kv_len: request.kv_len, query_len: request.query_len, committed_rows: request.committed_rows })
                .collect(),
            ..Default::default()
        }
    }

    pub fn with_named_batch(mut self, name: &'static str, batch: IterationBatch) -> Self {
        assert!(self.named_batches.iter().all(|(existing, _)| *existing != name), "批次 {name} 给了两次");
        self.named_batches.push((name, batch));
        self
    }

    pub fn with_row_count(mut self, name: &'static str, row_count: u32) -> Self {
        assert!(self.named_row_counts.iter().all(|(existing, _)| *existing != name), "行数 {name} 给了两次");
        self.named_row_counts.push((name, row_count));
        self
    }

    pub fn with_flag(mut self, name: &'static str, value: bool) -> Self {
        assert!(self.flags.iter().all(|(existing, _)| *existing != name), "条件 {name} 给了两次");
        self.flags.push((name, value));
        self
    }

    /// 走一步到子批次。部署没给就是接线错误，直接报错。
    pub fn step(&self, step: BatchStep) -> &IterationBatch {
        match step {
            BatchStep::Rank(rank_index) => self.batch_for_rank(rank_index),
            BatchStep::Named(name) => named(&self.named_batches, name, "批次"),
        }
    }

    pub fn at_path(&self, path: &[BatchStep]) -> &IterationBatch {
        path.iter().fold(self, |batch, &step| batch.step(step))
    }

    /// [`Self::at_path`], or None when the deployment did not give one of the batches on the way.
    pub fn find_at_path(&self, path: &[BatchStep]) -> Option<&IterationBatch> {
        path.iter().try_fold(self, |batch, &step| match step {
            BatchStep::Rank(rank_index) => batch.rank_batches.get(rank_index as usize),
            BatchStep::Named(name) => find_named(&batch.named_batches, name),
        })
    }

    pub fn flag(&self, name: &str) -> bool {
        *named(&self.flags, name, "条件")
    }

    /// decode 请求数。
    pub fn decode_request_count(&self) -> u32 {
        self.decode_requests.len() as u32
    }

    /// decode 请求这一迭代的总行数（投机验证时多于请求数）。
    pub fn decode_row_count(&self) -> u32 {
        self.decode_requests.iter().map(|request| request.query_len).sum()
    }

    /// 每个 decode 请求的上下文长度。
    pub fn decode_kv_lens(&self) -> Vec<u32> {
        self.decode_requests.iter().map(|request| request.kv_len).collect()
    }

    pub fn longest_decode_context(&self) -> Option<u32> {
        self.decode_requests.iter().map(|request| request.kv_len).max()
    }

    pub fn prefill_token_count(&self) -> u32 {
        self.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).sum()
    }

    /// DP attention 的一次迭代：各 rank 的批次已按部署规则定好（补齐、空 rank 的 dummy 批次）。
    /// 整个迭代的 token_count / padded_token_count / request_count 是各 rank 之和，请求列表按 rank 顺序拼接。
    pub fn from_rank_batches(rank_batches: Vec<IterationBatch>) -> Self {
        IterationBatch {
            token_count: rank_batches.iter().map(|rank_batch| rank_batch.token_count).sum(),
            padded_token_count: rank_batches.iter().map(|rank_batch| rank_batch.padded_token_count).sum(),
            request_count: rank_batches.iter().map(|rank_batch| rank_batch.request_count).sum(),
            prefill_chunk_pairs: rank_batches.iter().flat_map(|rank_batch| rank_batch.prefill_chunk_pairs.iter().copied()).collect(),
            decode_requests: rank_batches.iter().flat_map(|rank_batch| rank_batch.decode_requests.iter().copied()).collect(),
            replays_full_graph: rank_batches.iter().all(|rank_batch| rank_batch.replays_full_graph),
            rank_batches,
            ..Default::default()
        }
    }

    /// `dsl::per_rank_with_local_batch` 区域里第 rank 个 rank 的批次。
    pub fn batch_for_rank(&self, rank_index: u32) -> &IterationBatch {
        self.rank_batches.get(rank_index as usize)
            .unwrap_or_else(|| panic!("批次只有 {} 个 rank，没有 rank {rank_index}", self.rank_batches.len()))
    }

    /// 只有 decode 请求。
    pub fn is_pure_decode(&self) -> bool {
        self.prefill_chunk_pairs.is_empty()
    }

    /// 已有前缀、只追加一个 token 的 prefill 请求按 decode 跑（vLLM 的 attention 元数据就是这样分的）。token 数和请求数不变。
    pub fn with_short_appends_as_decodes(mut self) -> Self {
        let (prefills, appended_contexts) = split_short_appends(&self.prefill_chunk_pairs);
        self.prefill_chunk_pairs = prefills;
        self.decode_requests.extend(appended_contexts.into_iter().map(DecodeRequest::single));
        self
    }

    /// token 数补齐到不小于它的最小捕获尺寸；超过最大尺寸时不补（eager 执行）。`sorted_sizes` 升序、无重复。
    pub fn with_graph_padding(mut self, sorted_sizes: &[u32]) -> Self {
        self.padded_token_count = match sorted_sizes.binary_search(&self.token_count) {
            Ok(_) => self.token_count,
            Err(index) => sorted_sizes.get(index).copied().unwrap_or(self.token_count),
        };
        self
    }

    pub fn resolve_row_count(&self, source: RowCountSource) -> u32 {
        self.find_row_count(source).unwrap_or_else(|| match source {
            RowCountSource::Named(name) => not_given(&self.named_row_counts, name, "行数"),
            _ => panic!("{source:?} 只在带各 rank 批次的迭代里有值"),
        })
    }

    /// [`Self::resolve_row_count`], or None when this batch does not have that count.
    pub fn find_row_count(&self, source: RowCountSource) -> Option<u32> {
        Some(match source {
            RowCountSource::Tokens => self.token_count,
            RowCountSource::PaddedTokens => self.padded_token_count,
            RowCountSource::Requests => self.request_count,
            RowCountSource::DecodeRequests => self.decode_request_count(),
            RowCountSource::DecodeRows => self.decode_row_count(),
            RowCountSource::PrefillTokens => self.prefill_token_count(),
            RowCountSource::PrefillPrefixTokens => self.prefill_chunk_pairs.iter().map(|&(prefix_tokens, _)| prefix_tokens).sum(),
            RowCountSource::GatheredTokens => {
                if self.rank_batches.is_empty() {
                    return None;
                }
                self.rank_batches.iter().map(|rank_batch| rank_batch.padded_token_count).sum()
            }
            RowCountSource::TokenChunk { chunk_tokens } => chunk_tokens.min(self.token_count),
            RowCountSource::Named(name) => *find_named(&self.named_row_counts, name)?,
        })
    }
}

/// 按名字取部署给的值。表很短，线性找。名字几乎总是同一个常量，所以先比地址：每个 slot 每迭代都要取行数，按内容比较更慢。
fn find_named<'a, Value>(table: &'a [(&'static str, Value)], name: &str) -> Option<&'a Value> {
    table.iter().find(|(existing, _)| std::ptr::eq(*existing, name))
        .or_else(|| table.iter().find(|(existing, _)| *existing == name))
        .map(|(_, value)| value)
}

fn named<'a, Value>(table: &'a [(&'static str, Value)], name: &str, kind: &str) -> &'a Value {
    find_named(table, name).unwrap_or_else(|| not_given(table, name, kind))
}

fn not_given<Value>(table: &[(&'static str, Value)], name: &str, kind: &str) -> ! {
    let given: Vec<&str> = table.iter().map(|(existing, _)| *existing).collect();
    panic!("部署没有给{kind} {name}（给了 {given:?}）")
}

/// token 数放得进最大的捕获尺寸（`sorted_sizes` 升序）。
pub fn fits_capture(sorted_sizes: &[u32], token_count: u32) -> bool {
    sorted_sizes.last().is_some_and(|&largest| token_count <= largest)
}

/// 每迭代的条件：录制时是符号，求值时在 [`IterationBatch`] 上判断。
#[derive(Clone, Debug, PartialEq)]
pub enum BatchCondition {
    /// 行数不超过 limit。
    RowCountAtMost { row_count_source: RowCountSource, limit: u32 },
    /// 这一迭代有 prefill（含 chunked）请求。
    HasPrefill,
    /// 有 prefill 请求，而且每个的上下文（前文加这次的 token）都不超过 limit。
    PrefillContextsAtMost { limit: u32 },
    /// 有 prefill 请求接着已经在 cache 里的前文（chunked prefill 的后几段、前缀命中）。
    HasPrefillPrefix,
    /// 部署给的条件（[`IterationBatch::with_flag`]）。
    Flag(&'static str),
}

/// 条件或它的否定。`dsl::when` 区域里的调用带着它：不成立的迭代里，这些 slot 写零指标（Input 照常记录），
/// slot 布局不随批次变化。
#[derive(Clone, Debug, PartialEq)]
pub struct BatchPredicate {
    pub condition: BatchCondition,
    pub expected_result: bool,
}

impl BatchPredicate {
    pub fn row_count_at_most(row_count_source: RowCountSource, limit: u32) -> Self {
        BatchPredicate { condition: BatchCondition::RowCountAtMost { row_count_source, limit }, expected_result: true }
    }

    pub fn has_prefill() -> Self {
        BatchPredicate { condition: BatchCondition::HasPrefill, expected_result: true }
    }

    /// 有 prefill 请求，而且上下文都不超过 limit。
    pub fn prefill_contexts_at_most(limit: u32) -> Self {
        BatchPredicate { condition: BatchCondition::PrefillContextsAtMost { limit }, expected_result: true }
    }

    /// 有 prefill 请求带着已经在 cache 里的前文。
    pub fn has_prefill_prefix() -> Self {
        BatchPredicate { condition: BatchCondition::HasPrefillPrefix, expected_result: true }
    }

    /// 部署给的条件。引擎的走法（用不用某条路径）由部署算好，模型只引用名字。
    pub fn flag(name: &'static str) -> Self {
        BatchPredicate { condition: BatchCondition::Flag(name), expected_result: true }
    }

    pub fn negated(&self) -> Self {
        BatchPredicate { condition: self.condition.clone(), expected_result: !self.expected_result }
    }

    pub fn is_met(&self, batch: &IterationBatch) -> bool {
        let condition_holds = match &self.condition {
            BatchCondition::RowCountAtMost { row_count_source, limit } => batch.resolve_row_count(*row_count_source) <= *limit,
            BatchCondition::Flag(name) => batch.flag(name),
            BatchCondition::HasPrefill => !batch.prefill_chunk_pairs.is_empty(),
            BatchCondition::PrefillContextsAtMost { limit } =>
                !batch.prefill_chunk_pairs.is_empty() && batch.prefill_chunk_pairs.iter().all(|&(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens <= *limit),
            BatchCondition::HasPrefillPrefix => batch.prefill_chunk_pairs.iter().any(|&(prefix_tokens, _)| prefix_tokens > 0),
        };
        condition_holds == self.expected_result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::contract::SpeculativeDecodeInput;

    /// 投机验证：行数和请求数分开；短 append 变成一行的 decode，不动行数和请求数。
    #[test]
    fn speculative_group_keeps_rows_and_requests_apart() {
        let verify = |kv_len, committed_rows| SpeculativeDecodeInput { kv_len, query_len: 6, committed_rows };
        let group = SpeculativeArchGroupInput {
            batch_tokens: 16,
            prefill_tokens: 4,
            decode_tokens: 12,
            prefill_chunk_pairs: vec![(0, 3), (500, 1)],
            decode_requests: vec![verify(64, 2), verify(91, 6)],
            total_kv_len: 155,
        };
        let batch = IterationBatch::from_speculative_group(&group);
        assert_eq!((batch.token_count, batch.request_count, batch.decode_request_count(), batch.decode_row_count()), (16, 4, 2, 12));
        let batch = batch.with_short_appends_as_decodes();
        assert_eq!((batch.token_count, batch.request_count, batch.decode_row_count()), (16, 4, 13));
        assert_eq!(batch.prefill_chunk_pairs, [(0, 3)]);
        assert_eq!(batch.decode_requests[2], DecodeRequest::single(501));
        assert_eq!(batch.longest_decode_context(), Some(501));
    }
}
