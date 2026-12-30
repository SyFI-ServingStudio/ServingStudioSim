//! Batches: symbols while recording, the concrete values of one iteration while evaluating.
//!
//! Forward is recorded once and never sees a concrete batch. A dimension that changes per iteration is a [`RowCountSource`] symbol, and a
//! kernel that reads the request list (attention) takes a [`RequestSet`]. Each iteration the deployment builds an [`IterationBatch`] from
//! `UnifiedArchInput`, on which the kernels' Input expressions are evaluated.
//!
//! An iteration can carry several batches, as a tree:
//! - `rank_batches[r]`: the batch of rank r, for calls in `dsl::per_rank_with_local_batch`;
//! - `named_batches`: batches the deployment derives by engine rules (bounded replay keeping each request's last 128 rows, a draft
//!   model's own batch, the same tokens split into ranks another way), for calls in `dsl::on_batch(name, …)`.
//!
//! Both regions nest freely; each call records the path from the whole iteration's batch to its own ([`BatchPath`]). The DSL only says
//! which batch to use. How to compute it is up to the deployment, so model code has no engine rules. Row counts and conditions can also
//! refer to values the deployment names ([`RowCountSource::Named`], [`BatchPredicate::flag`]).

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::fmt;

use contract::{ArchGroupInput, SpeculativeArchGroupInput, split_short_appends};
use crate::query_shard::QueryShardRule;

/// A row count that changes per iteration.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowCountSource {
    /// Real tokens (`ArchGroupInput::batch_tokens`). Row order as in vLLM: the decode requests' rows, then the prefill requests'.
    Tokens,
    /// Tokens padded for the CUDA graph its kernels launch with. The capture sizes: [`IterationBatch::with_graph_padding`].
    PaddedTokens,
    /// Requests: one row each (lm_head computes only each request's last token).
    Requests,
    /// Decode requests (not the prefill requests of a mixed batch).
    DecodeRequests,
    /// The decode requests' rows: more than the requests when a request verifies draft tokens.
    DecodeRows,
    /// New tokens of the prefill requests (chunked ones included) in this iteration.
    PrefillTokens,
    /// Sum over the prefill requests of the prefix tokens already in cache.
    PrefillPrefixTokens,
    /// Tokens after the EP all-gather: the sum of PaddedTokens over the DP ranks ([`IterationBatch::rank_batches`]).
    GatheredTokens,
    /// One fixed-size chunk of Tokens (chunked cross entropy): min(chunk_tokens, Tokens) rows. The number of chunks follows from the
    /// token count known while recording (a training micro-batch is fixed); whoever records it makes Tokens divisible by chunk_tokens.
    TokenChunk { chunk_tokens: u32 },
    /// A row count the deployment gives ([`IterationBatch::with_row_count`]), such as the rows that need logits.
    Named(&'static str),
}

thread_local! {
    static PRINTED_NAMES: RefCell<Option<BTreeSet<&'static str>>> = const { RefCell::new(None) };
}

/// Prints like a derived `Debug`, and tells [`names_printed_by`] about a name.
impl fmt::Debug for RowCountSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RowCountSource::Tokens => formatter.write_str("Tokens"),
            RowCountSource::PaddedTokens => formatter.write_str("PaddedTokens"),
            RowCountSource::Requests => formatter.write_str("Requests"),
            RowCountSource::DecodeRequests => formatter.write_str("DecodeRequests"),
            RowCountSource::DecodeRows => formatter.write_str("DecodeRows"),
            RowCountSource::PrefillTokens => formatter.write_str("PrefillTokens"),
            RowCountSource::PrefillPrefixTokens => formatter.write_str("PrefillPrefixTokens"),
            RowCountSource::GatheredTokens => formatter.write_str("GatheredTokens"),
            RowCountSource::TokenChunk { chunk_tokens } => formatter.debug_struct("TokenChunk").field("chunk_tokens", chunk_tokens).finish(),
            RowCountSource::Named(name) => {
                PRINTED_NAMES.with_borrow_mut(|names| if let Some(names) = names { names.insert(name); });
                formatter.debug_tuple("Named").field(name).finish()
            }
        }
    }
}

/// Runs `print` and returns the names of the row counts it printed. An op's fold key prints all its fields, nested ops included, so this
/// lists every named row count the op can look up without each op listing its own.
pub(crate) fn names_printed_by<Out>(print: impl FnOnce() -> Out) -> (Out, BTreeSet<&'static str>) {
    PRINTED_NAMES.set(Some(BTreeSet::new()));
    let out = print();
    (out, PRINTED_NAMES.take().unwrap())
}

/// A set of requests, per iteration.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RequestSet {
    /// All prefill requests (chunked ones included) and all decode requests.
    All,
}

/// A decode request in this iteration. Plain decoding computes and accepts 1 row; speculative verify computes drafts + 1 rows, and the
/// deployment says how many are accepted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DecodeRequest {
    /// The context the last row sees, including all rows of this iteration.
    pub kv_len: u32,
    pub query_len: u32,
    pub committed_rows: u32,
}

impl DecodeRequest {
    /// Plain decoding: one row.
    pub fn single(kv_len: u32) -> Self {
        DecodeRequest { kv_len, query_len: 1, committed_rows: 1 }
    }
}

/// A step from a batch to one of its sub-batches.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BatchStep {
    /// `rank_batches[r]`.
    Rank(u32),
    /// The one of this name in `named_batches`.
    Named(&'static str),
}

/// The path from the whole iteration's batch to another; empty for the whole iteration.
pub type BatchPath = Vec<BatchStep>;

/// The concrete batch of one iteration.
#[derive(Clone, Debug, Default)]
pub struct IterationBatch {
    pub token_count: u32,
    /// Tokens after padding; equal to token_count without a CUDA graph.
    pub padded_token_count: u32,
    pub request_count: u32,
    /// `(prefix_len, append_len)` of each prefill / chunked request.
    pub prefill_chunk_pairs: Vec<(u32, u32)>,
    pub decode_requests: Vec<DecodeRequest>,
    /// The whole iteration, attention included, replays one CUDA graph: host-side shortcuts that depend on the batch do not apply.
    pub replays_full_graph: bool,
    /// Each rank's batch under DP attention, by rank index; empty for a deployment with one group.
    pub rank_batches: Vec<IterationBatch>,
    /// Other batches the deployment computes, by name.
    pub named_batches: Vec<(&'static str, IterationBatch)>,
    /// Row counts and conditions the deployment gives, by name.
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

    /// A speculative decoding group: token_count includes every verify row of the decode requests, request_count still counts requests.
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
        assert!(self.named_batches.iter().all(|(existing, _)| *existing != name), "batch {name} is given twice");
        self.named_batches.push((name, batch));
        self
    }

    pub fn with_row_count(mut self, name: &'static str, row_count: u32) -> Self {
        assert!(self.named_row_counts.iter().all(|(existing, _)| *existing != name), "row count {name} is given twice");
        self.named_row_counts.push((name, row_count));
        self
    }

    pub fn with_flag(mut self, name: &'static str, value: bool) -> Self {
        assert!(self.flags.iter().all(|(existing, _)| *existing != name), "flag {name} is given twice");
        self.flags.push((name, value));
        self
    }

    /// One step to a sub-batch. Panics if the deployment did not give it, since that is a wiring error.
    pub fn step(&self, step: BatchStep) -> &IterationBatch {
        match step {
            BatchStep::Rank(rank_index) => self.batch_for_rank(rank_index),
            BatchStep::Named(name) => named(&self.named_batches, name, "batch"),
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
        *named(&self.flags, name, "flag")
    }

    pub fn decode_request_count(&self) -> u32 {
        self.decode_requests.len() as u32
    }

    /// Rows of all decode requests in this iteration (more than the requests when verifying drafts).
    pub fn decode_row_count(&self) -> u32 {
        self.decode_requests.iter().map(|request| request.query_len).sum()
    }

    /// The context length of each decode request.
    pub fn decode_kv_lens(&self) -> Vec<u32> {
        self.decode_requests.iter().map(|request| request.kv_len).collect()
    }

    pub fn longest_decode_context(&self) -> Option<u32> {
        self.decode_requests.iter().map(|request| request.kv_len).max()
    }

    pub fn prefill_token_count(&self) -> u32 {
        self.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).sum()
    }

    /// What a DP rank without requests runs while another rank has work: one decode request of `rows` rows, of which nothing is sampled
    /// (vLLM `execute_dummy_batch`, `vllm/v1/worker/gpu_worker.py`). The engine marks its rows as padding, so no expert gets them.
    pub fn dummy_decode(rows: u32) -> Self {
        IterationBatch {
            token_count: rows,
            padded_token_count: rows,
            decode_requests: vec![DecodeRequest { kv_len: rows, query_len: rows, committed_rows: rows }],
            ..Default::default()
        }
    }

    /// [`Self::from_rank_batches`] where the ranks without tokens run [`Self::dummy_decode`] of one row, as long as any rank has tokens.
    /// The iteration's own token_count leaves the dummy rows out.
    pub fn from_data_parallel_ranks(mut rank_batches: Vec<IterationBatch>) -> Self {
        let token_count = rank_batches.iter().map(|rank_batch| rank_batch.token_count).sum();
        if token_count > 0 {
            for idle in rank_batches.iter_mut().filter(|rank_batch| rank_batch.token_count == 0) {
                *idle = Self::dummy_decode(1);
            }
        }
        IterationBatch { token_count, ..Self::from_rank_batches(rank_batches) }
    }

    /// One iteration of DP attention. The deployment has already settled each rank's batch (padding, a dummy batch for an empty rank).
    /// token_count, padded_token_count and request_count are sums over the ranks; request lists are concatenated in rank order.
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

    /// The batch of one rank inside a `dsl::per_rank_with_local_batch` region.
    pub fn batch_for_rank(&self, rank_index: u32) -> &IterationBatch {
        self.rank_batches.get(rank_index as usize)
            .unwrap_or_else(|| panic!("the batch has only {} ranks, no rank {rank_index}", self.rank_batches.len()))
    }

    /// Only decode requests.
    pub fn is_pure_decode(&self) -> bool {
        self.prefill_chunk_pairs.is_empty()
    }

    /// Runs prefill requests that append one token to a prefix as decodes, as vLLM's attention metadata does. Counts stay the same.
    pub fn with_short_appends_as_decodes(mut self) -> Self {
        let (prefills, appended_contexts) = split_short_appends(&self.prefill_chunk_pairs);
        self.prefill_chunk_pairs = prefills;
        self.decode_requests.extend(appended_contexts.into_iter().map(DecodeRequest::single));
        self
    }

    /// Pads the tokens to their CUDA graph ([`graph_padded_tokens`]).
    pub fn with_graph_padding(mut self, sorted_sizes: &[u32]) -> Self {
        self.padded_token_count = graph_padded_tokens(sorted_sizes, self.token_count);
        self
    }

    /// A uniform decode step that replays one whole graph. The engine pads such a step with requests, and a replayed launch keeps the size
    /// it was captured at, so attention runs the padding requests too: `token_count` and the decode requests grow to `padded_token_count`,
    /// request_count stays. The padding requests have an empty context in the engine; here the shortest that holds their rows.
    ///
    /// Source: vLLM `compilation/breakable_cudagraph.py` (a FULL graph is captured without the eager break in attention) and the B200
    /// captures of GLM-5.2 and GLM-5.3-Flash, where a decode step's whole forward is one graph launch.
    pub fn with_whole_graph_replay(mut self, rows_per_request: u32) -> Self {
        let requests = (self.padded_token_count / rows_per_request) as usize;
        assert!(self.is_pure_decode() && requests >= self.decode_requests.len(), "a whole graph holds {requests} requests, not {self:?}");
        self.token_count = self.padded_token_count;
        self.replays_full_graph = true;
        self.decode_requests.resize(requests, DecodeRequest { kv_len: rows_per_request, query_len: rows_per_request, committed_rows: 0 });
        self
    }

    pub fn resolve_row_count(&self, source: RowCountSource) -> u32 {
        self.find_row_count(source).unwrap_or_else(|| match source {
            RowCountSource::Named(name) => not_given(&self.named_row_counts, name, "row count"),
            _ => panic!("{source:?} only has a value in an iteration with per-rank batches"),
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

/// Finds a value by name; the table is short, so linearly. The name is nearly always the same constant, so addresses are compared first:
/// every slot reads a row count per iteration, and comparing contents is slower.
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
    panic!("the deployment did not give {kind} {name} (gave {given:?})")
}

/// The rows a step of `token_count` tokens launches: the smallest captured graph that holds them, or the tokens themselves above the
/// largest graph (the step runs eager). `sorted_sizes` ascends.
pub fn graph_padded_tokens(sorted_sizes: &[u32], token_count: u32) -> u32 {
    sorted_sizes.get(sorted_sizes.partition_point(|&size| size < token_count)).copied().unwrap_or(token_count)
}

/// Whether the token count fits the largest capture size (`sorted_sizes` ascends).
pub fn fits_capture(sorted_sizes: &[u32], token_count: u32) -> bool {
    sorted_sizes.last().is_some_and(|&largest| token_count <= largest)
}

/// A condition per iteration: a symbol while recording, decided on the [`IterationBatch`] while evaluating.
#[derive(Clone, Debug, PartialEq)]
pub enum BatchCondition {
    RowCountAtMost { row_count_source: RowCountSource, limit: u32 },
    /// This iteration has prefill requests (chunked ones included).
    HasPrefill,
    /// It has prefill requests, and none has a context (prefix plus the tokens of this iteration) above limit.
    PrefillContextsAtMost { limit: u32 },
    /// A prefill request continues a prefix already in cache (later chunks of a chunked prefill, a prefix hit).
    HasPrefillPrefix,
    /// A condition the deployment gives ([`IterationBatch::with_flag`]).
    Flag(&'static str),
}

/// A condition or its negation, attached to the calls of a `dsl::when` region. Where it fails, their slots write zeros and still record
/// the Input, so the slot layout does not depend on the batch.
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

    /// There are prefill requests, and no context is above limit.
    pub fn prefill_contexts_at_most(limit: u32) -> Self {
        BatchPredicate { condition: BatchCondition::PrefillContextsAtMost { limit }, expected_result: true }
    }

    /// A prefill request has a prefix already in cache.
    pub fn has_prefill_prefix() -> Self {
        BatchPredicate { condition: BatchCondition::HasPrefillPrefix, expected_result: true }
    }

    /// A condition the deployment gives. The deployment works out which path the engine takes; the model only refers to the name.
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
    use contract::SpeculativeDecodeInput;

    /// An idle rank runs the engine's dummy request beside a busy one, and nothing when no rank has work.
    #[test]
    fn an_idle_data_parallel_rank_runs_one_dummy_decode() {
        let rank = |token_count: u32| IterationBatch { token_count, padded_token_count: token_count, request_count: token_count, ..Default::default() };
        let step = IterationBatch::from_data_parallel_ranks(vec![rank(8), rank(0)]);
        assert_eq!((step.token_count, step.padded_token_count, step.request_count), (8, 9, 8));
        assert_eq!((step.batch_for_rank(1).token_count, step.batch_for_rank(1).decode_kv_lens()), (1, vec![1]));
        let idle = IterationBatch::from_data_parallel_ranks(vec![rank(0), rank(0)]);
        assert_eq!((idle.padded_token_count, idle.decode_request_count()), (0, 0));
    }

    #[test]
    fn graph_padding_rounds_up_to_the_next_captured_size() {
        let sizes = [1, 2, 4, 8, 16, 24];
        let padded = [1, 3, 5, 16, 17, 24, 25].map(|tokens| graph_padded_tokens(&sizes, tokens));
        assert_eq!(padded, [1, 4, 8, 16, 24, 24, 25]);
        assert_eq!(graph_padded_tokens(&[], 7), 7);
    }

    #[test]
    fn a_whole_graph_pads_with_requests() {
        let batch = IterationBatch { token_count: 12, request_count: 2, decode_requests: vec![DecodeRequest { kv_len: 900, query_len: 6, committed_rows: 1 }; 2], ..Default::default() };
        let padded = batch.with_graph_padding(&[6, 24]).with_whole_graph_replay(6);
        assert_eq!((padded.token_count, padded.request_count, padded.decode_request_count(), padded.decode_row_count()), (24, 2, 4, 24));
        assert_eq!(padded.decode_kv_lens(), [900, 900, 6, 6]);
    }

    /// Speculative verify counts rows and requests apart; a short append becomes a one-row decode and changes neither count.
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
