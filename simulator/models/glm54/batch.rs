//! Turns one iteration's input into the batch `forward` runs on: which requests the engine runs as decodes, and the CUDA graph the
//! data-parallel ranks replay together.

use contract::{runs_as_decode, SpeculativeArchGroupInput, SpeculativeArchInput};
use kernel::kernels::MAX_LAUNCH_QUERY_ROWS;
use language::batch::{fits_capture, graph_padded_tokens, BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};
use model_shared::dflash2_draft::draft_batches;

use crate::programs::data_parallel::Glm54DataParallel;

/// Rows a rank launches outside attention: the busiest rank's CUDA graph, or the rank's own rows in an eager step.
pub const GRAPH_ROWS: RowCountSource = RowCountSource::Named("graph_rows");
/// The rows that go to experts: a rank's own, without padding.
pub const SCHEDULED_ROWS: RowCountSource = RowCountSource::Named("scheduled_rows");
/// Rows that need logits: every verify row, plus one per prefill request.
pub const LOGITS_ROWS: RowCountSource = RowCountSource::Named("logits_rows");

/// Attention's rows, grouped by the engine's decode / prefill split. Verify requests count at full width, so rows can exceed tokens.
/// `PaddedTokens` are the CUDA graph's, for the kernels that stay inside it.
pub const ATTENTION: &str = "attention";
/// In the attention batch: its prefill requests alone.
pub const PREFILL_REQUESTS: &str = "prefill_requests";
/// In the attention batch: its decode requests alone.
pub const DECODE_REQUESTS: &str = "decode_requests";
/// In the attention batch: v_up quantizes its output in the same launch.
pub const VALUE_QUANTIZED_WITH_UP: &str = "value_quantized_with_up";

/// The most rows v_up runs through a GEMV per head, which does not quantize (vLLM `Fp8Gemv.MAX_TOKENS`).
const HEAD_GEMV_MAX_ROWS: u32 = 2;

pub fn has_rows(row_count_source: RowCountSource) -> BatchPredicate {
    BatchPredicate::row_count_at_most(row_count_source, 0).negated()
}

fn rows(token_count: u32, request_count: usize) -> IterationBatch {
    IterationBatch { token_count, padded_token_count: token_count, request_count: request_count as u32, ..Default::default() }
}

/// One rank's step, each request on the side where the DSA indexer runs it.
struct RankStep {
    rows: u32,
    request_count: usize,
    logits_rows: u32,
    prefill_chunk_pairs: Vec<(u32, u32)>,
    /// Each runs verify_width rows.
    decode_contexts: Vec<u32>,
}

impl RankStep {
    fn prefill_rows(&self) -> u32 {
        self.prefill_chunk_pairs.iter().map(|&(_, appended)| appended).sum()
    }

    fn attention_rows(&self, verify_width: u32) -> u32 {
        self.prefill_rows() + self.decode_contexts.len() as u32 * verify_width
    }

    /// Whether one graph can hold the whole step: only decode requests, all at the full width.
    fn is_uniform_decode(&self, verify_width: u32) -> bool {
        self.prefill_chunk_pairs.is_empty() && self.attention_rows(verify_width) == self.rows
    }

    fn batch(&self, group: &SpeculativeArchGroupInput, graph_rows: u32, whole_graph: bool, verify_width: u32) -> IterationBatch {
        IterationBatch {
            padded_token_count: graph_rows,
            decode_requests: group.decode_requests.iter().map(|request| DecodeRequest::single(request.kv_len)).collect(),
            ..rows(self.rows, self.request_count)
        }
            .with_row_count("logits_rows", self.logits_rows)
            .with_row_count("graph_rows", graph_rows)
            .with_row_count("scheduled_rows", group.batch_tokens)
            .with_named_batch(ATTENTION, self.attention_batch(graph_rows, whole_graph, verify_width))
    }

    fn attention_batch(&self, graph_rows: u32, whole_graph: bool, verify_width: u32) -> IterationBatch {
        let own_rows = self.attention_rows(verify_width);
        let mut attention = IterationBatch {
            padded_token_count: graph_rows.max(own_rows),
            prefill_chunk_pairs: self.prefill_chunk_pairs.clone(),
            decode_requests: self.decode_contexts.iter().map(|&kv_len| DecodeRequest { kv_len, query_len: verify_width, committed_rows: 0 }).collect(),
            ..rows(own_rows, self.request_count)
        };
        if whole_graph {
            attention = attention.with_whole_graph_replay(verify_width);
        }
        let prefills = IterationBatch { prefill_chunk_pairs: self.prefill_chunk_pairs.clone(), ..rows(self.prefill_rows(), self.prefill_chunk_pairs.len()) };
        let decodes = IterationBatch { decode_requests: attention.decode_requests.clone(), ..rows(attention.decode_row_count(), attention.decode_requests.len()) };
        let quantizes = whole_graph && attention.token_count > HEAD_GEMV_MAX_ROWS;
        attention.with_named_batch(PREFILL_REQUESTS, prefills).with_named_batch(DECODE_REQUESTS, decodes).with_flag(VALUE_QUANTIZED_WITH_UP, quantizes)
    }
}

impl Glm54DataParallel {
    /// Checks the input and builds the batch. draft_tokens is the deployment's.
    pub(crate) fn iteration_batch(&self, input: &SpeculativeArchInput, draft_tokens: u32) -> Result<IterationBatch, String> {
        if input.draft_tokens != draft_tokens {
            return Err(format!("draft_tokens {} differs from the deployment's {draft_tokens}", input.draft_tokens));
        }
        if input.groups.len() != usize::from(self.ep_size) {
            return Err(format!("expected {} groups, one per data-parallel rank, got {}", self.ep_size, input.groups.len()));
        }
        let verify_width = draft_tokens + 1;
        let mut ranks = input.groups.iter().enumerate()
            .map(|(rank, group)| rank_step(group, draft_tokens, self.max_model_len).map_err(|reason| format!("rank {rank}: {reason}")))
            .collect::<Result<Vec<_>, _>>()?;
        let given: Vec<u32> = ranks.iter().map(|rank| rank.rows).collect();
        if !input.tokens_per_source_rank.is_empty() && input.tokens_per_source_rank != given {
            return Err(format!("tokens_per_source_rank {:?} differs from the groups' {given:?}", input.tokens_per_source_rank));
        }
        if given.iter().all(|&rows| rows == 0) {
            return Err("an iteration needs at least one token".to_string());
        }
        // A rank without requests runs the engine's dummy batch, one decode request ([`IterationBatch::dummy_decode`]).
        for idle in ranks.iter_mut().filter(|rank| rank.rows == 0) {
            (idle.rows, idle.decode_contexts) = (verify_width, vec![verify_width]);
        }
        // The ranks agree on the lowest mode (vLLM `dp_utils.py`, `_synchronize_dp_ranks`): if the busiest one fits a graph, all replay
        // that one, and one prefilling rank breaks every rank's graph at attention.
        let busiest = ranks.iter().map(|rank| rank.rows).max().unwrap_or(0);
        let sizes = &self.cudagraph_capture_sizes;
        let graph = fits_capture(sizes, busiest).then(|| graph_padded_tokens(sizes, busiest));
        if let Some(rows) = graph.filter(|rows| rows.checked_mul(u32::from(self.ep_size)).is_none()) {
            return Err(format!("{} ranks that each replay a graph of {rows} rows overflow the row count", self.ep_size));
        }
        let whole_graph = graph.is_some() && ranks.iter().all(|rank| rank.is_uniform_decode(verify_width));
        let batches = ranks.iter().zip(&input.groups).map(|(rank, group)| {
            let batch = rank.batch(group, graph.unwrap_or(rank.rows), whole_graph, verify_width);
            if draft_tokens == 0 { batch } else { draft_batches(batch, group, draft_tokens) }
        }).collect();
        Ok(IterationBatch::from_rank_batches(batches).with_row_count("scheduled_rows", given.iter().sum()))
    }
}

/// Checks one rank's requests and puts each on its side.
fn rank_step(group: &SpeculativeArchGroupInput, draft_tokens: u32, max_model_len: u32) -> Result<RankStep, String> {
    let (mut prefill_chunk_pairs, mut short_contexts) = (Vec::new(), Vec::new());
    for (request, &(prefix, appended)) in group.prefill_chunk_pairs.iter().enumerate() {
        let context = u64::from(prefix) + u64::from(appended);
        if appended == 0 || context > u64::from(max_model_len) {
            return Err(format!("prefill request {request} appends {appended} tokens to {prefix}; it must append some and stay within {max_model_len}"));
        }
        if runs_as_decode(prefix, appended) { short_contexts.push(prefix + appended) } else { prefill_chunk_pairs.push((prefix, appended)) }
    }
    let mut decode_contexts = Vec::with_capacity(group.decode_requests.len());
    for (request, decode) in group.decode_requests.iter().enumerate() {
        let clipped = decode.check_verify_row(draft_tokens, max_model_len).map_err(|reason| format!("decode request {request}: {reason}"))?;
        if clipped { short_contexts.push(decode.kv_len) } else { decode_contexts.push(decode.kv_len) }
    }
    let prefill_tokens: u64 = group.prefill_chunk_pairs.iter().map(|&(_, appended)| u64::from(appended)).sum();
    let decode_tokens: u64 = group.decode_requests.iter().map(|decode| u64::from(decode.query_len)).sum();
    let given = [group.prefill_tokens, group.decode_tokens, group.batch_tokens].map(u64::from);
    let expected = [prefill_tokens, decode_tokens, prefill_tokens + decode_tokens];
    if given != expected {
        return Err(format!("(prefill, decode, total) token counts {given:?} do not match the request lists' {expected:?}"));
    }
    if group.batch_tokens > MAX_LAUNCH_QUERY_ROWS {
        return Err(format!("{} token rows; the sparse attention launch takes at most {MAX_LAUNCH_QUERY_ROWS}", group.batch_tokens));
    }
    // The indexer splits by query length: one token appended to a prefix, or a verify clipped at max_model_len, is a decode. The
    // decode launch is uniform, so each is priced at the full width.
    decode_contexts.extend(short_contexts.into_iter().map(|context| context.max(draft_tokens + 1)));
    Ok(RankStep {
        rows: group.batch_tokens,
        request_count: group.prefill_chunk_pairs.len() + group.decode_requests.len(),
        logits_rows: group.prefill_chunk_pairs.len() as u32 + group.decode_tokens,
        prefill_chunk_pairs,
        decode_contexts,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use contract::SpeculativeDecodeInput;
    use language::batch::BatchStep;

    use super::*;

    const LIMIT: u32 = 131_072;

    /// One rank's input. decodes is (context, verify rows).
    pub(crate) fn speculative_group(prefill_chunk_pairs: &[(u32, u32)], decodes: &[(u32, u32)]) -> SpeculativeArchGroupInput {
        let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|&(_, appended)| appended).sum();
        let decode_tokens: u32 = decodes.iter().map(|&(_, rows)| rows).sum();
        SpeculativeArchGroupInput {
            batch_tokens: prefill_tokens + decode_tokens,
            prefill_tokens,
            decode_tokens,
            prefill_chunk_pairs: prefill_chunk_pairs.to_vec(),
            decode_requests: decodes.iter().map(|&(kv_len, query_len)| SpeculativeDecodeInput { kv_len, query_len, committed_rows: 1 }).collect(),
            total_kv_len: prefill_chunk_pairs.iter().map(|&(prefix, appended)| prefix + appended).chain(decodes.iter().map(|&(context, _)| context)).sum(),
        }
    }

    pub(crate) fn speculative_iteration(draft_tokens: u32, groups: Vec<SpeculativeArchGroupInput>) -> SpeculativeArchInput {
        SpeculativeArchInput { draft_tokens, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, ..Default::default() }
    }

    /// Two ranks; the graphs hold 8, 16 and 32 rows.
    fn batch(draft_tokens: u32, first: SpeculativeArchGroupInput, second: SpeculativeArchGroupInput) -> Result<IterationBatch, String> {
        let parallel = Glm54DataParallel { ep_size: 2, max_model_len: LIMIT, gpu_name: "NVIDIA B200".to_string(), cudagraph_capture_sizes: vec![8, 16, 32] };
        parallel.iteration_batch(&speculative_iteration(draft_tokens, vec![first, second]), draft_tokens)
    }

    fn attention(batch: &IterationBatch, rank: u32) -> &IterationBatch {
        batch.at_path(&[BatchStep::Rank(rank), BatchStep::Named(ATTENTION)])
    }

    fn decodes(attention: &IterationBatch) -> Vec<(u32, u32)> {
        attention.decode_requests.iter().map(|request| (request.kv_len, request.query_len)).collect()
    }

    /// Catches ranks that pad to graphs of their own, a graph used past the largest size, and experts that get the padding.
    #[test]
    fn ranks_pad_to_the_busiest_ranks_graph() {
        for (tokens, rows) in [(10, [16, 16]), (32, [32, 32]), (33, [33, 1])] {
            let batch = batch(0, speculative_group(&[(0, tokens)], &[]), speculative_group(&[], &[])).unwrap();
            assert_eq!([0, 1].map(|rank| batch.batch_for_rank(rank).resolve_row_count(GRAPH_ROWS)), rows);
            assert_eq!([0, 1].map(|rank| batch.batch_for_rank(rank).resolve_row_count(SCHEDULED_ROWS)), [tokens, 0]);
            assert_eq!(attention(&batch, 0).token_count, tokens);
            assert!(!attention(&batch, 0).replays_full_graph);
            // The idle rank's dummy request, of which nothing is sampled.
            assert_eq!((decodes(attention(&batch, 1)), batch.batch_for_rank(1).resolve_row_count(LOGITS_ROWS)), (vec![(1, 1)], 0));
        }
    }

    /// Catches attention left at a decode step's own rows, or an idle rank that keeps the others from replaying the whole graph.
    #[test]
    fn a_uniform_decode_step_fills_its_graph_with_requests() {
        let batch = batch(3, speculative_group(&[], &[(100, 4), (2_000, 4), (300, 4)]), speculative_group(&[], &[])).unwrap();
        assert_eq!(decodes(attention(&batch, 0)), [(100, 4), (2_000, 4), (300, 4), (4, 4)]);
        assert_eq!(decodes(attention(&batch, 1)), [(4, 4); 4]);
        let rank = batch.batch_for_rank(0);
        assert_eq!((rank.token_count, rank.request_count, rank.resolve_row_count(LOGITS_ROWS)), (12, 3, 12));
        assert!(attention(&batch, 0).replays_full_graph && attention(&batch, 0).flag(VALUE_QUANTIZED_WITH_UP));
    }

    /// Catches a step of decodes alone taken for a uniform one: the append and the clipped verify have fewer rows than attention runs, so
    /// the graph breaks at attention, whose rows then exceed the graph's.
    #[test]
    fn short_requests_keep_a_step_from_replaying_the_whole_graph() {
        let batch = batch(7, speculative_group(&[(900, 1)], &[(700, 8), (LIMIT - 1, 2)]), speculative_group(&[], &[])).unwrap();
        // Scheduled, graph, attention and attention's graph rows.
        let row_counts = [0, 1].map(|rank| {
            let (step, attention) = (batch.batch_for_rank(rank), attention(&batch, rank));
            assert!(!attention.replays_full_graph && !attention.flag(VALUE_QUANTIZED_WITH_UP));
            [step.resolve_row_count(SCHEDULED_ROWS), step.resolve_row_count(GRAPH_ROWS), attention.token_count, attention.padded_token_count]
        });
        assert_eq!(row_counts, [[11, 16, 24, 24], [0, 16, 8, 16]]);
        assert_eq!(batch.resolve_row_count(SCHEDULED_ROWS), 11);
        assert_eq!(decodes(attention(&batch, 0)), [(700, 8), (901, 8), (LIMIT - 1, 8)]);
    }

    /// Catches a one-token append after a prefix, or a verify clipped at the limit, priced as a prefill over its whole context.
    #[test]
    fn short_requests_run_as_full_width_decodes() {
        let batch = batch(3, speculative_group(&[(900, 1), (0, 1), (500, 5)], &[(LIMIT - 1, 2), (700, 4)]), speculative_group(&[], &[])).unwrap();
        let first = attention(&batch, 0);
        assert_eq!(decodes(first), [(700, 4), (901, 4), (LIMIT - 1, 4)]);
        assert_eq!(first.prefill_chunk_pairs, [(0, 1), (500, 5)]);
        // Attention has 6 prefill rows and 12 decode rows; the step has the 13 it was given.
        assert_eq!((first.token_count, batch.batch_for_rank(0).token_count), (18, 13));
        assert_eq!(first.step(BatchStep::Named(DECODE_REQUESTS)).token_count, 12);
        assert_eq!(first.step(BatchStep::Named(PREFILL_REQUESTS)).token_count, 6);
    }

    #[test]
    fn a_graph_too_large_to_count_is_refused() {
        let parallel = Glm54DataParallel { ep_size: 2, max_model_len: LIMIT, gpu_name: "NVIDIA B200".to_string(), cudagraph_capture_sizes: vec![1 << 31] };
        let step = speculative_iteration(0, vec![speculative_group(&[], &[(100, 1)]), speculative_group(&[], &[])]);
        assert!(parallel.iteration_batch(&step, 0).unwrap_err().contains("overflow"));
    }

    #[test]
    fn wrong_verify_steps_are_refused() {
        let idle = || speculative_group(&[], &[]);
        for (draft_tokens, group) in [
            // Too few rows away from the limit, and a context that does not hold them.
            (3, speculative_group(&[], &[(100, 1)])),
            (3, speculative_group(&[], &[(3, 4)])),
            (3, SpeculativeArchGroupInput { batch_tokens: 9, ..speculative_group(&[], &[(100, 4)]) }),
            (0, speculative_group(&[(0, 40_000), (0, 40_000)], &[])),
            (0, idle()),
        ] {
            assert!(batch(draft_tokens, group.clone(), idle()).is_err(), "{group:?}");
        }
    }
}
