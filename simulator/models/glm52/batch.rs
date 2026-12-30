//! Turns one iteration's input into the batch `forward` runs on. The `normalize_*` functions in the deployment rules have already checked
//! the input and decided which side short appends and shortened verify requests go to; this file only builds the [`IterationBatch`].

use language::batch::{BatchPredicate, BatchStep, DecodeRequest, IterationBatch, RowCountSource};

#[derive(Clone, Debug)]
pub(crate) struct NormalizedGroup {
    pub(crate) batch_tokens: u32,
    /// Requests in this group, prefilling and decoding alike. An MTP draft pass
    /// forwards exactly this many rows, one endpoint per request.
    pub(crate) request_count: u32,
    /// Rows the sampler needs logits for: one per prefill request, and every
    /// decode query row, because a verify step scores all of them. This exceeds
    /// `request_count` by the drafted positions.
    pub(crate) logits_rows: u32,
    /// One entry per request, at that request's own KV length.
    pub(crate) endpoint_context_lens: Vec<u32>,
    pub(crate) attention_input: Glm52DsaAttnLocalInput,
}

/// Attention's rows, grouped by the engine's decode / prefill split. Verify requests count at full width, so rows can exceed tokens.
/// `PaddedTokens` are the CUDA graph's, for the kernels that stay inside it ([`with_graph_rows`]).
pub const ATTENTION: &str = "attention";
/// Rows that need logits: every verify row, plus one per prefill request.
pub const LOGITS_ROWS: RowCountSource = RowCountSource::Named("logits_rows");
/// Row counts the batches built here give.
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[LOGITS_ROWS];

/// In the attention batch: the (prefix, rows) that the indexer's prefill steps (read keys, score, top-k) run on. With the indexer sharded
/// by context they differ from the rank's own prefill requests, and a rank with no requests still has work.
pub const INDEXER_PREFILL: &str = "indexer_prefill";

/// In the attention batch, with the latent in host memory: the decode requests, whose selected rows may have to be loaded. A prefill chunk
/// is not one, short or long: `hisparse_prefill` says how it gets its prefix.
pub const HOST_KV_READERS: &str = "host_kv_readers";

pub fn has_rows(row_count_source: RowCountSource) -> BatchPredicate {
    BatchPredicate::row_count_at_most(row_count_source, 0).negated()
}

pub(super) fn rows(token_count: u32, request_count: u32) -> IterationBatch {
    IterationBatch { token_count, padded_token_count: token_count, request_count, ..Default::default() }
}

/// The [`ATTENTION`] batch. If only the longest context is given, every decode request is priced at it. verify_width: rows per request.
pub(super) fn attention_batch(input: &Glm52DsaAttnLocalInput, request_count: u32, verify_width: u32) -> IterationBatch {
    let contexts = match &input.decode {
        None => Vec::new(),
        Some(decode) => decode.context_lens.clone().unwrap_or_else(|| vec![decode.context_len; decode.batch_size as usize]),
    };
    let chunk_pairs = |query_cache_pairs: &[(u32, u32)]| -> Vec<(u32, u32)> { query_cache_pairs.iter().map(|&(queries, context)| (context - queries, queries)).collect() };
    let indexer_pairs = input.indexer_logits_pairs.as_ref().unwrap_or(&input.prefill_query_cache_pairs);
    let indexer_prefill = IterationBatch { prefill_chunk_pairs: chunk_pairs(indexer_pairs), ..rows(indexer_pairs.iter().map(|&(queries, _)| queries).sum(), indexer_pairs.len() as u32) };
    IterationBatch {
        prefill_chunk_pairs: chunk_pairs(&input.prefill_query_cache_pairs),
        decode_requests: contexts.into_iter().map(|kv_len| DecodeRequest { kv_len, query_len: verify_width, committed_rows: 0 }).collect(),
        ..rows(input.num_new_tokens, request_count)
    }.with_named_batch(INDEXER_PREFILL, indexer_prefill)
}

/// The batch of one attention group.
pub(crate) fn group_batch(group: &NormalizedGroup, verify_width: u32) -> IterationBatch {
    group_batch_with(group, attention_batch(&group.attention_input, group.request_count, verify_width))
}

/// [`group_batch`] with the latent in host memory; `decode_kv_lens` are the group's decode requests as the engine gave them.
pub(crate) fn group_batch_with_host_latent(group: &NormalizedGroup, verify_width: u32, decode_kv_lens: &[u32]) -> IterationBatch {
    let readers = IterationBatch { decode_requests: decode_kv_lens.iter().map(|&kv_len| DecodeRequest::single(kv_len)).collect(), ..Default::default() };
    group_batch_with(group, attention_batch(&group.attention_input, group.request_count, verify_width).with_named_batch(HOST_KV_READERS, readers))
}

/// How far a step replays CUDA graphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphReplay {
    /// Graphs with a break inside attention: from the cache writes through V-up the step runs on its own rows. Also an eager step, whose
    /// graph rows are its own.
    BrokenAtAttention,
    /// One graph for the whole step, captured with uniform decode requests: the step pads with requests, and attention runs them too.
    WholeStep,
}

/// Whether a step of `graph_rows` rows can replay one whole graph: attention has only decode requests, all at the full width.
pub(crate) fn is_uniform_decode(batch: &IterationBatch) -> bool {
    let attention = batch.step(BatchStep::Named(ATTENTION));
    attention.is_pure_decode() && attention.token_count == batch.token_count
}

/// Gives the [`ATTENTION`] batch the rows of the step's CUDA graph.
pub(crate) fn with_graph_rows(mut batch: IterationBatch, graph_rows: u32, replay: GraphReplay, verify_width: u32) -> IterationBatch {
    let (_, attention) = batch.named_batches.iter_mut().find(|(name, _)| *name == ATTENTION).expect("built with an attention batch");
    attention.padded_token_count = graph_rows.max(attention.token_count);
    if replay == GraphReplay::WholeStep {
        *attention = std::mem::take(attention).with_whole_graph_replay(verify_width);
    }
    batch
}

fn group_batch_with(group: &NormalizedGroup, attention: IterationBatch) -> IterationBatch {
    rows(group.batch_tokens, group.request_count).with_row_count("logits_rows", group.logits_rows).with_named_batch(ATTENTION, attention)
}

/// One row per request, prefill requests too, at its context after this iteration plus context_advance (at most max_model_len).
/// For drafts that recur token by token.
pub(crate) fn request_endpoint_batch(group: &NormalizedGroup, context_advance: u32, max_model_len: u32) -> IterationBatch {
    let decode_requests = group.endpoint_context_lens.iter()
        .map(|&context| DecodeRequest::single(context.saturating_add(context_advance).min(max_model_len)))
        .collect();
    let attention = IterationBatch { decode_requests, ..rows(group.request_count, group.request_count) };
    rows(group.request_count, group.request_count)
        .with_row_count("logits_rows", group.request_count)
        .with_named_batch(ATTENTION, attention.with_named_batch(INDEXER_PREFILL, IterationBatch::default()))
}

#[derive(Clone, Debug)]
pub struct Glm52DsaAttnLocalDecodeInput {
    pub batch_size: u32,
    pub context_len: u32,
    /// Exact per-request KV lengths when production metadata is available.
    pub context_lens: Option<Vec<u32>>,
}

#[derive(Clone, Debug, Default)]
pub struct Glm52DsaAttnLocalInput {
    pub num_new_tokens: u32,
    pub prefill_query_cache_pairs: Vec<(u32, u32)>,
    pub decode: Option<Glm52DsaAttnLocalDecodeInput>,
    /// The indexer's prefill gather / logits / top-k pairs when they differ
    /// from `prefill_query_cache_pairs`.
    pub indexer_logits_pairs: Option<Vec<(u32, u32)>>,
}

#[cfg(test)]
mod tests {
    use crate::tests::{speculative_group, speculative_iteration};
    use crate::vllm_rules::{normalize_speculative_input, VerifyDecodeSplit};
    use super::*;
    use language::batch::BatchStep;

    /// The third draft pass (two proposed tokens appended) runs one row for every request, the prefilling one included, and stops at
    /// max_model_len.
    #[test]
    fn request_endpoints_advance_and_stop_at_the_limit() {
        let input = speculative_iteration(5, vec![speculative_group(&[(3, 2)], &[(64, 6)])]);
        let normalized = normalize_speculative_input(&input, 5, 8_192, VerifyDecodeSplit::UniformQueryLength).unwrap();
        let group = &normalized.groups[0];
        assert_eq!(group.endpoint_context_lens, [5, 64]);
        for (max_model_len, contexts) in [(8_192, [7, 66]), (65, [7, 65])] {
            let batch = request_endpoint_batch(group, 2, max_model_len);
            assert_eq!((batch.token_count, batch.request_count, batch.resolve_row_count(LOGITS_ROWS)), (2, 2, 2));
            let attention = batch.step(BatchStep::Named(ATTENTION));
            assert_eq!(attention.decode_requests.iter().map(|request| (request.kv_len, request.query_len)).collect::<Vec<_>>(), contexts.map(|context| (context, 1)));
            assert!(attention.prefill_chunk_pairs.is_empty());
            assert!(attention.step(BatchStep::Named(INDEXER_PREFILL)).prefill_chunk_pairs.is_empty());
        }
    }
}
