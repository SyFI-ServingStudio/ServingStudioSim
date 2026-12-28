//! 部署：把一次迭代的输入变成 forward 用的批次。检查输入、短 append 归到哪边、被裁短的 verify 怎么跑都用原 arch 的
//! `normalize_*`（`arch/glm52_vllm_nvfp4_dsa_moe.rs`），这里只换成 [`IterationBatch`]。

use crate::contract::{ArchGroupInput, SpeculativeArchInput, UnifiedArchInput};
use crate::unison::model::glm52::vllm_rules::NormalizedGroup;
use crate::unison::batch::{BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};

/// attention 跑的行：按引擎的 decode / prefill 划分重新归类，verify 每个请求按整个宽度算，所以行数可以多于这一组的 token 数。
pub const ATTENTION: &str = "attention";
/// 要算 logits 的行：全部 verify 行，加每个 prefill 请求一行。
pub const LOGITS_ROWS: RowCountSource = RowCountSource::Named("logits_rows");
/// attention 批次里：decode 请求行数不齐、要先拼成等长再打分的行数；行数齐时为 0。
pub const PADDED_DECODE_ROWS: RowCountSource = RowCountSource::Named("padded_decode_rows");
/// Row counts the batches built here give (some only the named batch they are counted on).
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    LOGITS_ROWS, PADDED_DECODE_ROWS,
];

/// attention 批次里：indexer 的 prefill 那几步（取 key、打分、top-k）跑的 (前缀, 行数)。indexer 按上下文分片时和这个 rank 自己的
/// prefill 请求不同，没有请求的 rank 也有活。
pub const INDEXER_PREFILL: &str = "indexer_prefill";

pub fn has_rows(row_count_source: RowCountSource) -> BatchPredicate {
    BatchPredicate::row_count_at_most(row_count_source, 0).negated()
}

pub(super) fn rows(token_count: u32, request_count: u32) -> IterationBatch {
    IterationBatch { token_count, padded_token_count: token_count, request_count, ..Default::default() }
}

/// [`ATTENTION`] 的批次。原 arch 只给了最长的上下文时，每个 decode 请求都按它算。verify_width 是每个 decode 请求的行数。
pub(super) fn attention_batch(input: &VllmGlm52DsaAttnLocalWorkletInput, request_count: u32, verify_width: u32) -> IterationBatch {
    let (contexts, padded_rows) = match &input.decode {
        None => (Vec::new(), 0),
        Some(decode) => (
            decode.context_lens.clone().unwrap_or_else(|| vec![decode.context_len; decode.batch_size as usize]),
            if decode.requires_padding { decode.batch_size * verify_width } else { 0 },
        ),
    };
    let chunk_pairs = |query_cache_pairs: &[(u32, u32)]| -> Vec<(u32, u32)> { query_cache_pairs.iter().map(|&(queries, context)| (context - queries, queries)).collect() };
    let indexer_pairs = input.indexer_logits_pairs.as_ref().unwrap_or(&input.prefill_query_cache_pairs);
    let indexer_prefill = IterationBatch { prefill_chunk_pairs: chunk_pairs(indexer_pairs), ..rows(indexer_pairs.iter().map(|&(queries, _)| queries).sum(), indexer_pairs.len() as u32) };
    IterationBatch {
        prefill_chunk_pairs: chunk_pairs(&input.prefill_query_cache_pairs),
        decode_requests: contexts.into_iter().map(|kv_len| DecodeRequest { kv_len, query_len: verify_width, committed_rows: 0 }).collect(),
        ..rows(input.num_new_tokens, request_count)
    }.with_row_count("padded_decode_rows", padded_rows).with_named_batch(INDEXER_PREFILL, indexer_prefill)
}

/// 一个 attention 组的批次。
pub(crate) fn group_batch(group: &NormalizedGroup, verify_width: u32) -> IterationBatch {
    rows(group.batch_tokens, group.request_count)
        .with_row_count("logits_rows", group.logits_rows)
        .with_named_batch(ATTENTION, attention_batch(&group.attention_input, group.request_count, verify_width))
}

/// 每个请求（prefill 的也算）一行，上下文比这一迭代末尾再长 context_advance（不超过 max_model_len）：逐 token 递推的 draft 用。
pub(crate) fn request_endpoint_batch(group: &NormalizedGroup, context_advance: u32, max_model_len: u32) -> IterationBatch {
    let decode_requests = group.endpoint_context_lens.iter()
        .map(|&context| DecodeRequest::single(context.saturating_add(context_advance).min(max_model_len)))
        .collect();
    let attention = IterationBatch { decode_requests, ..rows(group.request_count, group.request_count) };
    rows(group.request_count, group.request_count)
        .with_row_count("logits_rows", group.request_count)
        .with_named_batch(ATTENTION, attention.with_row_count("padded_decode_rows", 0).with_named_batch(INDEXER_PREFILL, IterationBatch::default()))
}

/// The verify pass as the target sees it: one decode entry per request, at its final KV length.
pub(super) fn verify_batch(input: &SpeculativeArchInput) -> UnifiedArchInput {
    let groups = input.groups.iter().map(|group| ArchGroupInput {
        batch_tokens: group.batch_tokens,
        prefill_tokens: group.prefill_tokens,
        decode_tokens: group.decode_tokens,
        prefill_chunk_pairs: group.prefill_chunk_pairs.clone(),
        decode_kv_lens: group.decode_requests.iter().map(|request| request.kv_len).collect(),
        total_kv_len: group.total_kv_len,
    }).collect();
    UnifiedArchInput { redistributed_prefix_tokens: Vec::new(), groups, tokens_per_source_rank: input.tokens_per_source_rank.clone(), back_pass: None }
}

#[derive(Clone, Debug)]
pub struct Glm52DsaAttnLocalDecodeInput {
    pub batch_size: u32,
    pub context_len: u32,
    /// Exact per-request KV lengths when production metadata is available.
    pub context_lens: Option<Vec<u32>>,
    pub requires_padding: bool,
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

pub type VllmGlm52DsaAttnLocalDecodeInput = Glm52DsaAttnLocalDecodeInput;

pub type VllmGlm52DsaAttnLocalWorkletInput = Glm52DsaAttnLocalInput;

pub type SglangGlm52DsaAttnLocalDecodeInput = Glm52DsaAttnLocalDecodeInput;

pub type SglangGlm52DsaAttnLocalWorkletInput = Glm52DsaAttnLocalInput;

#[cfg(test)]
mod tests {
    use super::super::tests::{speculative_group, speculative_iteration};
    use super::super::vllm_rules::{normalize_speculative_input, VerifyDecodeSplit};
    use super::*;
    use crate::unison::batch::BatchStep;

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
