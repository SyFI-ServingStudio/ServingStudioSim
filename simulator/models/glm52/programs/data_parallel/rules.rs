//! vLLM's GLM-5.2 with DP attention: the deployment parameters and how an iteration is read.

use contract::SpeculativeArchInput;
use model_shared::expert_exchange::ExpertExchange;
use crate::batch::NormalizedGroup;
use crate::vllm_rules::{normalize_group, VerifyDecodeSplit};

/// One engine's scheduler budget (vLLM's default `max_num_batched_tokens`).
/// It bounds the collective grids at `ep_size` times this many gathered
/// tokens; a larger budget extrapolates past the grid.
pub(crate) const MAX_RANK_BATCH_TOKENS: u32 = 8_192;

/// The sharded indexer's exchange rows: 8 KB as bf16 values (the profiled
/// fixed-pattern row width).
pub(crate) const INDEXER_SHARD_ROW_VALUES: u32 = 4_096;

/// Indexer query row out: 32 heads x 128 FP8 + 32 FP32 weights = 4,224 B.
pub(crate) const INDEXER_SHARD_QUERY_BYTES: u32 = 4_224;

/// Bytes per returned candidate: int32 index + fp32 score.
pub(crate) const INDEXER_SHARD_CANDIDATE_BYTES: u32 = 8;

/// The DSA decode top-k choice (`dsa_topk_decode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DsaTopkDecode {
    /// vLLM's `persistent_topk`.
    #[default]
    VllmCuda,
    /// The faster of DeepSelect and `persistent_topk` at each shape.
    BestOfDeepSelect,
    /// `persistent_topk` priced on `uniform_measured` logits (seeded draws
    /// from a measured live-indexer score CDF) instead of the `uniform`
    /// linspace template, whose run lengths fall off cliffs at some context
    /// lengths for both kernels (B200 2026-12-01: 100k rows 3-4x slower,
    /// 64k/128k fast).
    VllmCudaMeasured,
    /// The faster of DeepSelect and `persistent_topk`, both on
    /// `uniform_measured` logits.
    BestOfDeepSelectMeasured,
}

/// The `dsa_topk_decode` choices the launcher schema advertises.
pub const DSA_TOPK_DECODES: [&str; 4] = [
    "vllm_cuda",
    "best_of_deep_select",
    "vllm_cuda_measured",
    "best_of_deep_select_measured",
];

impl DsaTopkDecode {
    /// The `dsa_persistent_topk_decode` backends this choice prices from.
    pub fn backends(self) -> Vec<&'static str> {
        match self {
            Self::VllmCuda | Self::VllmCudaMeasured => vec!["vllm_cuda"],
            Self::BestOfDeepSelect | Self::BestOfDeepSelectMeasured => {
                vec!["deep_select", "vllm_cuda"]
            }
        }
    }

    /// The top-k's `context_mode` override; `None` keeps the indexer's.
    pub fn context_mode(self) -> Option<&'static str> {
        match self {
            Self::VllmCuda | Self::BestOfDeepSelect => None,
            Self::VllmCudaMeasured | Self::BestOfDeepSelectMeasured => Some("uniform_measured"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Glm52VllmNvfp4DpAttnParallel {
    /// Data-parallel attention ranks, which are also the expert-parallel group.
    pub ep_size: u16,
    pub nvl_num_gpu: u16,
    pub max_model_len: u32,
    pub gpu_name: String,
    /// vLLM's CUDA-graph capture sizes, ascending and deduplicated. Empty:
    /// every step runs eager.
    pub cudagraph_capture_sizes: Vec<u32>,
    /// `MeasuredAllgather` (vLLM's layout), `FixedPattern` or `MegaMoe`
    /// (module doc).
    pub expert_exchange: ExpertExchange,
    /// DSA decode top-k (module doc).
    pub dsa_topk_decode: DsaTopkDecode,
    /// Sequence-sharded indexer (module doc): the least context before a
    /// prefill chunk whose indexer is sharded. `None`: off.
    pub indexer_shard_min_context: Option<u32>,
    /// Candidates each rank returns per sharded query: 2,048 (the exact
    /// merge, the default) or fewer (an approximation: the merged top-2,048
    /// can differ when one shard holds more than this many of the true top).
    pub indexer_shard_candidates: u32,
}

/// One iteration's attention groups, one per DP rank, and what the expert
/// exchange sees of them.
pub(crate) struct DpBatch {
    pub(crate) groups: Vec<NormalizedGroup>,
    /// Rows each rank's kernels outside attention run on: the shared CUDA
    /// graph size when the step replays graphs, else the rank's own batch
    /// (zero on an idle rank, whose dummy compute is not billed).
    pub(crate) rows: Vec<u32>,
    /// Tokens each rank contributes to the gather and receives from the
    /// scatter: the shared graph size when padded, else its batch, or vLLM's
    /// one-token dummy batch when it has none.
    pub(crate) collective_tokens: Vec<u32>,
    /// Every token the routed experts see on each rank; zero only when no
    /// rank has work.
    pub(crate) gathered_tokens: u32,
}

/// vLLM's DP step agreement (`vllm/v1/worker/dp_utils.py`
/// `_synchronize_dp_ranks`): each rank, an idle one with its one-token dummy
/// batch, dispatches a CUDA graph only if its count fits the largest captured
/// size; the ranks keep the minimum mode, and pad to the largest padded count
/// unless that minimum is eager. Padding is monotone, so the shared size is
/// the busiest rank's graph. `None`: the step runs eager and ragged.
pub(crate) fn dp_graph_rows(
    sorted_capture_sizes: &[u32],
    collective_tokens: &[u32],
) -> Option<u32> {
    let busiest = collective_tokens.iter().copied().max()?;
    let largest = sorted_capture_sizes.last().copied()?;
    (busiest > 0 && busiest <= largest).then(|| graph_padded_tokens(sorted_capture_sizes, busiest))
}

/// The step's ranks. Each decode request brings its verify rows; a plain decode batch has one per request and no drafts
/// ([`contract::UnifiedArchInput::without_drafts`]). The indexer splits by query length, as the GLM-5.3 NVFP4 DFlash2 fork's does.
pub(crate) fn normalize_input(
    input: &SpeculativeArchInput,
    ep_size: u16,
    max_model_len: u32,
    sorted_capture_sizes: &[u32],
) -> Result<DpBatch, String> {
    let ranks = usize::from(ep_size);
    if input.groups.len() != ranks {
        return Err(format!(
            "expected one attention group per data-parallel rank ({ranks}), got {}",
            input.groups.len()
        ));
    }
    let groups = input
        .groups
        .iter()
        .enumerate()
        .map(|(index, group)| normalize_group(index, group, input.draft_tokens, max_model_len, VerifyDecodeSplit::ByQueryLength))
        .collect::<Result<Vec<_>, _>>()?;
    if !input.tokens_per_source_rank.is_empty() {
        let expected: Vec<u32> = groups.iter().map(|group| group.batch_tokens).collect();
        if input.tokens_per_source_rank != expected {
            return Err(format!(
                "tokens_per_source_rank {:?} must equal the groups' batch tokens {expected:?}",
                input.tokens_per_source_rank
            ));
        }
    }
    let any_work = groups.iter().any(|group| group.batch_tokens > 0);
    let mut collective_tokens: Vec<u32> = groups
        .iter()
        .map(|group| match (any_work, group.batch_tokens) {
            (false, _) => 0,
            (true, 0) => 1,
            (true, tokens) => tokens,
        })
        .collect();
    let rows = match dp_graph_rows(sorted_capture_sizes, &collective_tokens) {
        Some(padded) => {
            collective_tokens.fill(padded);
            vec![padded; ranks]
        }
        None => groups.iter().map(|group| group.batch_tokens).collect(),
    };
    let gathered_tokens = collective_tokens
        .iter()
        .try_fold(0_u32, |sum, &tokens| sum.checked_add(tokens))
        .ok_or_else(|| "gathered token sum overflows u32".to_string())?;
    Ok(DpBatch {
        groups,
        rows,
        collective_tokens,
        gathered_tokens,
    })
}

/// Shard the indexer of every prefill chunk whose context before it is at
/// least `min_context` and at least 7x its append (module doc): each rank's
/// indexer then scores its own unsharded chunks, every sharded query
/// against its 1/8 of the keys, and merges its own sharded queries'
/// candidates. Returns each rank's sharded query rows.
pub(crate) fn shard_indexer(
    groups: &mut [NormalizedGroup],
    min_context: u32,
    per_rank: u32,
) -> Vec<u32> {
    let ranks = groups.len() as u32;
    let merge_keys = ranks * per_rank;
    let sharded = |(queries, cache): (u32, u32)| {
        let prefix = cache - queries;
        prefix >= min_context && prefix >= 7 * queries
    };
    let shard_pairs: Vec<(u32, u32)> = groups
        .iter()
        .flat_map(|group| {
            group
                .attention_input
                .prefill_query_cache_pairs
                .iter()
                .copied()
        })
        .filter(|&pair| sharded(pair))
        .map(|(queries, cache)| (queries, cache.div_ceil(ranks).max(queries)))
        .collect();
    let mut rows = vec![0; groups.len()];
    if shard_pairs.is_empty() {
        return rows;
    }
    for (rank, group) in groups.iter_mut().enumerate() {
        let attention = &mut group.attention_input;
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for &pair in &attention.prefill_query_cache_pairs {
            if sharded(pair) {
                rows[rank] += pair.0;
                pairs.push((pair.0, merge_keys.max(pair.0)));
            } else {
                pairs.push(pair);
            }
        }
        pairs.extend(shard_pairs.iter().copied());
        attention.indexer_logits_pairs = Some(pairs);
    }
    rows
}

/// The row count vLLM runs a CUDA-graph replay on: the smallest captured size
/// that holds `tokens`, or `tokens` itself above the largest (eager).
fn graph_padded_tokens(sorted_sizes: &[u32], tokens: u32) -> u32 {
    match sorted_sizes.binary_search(&tokens) {
        Ok(_) => tokens,
        Err(index) => sorted_sizes.get(index).copied().unwrap_or(tokens),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::speculative_group;
    use contract::SpeculativeArchGroupInput;

    /// vLLM's default capture grid up to `max`
    /// (`vllm/config/vllm.py` `_set_cudagraph_sizes`).
    fn vllm_capture_sizes(max: u32) -> Vec<u32> {
        [1, 2, 4]
            .into_iter()
            .chain((8..256.min(max + 1)).step_by(8))
            .chain((256..=max).step_by(16))
            .filter(|&size| size <= max)
            .collect()
    }

    /// Decode requests of one row each.
    fn group(prefill: &[(u32, u32)], decode: &[u32]) -> SpeculativeArchGroupInput {
        speculative_group(prefill, &decode.iter().map(|&kv_len| (kv_len, 1)).collect::<Vec<_>>())
    }

    fn input(draft_tokens: u32, groups: Vec<SpeculativeArchGroupInput>) -> SpeculativeArchInput {
        crate::tests::speculative_iteration(draft_tokens, groups)
    }

    /// A verify group: each decode request presents `width` rows.
    fn verify_group(decode: &[u32], width: u32) -> SpeculativeArchGroupInput {
        speculative_group(&[], &decode.iter().map(|&kv_len| (kv_len, width)).collect::<Vec<_>>())
    }

    /// Catches a verify target that bills a request's `k + 1` rows as `k + 1`
    /// requests, scores only one logit per request, or pads the request count
    /// rather than its rows.
    #[test]
    fn a_verify_step_lowers_each_request_once_with_its_rows() {
        let sizes = vllm_capture_sizes(2_048);
        let batch = normalize_input(
            &input(3, vec![
                verify_group(&[100, 2_000, 300], 4),
                verify_group(&[50], 4),
                group(&[], &[]),
                verify_group(&[], 4),
            ]),
            4,
            131_072,
            &sizes,
        )
        .unwrap();
        let busy = &batch.groups[0];
        assert_eq!(busy.batch_tokens, 12);
        assert_eq!(busy.request_count, 3);
        assert_eq!(busy.logits_rows, 12);
        let decode = busy.attention_input.decode.as_ref().unwrap();
        assert_eq!(busy.attention_input.num_new_tokens, 12);
        assert_eq!(decode.batch_size, 3);
        assert_eq!(decode.context_len, 2_000);
        // Twelve rows replay the 16-token graph on every rank.
        assert_eq!(batch.rows, vec![16; 4]);
        assert_eq!(batch.collective_tokens, vec![16; 4]);

        let ragged = |group: SpeculativeArchGroupInput| {
            normalize_input(&input(3, vec![group; 4]), 4, 131_072, &sizes).is_err()
        };
        // Away from the model limit a decode request presents exactly the verify width ...
        assert!(ragged(group(&[], &[100, 200])));
        // ... at a context that holds it.
        assert!(ragged(verify_group(&[3], 4)));
    }

    /// A verify clipped at the model limit keeps its real rows everywhere but in attention, whose decode launch is uniform.
    #[test]
    fn a_rank_takes_a_verify_clipped_at_the_model_limit() {
        let limit = 131_072;
        let step = |rows: u32| {
            let groups = vec![speculative_group(&[], &[(5_000, 4), (limit - 1, rows)]), verify_group(&[50], 4), verify_group(&[], 4), verify_group(&[], 4)];
            normalize_input(&input(3, groups), 4, limit, &[]).unwrap()
        };
        for rows in 1..=3 {
            let batch = step(rows);
            let group = &batch.groups[0];
            assert_eq!((group.batch_tokens, group.request_count, group.logits_rows), (4 + rows, 2, 4 + rows));
            assert_eq!(batch.gathered_tokens, 4 + rows + 4 + 2);
            let decode = group.attention_input.decode.as_ref().unwrap();
            assert_eq!(decode.context_lens.as_deref(), Some(&[5_000, limit - 1][..]));
            assert_eq!(group.attention_input.num_new_tokens, 8);
            assert!(group.attention_input.prefill_query_cache_pairs.is_empty());
        }
    }

    #[test]
    fn idle_ranks_join_the_exchange_with_one_dummy_token() {
        let busy = normalize_input(
            &input(0, vec![
                group(&[(0, 4_096)], &[]),
                group(&[], &[]),
                group(&[(1_024, 2_048)], &[512, 900]),
                group(&[], &[]),
            ]),
            4,
            131_072,
            &[],
        )
        .unwrap();
        assert_eq!(busy.collective_tokens, vec![4_096, 1, 2_050, 1]);
        assert_eq!(busy.rows, vec![4_096, 0, 2_050, 0]);
        assert_eq!(busy.gathered_tokens, 6_148);
        assert_eq!(busy.groups[2].batch_tokens, 2_050);

        let idle = normalize_input(&input(0, vec![group(&[], &[]); 4]), 4, 131_072, &[]).unwrap();
        assert_eq!(idle.collective_tokens, vec![0; 4]);
        assert_eq!(idle.gathered_tokens, 0);
    }

    #[test]
    fn graph_steps_pad_every_rank_to_the_busiest_ranks_graph() {
        let sizes = vllm_capture_sizes(2_048);
        assert_eq!(sizes.len(), 147);
        assert_eq!(sizes[..5], [1, 2, 4, 8, 16]);
        assert_eq!(sizes.last(), Some(&2_048));
        let step = |groups: Vec<SpeculativeArchGroupInput>| {
            normalize_input(&input(0, groups), 4, 131_072, &sizes).unwrap()
        };

        // One 1000-token prompt: the busy rank's graph is 1008, and the three
        // idle ranks' dummy batches pad to it too.
        let one = step(vec![
            group(&[(0, 1_000)], &[]),
            group(&[], &[]),
            group(&[], &[]),
            group(&[], &[]),
        ]);
        assert_eq!(one.rows, vec![1_008; 4]);
        assert_eq!(one.collective_tokens, vec![1_008; 4]);
        assert_eq!(one.gathered_tokens, 4_032);
        assert_eq!(one.groups[0].batch_tokens, 1_000);
        assert_eq!(one.groups[1].batch_tokens, 0);

        // Small decode batches pad to the busiest rank's bucket.
        let decode = step(vec![
            group(&[], &[100, 200, 300]),
            group(&[], &[400]),
            group(&[], &[]),
            group(&[], &[50; 9]),
        ]);
        assert_eq!(decode.rows, vec![16; 4]);
        assert_eq!(decode.gathered_tokens, 64);

        // The largest captured size itself still replays a graph.
        let edge = step(vec![
            group(&[(0, 2_048)], &[]),
            group(&[(0, 8)], &[]),
            group(&[], &[]),
            group(&[], &[]),
        ]);
        assert_eq!(edge.collective_tokens, vec![2_048; 4]);

        // Past the largest graph the busy rank runs eager, so every rank does
        // and the counts stay ragged.
        let eager = step(vec![
            group(&[(0, 2_049)], &[]),
            group(&[(0, 8)], &[]),
            group(&[], &[]),
            group(&[], &[]),
        ]);
        assert_eq!(eager.rows, vec![2_049, 8, 0, 0]);
        assert_eq!(eager.collective_tokens, vec![2_049, 8, 1, 1]);
        assert_eq!(eager.gathered_tokens, 2_059);

        let idle = step(vec![group(&[], &[]); 4]);
        assert_eq!(idle.rows, vec![0; 4]);
        assert_eq!(idle.gathered_tokens, 0);
    }

    /// Catches a sharded chunk missing a rank's indexer pairs, or the
    /// sparse MLA seeing peers' chunks.
    #[test]
    fn a_long_prefix_chunk_shards_its_indexer_over_every_rank() {
        let mut groups = vec![group(&[], &[]); 8];
        groups[1] = group(&[(100_000, 2_048), (0, 4_000)], &[]);
        groups[2] = group(&[(30_000, 4_096)], &[]);
        let batch = input(0, groups);
        let mut normalized = normalize_input(&batch, 8, 131_072, &[]).unwrap();
        let rows = shard_indexer(&mut normalized.groups, 32_768, 2_048);
        // Only the 100k-prefix chunk qualifies (the 30k one is below the
        // threshold and under 7x its append).
        assert_eq!(rows, vec![0, 2_048, 0, 0, 0, 0, 0, 0]);
        let shard = (2_048, 102_048_u32.div_ceil(8));
        for (rank, group) in normalized.groups.iter().enumerate() {
            let pairs = group.attention_input.indexer_logits_pairs.clone().unwrap();
            assert!(pairs.contains(&shard), "rank {rank}");
            // The sparse MLA still sees the rank's own chunks only.
            assert_eq!(
                group.attention_input.prefill_query_cache_pairs.len(),
                [0, 2, 1, 0, 0, 0, 0, 0][rank]
            );
        }
        let owner = normalized.groups[1]
            .attention_input
            .indexer_logits_pairs
            .clone()
            .unwrap();
        assert_eq!(owner, vec![(2_048, 8 * 2_048), (4_000, 4_000), shard]);
    }
}
