//! vLLM's GLM-5.2 with DP attention: the deployment parameters and how an iteration is read.

use crate::contract::UnifiedArchInput;
use crate::unison::model::expert_exchange::ExpertExchange;
use crate::unison::model::glm52::vllm_rules::{normalize_group, NormalizedGroup};
use crate::unison::op::hisparse::HisparseRankStep;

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
    /// Each rank's HiSparse miss copy; empty without HiSparse.
    pub(crate) hisparse: Vec<HisparseRankStep>,
    /// Each rank's sharded indexer query rows (empty without sharding).
    pub(crate) shard_rows: Vec<u32>,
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

pub(crate) fn normalize_input(
    input: &UnifiedArchInput,
    ep_size: u16,
    verify_width: u32,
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
        .map(|(index, group)| normalize_group(index, group, verify_width, max_model_len))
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
        hisparse: Vec::new(),
        shard_rows: Vec::new(),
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
