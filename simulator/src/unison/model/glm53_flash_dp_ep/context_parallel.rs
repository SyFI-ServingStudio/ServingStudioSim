//! Attention across DP ranks in speculative deployments: a KDA layer merges several ranks' requests into one group that splits the heads
//! ([`KdaGroup`]), and a long prefill chunk is split into segments over the ranks ([`DsaCpChunk`]: the DSA layers only, or whole layers).
//!
//! Each rank still has one batch of its own; only a few sublayers run on another one. So every rule here ends up as a named batch:
//!
//! | Name | On | Contents |
//! |---|---|---|
//! | [`KDA_GROUPS`] | iteration | `rank_batches[g]` is group g's merged attention batch; its `rank_batches` are the members' rows |
//! | [`DSA_REDISTRIBUTED`] | rank | the rank's DSA batch: split chunks leave their root, each segment joins the rank that runs it |
//! | [`KDA_SEGMENTS`] | rank | the segments of whole-layer split chunks that this rank runs |
//! | [`DSA_ROOTS`] | iteration | `rank_batches[i]` is the i-th root; its `rank_batches` are the rows sent to each of the other ranks |
//! | [`PREFIX_ROOTS`] | iteration | `rank_batches[r]` has the requests whose prefix rank r broadcasts |

use crate::contract::{DsaCpChunk, DsaCpScope, SpeculativeArchInput, split_short_appends};
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_ep_all_gather::MAX_RANK_TOKENS;
use crate::timing::kernels::MoeEpReduceScatterSpec;
use crate::timing::BackendDefaults;
use crate::unison::batch::{BatchPredicate, BatchStep, IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Approximation, Extent, Tensor};
use crate::unison::model::glm53_flash_tp::kda::{kda_verify_batch, KdaAttentionBlock};
use crate::unison::op::{self, Candidate, CommunicationGroup, ExpertParallelGroup, RowsPerRank};

use super::model::{verify_attention_batch, ATTENTION_BATCH};

const KDA_GROUPS: &str = "kda_groups";
pub(super) const DSA_REDISTRIBUTED: &str = "dsa_redistributed";
const KDA_SEGMENTS: &str = "kda_segments";
const DSA_ROOTS: &str = "dsa_cp_roots";
const PREFIX_ROOTS: &str = "dsa_cp_prefix_roots";
/// Iteration: it has split chunks.
const HAS_CHUNKS: &str = "context_parallel";
/// Attention batch: it has KDA work other than split segments.
const HAS_OWN_KDA_ROWS: &str = "own_kda_rows";
/// Per rank: rows in [`DSA_REDISTRIBUTED`], newly written MLA latent rows, newly written indexer entries.
const REDISTRIBUTED_ROWS: &str = "dsa_redistributed_rows";
const LATENT_ROWS: &str = "dsa_cp_latent_rows";
const INDEXER_ROWS: &str = "dsa_cp_indexer_rows";
/// Whole-layer split chunks, and those whose last segment is not on the root, so the final state has to be sent back.
const STATE_SCANS: &str = "kda_cp_state_scans";
const STATE_RETURNS: &str = "kda_cp_state_returns";
/// Row counts [`with_context_parallel`] gives.
pub(super) const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[RowCountSource::Named(REDISTRIBUTED_ROWS), RowCountSource::Named(LATENT_ROWS),
    RowCountSource::Named(INDEXER_ROWS), RowCountSource::Named(STATE_SCANS), RowCountSource::Named(STATE_RETURNS)];

// ───────────────────────── Graph ─────────────────────────

/// Each `size` adjacent DP ranks form a group that runs one sublayer with its heads split: the members' input rows are gathered before it,
/// and the partial sums are reduced back to the members after it. Each exchange takes the faster of MNNVL and NCCL, launch by launch.
pub(super) struct KdaGroup {
    size: u32,
    exchange: ExpertParallelGroup,
}

impl KdaGroup {
    pub(super) fn new(size: u32, rank_token_budget: u32) -> Self {
        let exchange = ExpertParallelGroup { max_rank_tokens_per_launch: Some(MAX_RANK_TOKENS), ..ExpertParallelGroup::new(size, Fabric::Nvlink, rank_token_budget * size) };
        KdaGroup { size, exchange }
    }

    /// `inputs`: [PaddedTokens, hidden] of each DP rank. `sublayer` maps the gathered [Tokens, hidden] to a partial sum, on the group's
    /// batch.
    pub(super) fn forward(&self, inputs: &[Tensor], sublayer: impl Fn(Tensor) -> Tensor) -> Vec<Tensor> {
        // The members carry their own rows; the group the NCCL version needs is only a rank count and a fabric.
        let member_rows = RowsPerRank::RankBatches(RowCountSource::PaddedTokens);
        let nccl_group = CommunicationGroup { rank_count: self.exchange.rank_count, fabric: self.exchange.fabric };
        let groups = inputs.len() as u32 / self.size;
        let outputs = dsl::on_batch(KDA_GROUPS, || dsl::per_rank_with_local_batch(groups, |group| {
            let first = (group * self.size) as usize;
            let members = &inputs[first..first + self.size as usize];
            let has_rows = BatchPredicate::row_count_at_most(RowCountSource::GatheredTokens, 0).negated();
            let gathered = op::fastest("attn_tp.input", vec![
                Candidate::new(|| vec![op::row_all_gather("all_gather", members, member_rows, RowCountSource::GatheredTokens, &self.exchange)]),
                Candidate::new(|| vec![op::broadcast_rows("broadcast", members, member_rows, RowCountSource::GatheredTokens, nccl_group)]).only_if(has_rows.clone()),
            ])[0];
            // Padded rows travel too; the sublayer computes the real rows only.
            let partial = sublayer(dsl::view_with_rows(gathered, RowCountSource::Tokens, "attn_tp.rows"));
            let partial = dsl::view_with_rows(partial, RowCountSource::GatheredTokens, "attn_tp.partial");
            op::fastest("attn_tp.output", vec![
                // Same L1 kind as the MoE combine, whose backend follows the deployment's expert exchange.
                Candidate::new(|| op::moe_ep_reduce_scatter("reduce_scatter", &[partial], RowCountSource::PaddedTokens, &self.exchange))
                    .with_backends(BackendDefaults::new().kind::<MoeEpReduceScatterSpec>(&["mnnvl_lamport", "mnnvl_pull"])),
                Candidate::new(|| op::reduce_rows("reduce", partial, RowCountSource::PaddedTokens, nccl_group)).only_if(has_rows),
            ])
        }));
        outputs.into_iter().flatten().collect()
    }
}

/// What a layer gains when the deployment compiles context parallelism.
pub(super) struct ContextParallelExchange {
    pub(super) rank_count: u32,
    pub(super) rank_token_budget: u32,
}

/// This iteration has split chunks.
pub(super) fn has_chunks() -> BatchPredicate {
    BatchPredicate::flag(HAS_CHUNKS)
}

/// On an attention batch: it has KDA work of its own besides the whole-layer split segments.
pub(super) fn has_own_kda_rows() -> BatchPredicate {
    BatchPredicate::flag(HAS_OWN_KDA_ROWS)
}

impl ContextParallelExchange {
    fn group(&self, max_total_rows: u32) -> ExpertParallelGroup {
        ExpertParallelGroup::new(self.rank_count, Fabric::Nvlink, max_total_rows)
    }

    /// Once at the start of the forward: each root broadcasts the prefix cache the other ranks lack (all DSA layers in one buffer).
    pub(super) fn broadcast_prefixes(&self, parts: &[crate::contract::kv_layout::KvCachePart]) {
        dsl::when(&has_chunks(), || dsl::on_batch(PREFIX_ROOTS, || op::nccl_broadcast_prefixes("dsa_cp.prefix_broadcast", parts, CommunicationGroup { rank_count: self.rank_count, fabric: Fabric::Nvlink })));
    }

    /// The DSA sublayer across ranks: roots scatter hidden → each rank runs its own requests and segments → the new KV rows are gathered →
    /// the outputs return to the roots. `inputs` and the result are [PaddedTokens, hidden] per rank.
    pub(super) fn dsa(&self, inputs: &[Tensor], attention: impl Fn(Tensor) -> Tensor) -> Vec<Tensor> {
        let redistributed_rows = RowCountSource::Named(REDISTRIBUTED_ROWS);
        let rows = dsl::on_batch(DSA_ROOTS, || op::scatter_rows("dsa_cp.hidden_scatter", inputs, redistributed_rows, &self.group(self.rank_token_budget)));
        let attended = dsl::per_rank_with_local_batch(self.rank_count, |rank| {
            let hidden = dsl::view_with_rows(rows[rank as usize], RowCountSource::Tokens, "dsa_cp.attention_input");
            let attended = dsl::on_batch(DSA_REDISTRIBUTED, || attention(hidden));
            dsl::view_with_rows(attended, redistributed_rows, "dsa_cp.attention_output")
        });
        // The recording has no tensor for the new cache rows; the attention output stands for them to keep the order.
        let new_entries = |rows: &'static str, values: u32| -> Vec<Tensor> {
            attended.iter().map(|&output| op::approximate_view(rows, output, vec![Extent::BatchRows(RowCountSource::Named(rows)), Extent::Fixed(values.into())], DType::Bf16,
                Approximation::Undefined("stands for the cache rows this rank just wrote; the attention does not record them"))).collect()
        };
        let total_rows = self.rank_count * self.rank_token_budget;
        let gather_entries = |name: &str, rows: &'static str, values: u32, max_total_rows: u32| {
            op::row_all_gather(name, &new_entries(rows, values), RowsPerRank::RankBatches(RowCountSource::Named(rows)), RowCountSource::GatheredTokens, &self.group(max_total_rows));
        };
        gather_entries("dsa_cp.kv_latent_all_gather", LATENT_ROWS, LATENT_ROW_VALUES, total_rows);
        gather_entries("dsa_cp.kv_indexer_all_gather", INDEXER_ROWS, INDEXER_ROW_VALUES, total_rows / INDEXER_TOKENS_PER_ENTRY);
        dsl::on_batch(DSA_ROOTS, || op::gather_rows("dsa_cp.output_gather", &attended, RowCountSource::PaddedTokens, &self.group(self.rank_token_budget)))
    }

    /// Whole-layer split segments in KDA: each rank runs its own (all heads), the states are scanned, and the final state returns to the
    /// root.
    pub(super) fn kda_segments(&self, inputs: &[Tensor], whole_heads: &KdaAttentionBlock) {
        dsl::per_rank_with_local_batch(self.rank_count, |rank| {
            let hidden = dsl::view_with_rows(inputs[rank as usize], RowCountSource::Tokens, "kda_cp.segments_input");
            dsl::on_batch(KDA_SEGMENTS, || dsl::when(&BatchPredicate::has_prefill(), || whole_heads.forward_segments(hidden)))
        });
        op::kda_state_scan("kda_cp.state_exchange", whole_heads.ssm_state(), RowCountSource::Named(STATE_SCANS), self.rank_count);
        op::send_request_state("kda_cp.state_return", whole_heads.ssm_state(), RowCountSource::Named(STATE_RETURNS), Fabric::Nvlink);
    }
}

// ───────────────────────── Batches ─────────────────────────

/// One rank's work after the split.
pub(super) struct RankWork {
    /// Prefill chunks that stay on this rank: all but the whole-layer split ones.
    pub(super) prefill_chunk_pairs: Vec<(u32, u32)>,
    /// Token counts of the whole-layer split segments this rank runs.
    pub(super) segment_tokens: Vec<u32>,
}

impl RankWork {
    pub(super) fn new(input: &SpeculativeArchInput, rank: usize) -> Self {
        let whole_layer = |chunk: &&DsaCpChunk| chunk.scope == DsaCpScope::Layer;
        RankWork {
            prefill_chunk_pairs: pairs_staying(input, rank, |chunk| chunk.scope == DsaCpScope::Layer),
            segment_tokens: input.dsa_cp.iter().filter(whole_layer).flat_map(|chunk| &chunk.segments)
                .filter(|segment| usize::from(segment.rank) == rank).map(|segment| segment.tokens).collect(),
        }
    }
}

/// The rank's prefill chunks without those `moves` takes away.
fn pairs_staying(input: &SpeculativeArchInput, rank: usize, moves: impl Fn(&DsaCpChunk) -> bool) -> Vec<(u32, u32)> {
    let moved = |index: usize| input.dsa_cp.iter().any(|chunk| usize::from(chunk.owner) == rank && chunk.pair_index as usize == index && moves(chunk));
    input.groups[rank].prefill_chunk_pairs.iter().enumerate().filter(|&(index, _)| !moved(index)).map(|(_, &pair)| pair).collect()
}

/// Adds a rank's extra batches when the deployment compiles context parallelism. `attention` is its attention batch before the split.
pub(super) fn with_context_parallel(rank_batch: IterationBatch, attention: &IterationBatch, input: &SpeculativeArchInput, rank: usize, work: &RankWork,
    verify_width: u32) -> IterationBatch {
    let segments: Vec<_> = input.dsa_cp.iter().flat_map(|chunk| &chunk.segments).filter(|segment| usize::from(segment.rank) == rank).collect();
    let owns_chunk = input.dsa_cp.iter().any(|chunk| usize::from(chunk.owner) == rank);
    let redistributed = if segments.is_empty() && !owns_chunk {
        attention.clone()
    } else {
        // A one-token segment is still a prefill row: it is part of a chunk, not a request that appends one token.
        dsa_batch(&pairs_staying(input, rank, |_| true), segments.iter().map(|segment| (segment.prefix, segment.tokens)),
            input.groups[rank].decode_requests.iter().map(|request| request.kv_len), verify_width)
    };
    let segment_batch = kda_verify_batch(prefill_batch(work.segment_tokens.iter().map(|&tokens| (0, tokens)).collect()));
    rank_batch
        .with_row_count(REDISTRIBUTED_ROWS, redistributed.token_count)
        .with_row_count(LATENT_ROWS, segments.iter().map(|segment| segment.tokens).sum())
        .with_row_count(INDEXER_ROWS, segments.iter().map(|segment| indexer_entries(segment.prefix, segment.tokens)).sum())
        .with_named_batch(DSA_REDISTRIBUTED, redistributed)
        .with_named_batch(KDA_SEGMENTS, segment_batch)
}

/// Flags whether the attention batch has KDA work of its own; if not, it holds a placeholder decode request and KDA writes zero.
pub(super) fn mark_own_kda_rows(attention: IterationBatch, work: &RankWork, decode_requests: usize) -> IterationBatch {
    let idle = work.prefill_chunk_pairs.is_empty() && decode_requests == 0 && !work.segment_tokens.is_empty();
    attention.with_flag(HAS_OWN_KDA_ROWS, !idle)
}

fn prefill_batch(prefill_chunk_pairs: Vec<(u32, u32)>) -> IterationBatch {
    let rows = prefill_chunk_pairs.iter().map(|&(_, appended)| appended).sum();
    IterationBatch { token_count: rows, padded_token_count: rows, request_count: prefill_chunk_pairs.len() as u32, prefill_chunk_pairs, ..IterationBatch::default() }
}

/// A DSA batch: the rank's own requests split as usual (one-token appends join the decodes), plus the segments sent to it. May be empty.
pub(super) fn dsa_batch(own_pairs: &[(u32, u32)], segments: impl Iterator<Item = (u32, u32)>, decode_kv_lens: impl Iterator<Item = u32>, verify_width: u32) -> IterationBatch {
    let (mut prefills, appended_contexts) = split_short_appends(own_pairs);
    prefills.extend(segments);
    kda_verify_batch(verify_attention_batch(prefills, decode_kv_lens.chain(appended_contexts), verify_width))
}

/// Joins the ranks' batches into one iteration, with the batches of the KDA groups and of context parallelism.
pub(super) fn iteration_batch(rank_batches: Vec<IterationBatch>, input: &SpeculativeArchInput, kda_group_size: u32, scope: Option<DsaCpScope>) -> IterationBatch {
    let groups = (kda_group_size > 1).then(|| {
        let segment_rows = |rank: usize| if scope.is_some() { rank_batches[rank].step(BatchStep::Named(KDA_SEGMENTS)).token_count } else { 0 };
        let groups = (0..rank_batches.len()).step_by(kda_group_size as usize)
            .map(|first| kda_group_batch(&rank_batches[first..first + kda_group_size as usize], |member| segment_rows(first + member), scope.is_some()))
            .collect();
        IterationBatch { rank_batches: groups, ..IterationBatch::default() }
    });
    let mut iteration = IterationBatch::from_rank_batches(rank_batches);
    if let Some(groups) = groups {
        iteration = iteration.with_named_batch(KDA_GROUPS, groups);
    }
    if scope.is_none() {
        return iteration;
    }
    let whole_layer = input.dsa_cp.iter().filter(|chunk| chunk.scope == DsaCpScope::Layer);
    let returns = whole_layer.clone().filter(|chunk| chunk.segments.last().map(|segment| segment.rank) != Some(chunk.owner)).count();
    iteration
        .with_flag(HAS_CHUNKS, !input.dsa_cp.is_empty())
        .with_row_count(STATE_SCANS, whole_layer.count() as u32)
        .with_row_count(STATE_RETURNS, returns as u32)
        .with_named_batch(DSA_ROOTS, dsa_roots(input))
        .with_named_batch(PREFIX_ROOTS, prefix_roots(input))
}

/// A group's batch: the members' attention requests merged; `rank_batches` has each member's rows (no whole-layer segments).
fn kda_group_batch(members: &[IterationBatch], segment_rows: impl Fn(usize) -> u32, context_parallel: bool) -> IterationBatch {
    let attention: Vec<&IterationBatch> = members.iter().map(|member| member.step(BatchStep::Named(ATTENTION_BATCH))).collect();
    let working: Vec<&IterationBatch> = attention.iter().copied().filter(|batch| !context_parallel || batch.flag(HAS_OWN_KDA_ROWS)).collect();
    // If no member has work, keep one placeholder request so the Inputs still have values.
    let merged = if working.is_empty() { &attention[..1] } else { &working[..] };
    let merged = IterationBatch {
        token_count: merged.iter().map(|batch| batch.token_count).sum(),
        padded_token_count: merged.iter().map(|batch| batch.token_count).sum(),
        request_count: merged.iter().map(|batch| batch.request_count).sum(),
        prefill_chunk_pairs: merged.iter().flat_map(|batch| batch.prefill_chunk_pairs.iter().copied()).collect(),
        decode_requests: merged.iter().flat_map(|batch| batch.decode_requests.iter().copied()).collect(),
        rank_batches: members.iter().enumerate().map(|(index, member)| rows_only(member.padded_token_count - segment_rows(index))).collect(),
        ..IterationBatch::default()
    };
    let merged = kda_verify_batch(merged);
    if context_parallel { merged.with_flag(HAS_OWN_KDA_ROWS, !working.is_empty()) } else { merged }
}

fn rows_only(rows: u32) -> IterationBatch {
    IterationBatch { token_count: rows, padded_token_count: rows, ..IterationBatch::default() }
}

/// Roots of the chunks whose DSA alone is split, in the order the chunks appear; the chunks of one root share one scatter and gather.
fn dsa_roots(input: &SpeculativeArchInput) -> IterationBatch {
    let mut roots: Vec<(u16, Vec<u32>)> = Vec::new();
    for chunk in input.dsa_cp.iter().filter(|chunk| chunk.scope == DsaCpScope::Dsa) {
        let index = roots.iter().position(|(owner, _)| *owner == chunk.owner).unwrap_or_else(|| {
            roots.push((chunk.owner, vec![0; input.groups.len()]));
            roots.len() - 1
        });
        for segment in &chunk.segments {
            roots[index].1[usize::from(segment.rank)] += segment.tokens;
        }
    }
    let root_batch = |(owner, rows): (u16, Vec<u32>)| IterationBatch {
        rank_batches: rows.into_iter().enumerate().filter(|&(rank, _)| rank != usize::from(owner)).map(|(_, rows)| rows_only(rows)).collect(),
        ..IterationBatch::default()
    };
    IterationBatch { rank_batches: roots.into_iter().map(root_batch).collect(), ..IterationBatch::default() }
}

fn prefix_roots(input: &SpeculativeArchInput) -> IterationBatch {
    let mut roots = vec![IterationBatch::default(); input.groups.len()];
    for chunk in &input.dsa_cp {
        let appended = chunk.segments.iter().map(|segment| segment.tokens).sum();
        roots[usize::from(chunk.owner)].prefill_chunk_pairs.push((chunk.broadcast_prefix_tokens, appended));
    }
    IterationBatch { rank_batches: roots, ..IterationBatch::default() }
}

/// Whether the split chunks are consistent.
pub(super) fn check_chunks(input: &SpeculativeArchInput, scope: Option<DsaCpScope>) -> Result<(), String> {
    if !input.dsa_cp.is_empty() && scope.is_none() {
        return Err("DSA context-parallel chunks need dsa_context_parallel".into());
    }
    for (index, chunk) in input.dsa_cp.iter().enumerate() {
        if chunk.scope == DsaCpScope::Layer && scope != Some(DsaCpScope::Layer) {
            return Err("whole-layer context-parallel chunks need layer_context_parallel".into());
        }
        let owner = usize::from(chunk.owner);
        let Some(&(prefix, appended)) = input.groups.get(owner).and_then(|group| group.prefill_chunk_pairs.get(chunk.pair_index as usize)) else {
            return Err(format!("DSA context-parallel chunk {index} names owner {owner} pair {}, which the input does not have", chunk.pair_index));
        };
        if input.dsa_cp[..index].iter().any(|earlier| (earlier.owner, earlier.pair_index) == (chunk.owner, chunk.pair_index)) {
            return Err(format!("DSA context-parallel chunk {index} repeats an earlier one"));
        }
        let mut next = prefix;
        for segment in &chunk.segments {
            if usize::from(segment.rank) >= input.groups.len() || segment.tokens == 0 || segment.prefix != next {
                return Err(format!("DSA context-parallel chunk {index}: segments must be non-empty, on ranks below {} and contiguous from the chunk's prefix {prefix}", input.groups.len()));
            }
            next += segment.tokens;
        }
        if next != prefix + appended {
            return Err(format!("DSA context-parallel chunk {index}: segments cover {} of {appended} tokens", next - prefix));
        }
    }
    Ok(())
}

/// One MLA latent row: 512 B as bf16 values.
pub const LATENT_ROW_VALUES: u32 = 256;

/// One indexer entry (132 B) padded to the profiled 144 B bf16 row.
pub const INDEXER_ROW_VALUES: u32 = 72;

/// Indexer entries per token row of the kpool.
pub const INDEXER_TOKENS_PER_ENTRY: u32 = 4;

/// Indexer entries a segment of `tokens` after `prefix` writes.
pub fn indexer_entries(prefix: u32, tokens: u32) -> u32 {
    (prefix + tokens).div_ceil(INDEXER_TOKENS_PER_ENTRY) - prefix / INDEXER_TOKENS_PER_ENTRY
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::DsaCpSegment;
    use crate::unison::model::glm53_flash_dp_ep::model::verify_rank_batches;
    use crate::unison::model::glm53_flash_dp_ep::tests::verify_input;

    #[test]
    fn a_segment_carries_the_indexer_entries_its_tokens_touch() {
        assert_eq!(indexer_entries(0, 4), 1);
        assert_eq!(indexer_entries(0, 5), 2);
        assert_eq!(indexer_entries(3, 2), 2);
        assert_eq!(indexer_entries(4, 4), 1);
        assert_eq!(indexer_entries(1000, 513), 129);
    }

    /// Rank 1 owns (8192, 4096) and splits it 1000 / 1000 / 1000 / 1096 over ranks 0..4; rank 2 decodes one request.
    fn split_input(owner_pairs: Vec<(u32, u32)>, scope: DsaCpScope, lengths: &[u32]) -> SpeculativeArchInput {
        let mut input = verify_input(1, [(vec![], vec![]), (owner_pairs, vec![]), (vec![], vec![5000]), (vec![], vec![])]);
        let mut next = 8192;
        let segments = lengths.iter().enumerate().map(|(rank, &tokens)| {
            next += tokens;
            DsaCpSegment { rank: rank as u16, prefix: next - tokens, tokens }
        }).collect();
        input.dsa_cp = vec![DsaCpChunk { owner: 1, pair_index: 0, segments, broadcast_prefix_tokens: 8192, scope }];
        check_chunks(&input, Some(DsaCpScope::Layer)).unwrap();
        input
    }

    fn split_iteration(input: &SpeculativeArchInput, kda_group_size: u32) -> IterationBatch {
        iteration_batch(verify_rank_batches(input, 1, &[], true), input, kda_group_size, Some(DsaCpScope::Layer))
    }

    const EVEN: [u32; 4] = [1000, 1000, 1000, 1096];

    /// Hand counts: one indexer entry per 4 tokens; every token of the chunk is computed once.
    #[test]
    fn split_chunks_move_the_counted_rows() {
        let rows = |iteration: &IterationBatch, source| iteration.rank_batches.iter().map(|rank| rank.resolve_row_count(source)).collect::<Vec<_>>();
        let of_ranks = |iteration: &IterationBatch, name: &'static str| iteration.rank_batches.iter().map(|rank| rank.step(BatchStep::Named(name)).clone()).collect::<Vec<_>>();
        let count = |iteration: &IterationBatch, name| iteration.resolve_row_count(RowCountSource::Named(name));
        let owner_pairs = vec![(8192, 4096), (0, 64)];

        // Only the DSA is split: KDA, the experts and the logits keep the owner's rows.
        let input = split_input(owner_pairs.clone(), DsaCpScope::Dsa, &EVEN);
        let whole = SpeculativeArchInput { dsa_cp: Vec::new(), ..input.clone() };
        let split = split_iteration(&input, 1);
        assert_eq!(rows(&split, RowCountSource::PaddedTokens), [1, 4160, 1, 1]);
        assert_eq!(rows(&split_iteration(&whole, 1), RowCountSource::PaddedTokens), [1, 4160, 1, 1]);
        let dsa = of_ranks(&split, DSA_REDISTRIBUTED);
        assert_eq!(dsa.iter().map(|batch| batch.prefill_chunk_pairs.clone()).collect::<Vec<_>>(),
            [vec![(8192, 1000)], vec![(0, 64), (9192, 1000)], vec![(10192, 1000)], vec![(11192, 1096)]]);
        assert_eq!(dsa[2].decode_kv_lens(), [5000]);
        assert_eq!(rows(&split, RowCountSource::Named(LATENT_ROWS)), EVEN);
        assert_eq!(rows(&split, RowCountSource::Named(INDEXER_ROWS)), [250, 250, 250, 274]);
        // The owner scatters hidden rows to the three other ranks.
        let roots = &split.step(BatchStep::Named(DSA_ROOTS)).rank_batches;
        assert_eq!(roots.len(), 1);
        assert_eq!(rows(&roots[0], RowCountSource::Tokens), [1000, 1000, 1096]);

        // Whole layers are split: the rows move too, 4096 + 64 + 1 in all.
        let split = split_iteration(&split_input(owner_pairs.clone(), DsaCpScope::Layer, &EVEN), 1);
        assert_eq!(rows(&split, RowCountSource::PaddedTokens), [1000, 1064, 1001, 1096]);
        assert_eq!(split.padded_token_count, 4161);
        assert_eq!(of_ranks(&split, KDA_SEGMENTS).iter().map(|batch| batch.token_count).collect::<Vec<_>>(), EVEN);
        assert_eq!(rows(&split, RowCountSource::Named(LATENT_ROWS)), EVEN);
        assert_eq!(rows(&split, RowCountSource::Named(INDEXER_ROWS)), [250, 250, 250, 274]);
        assert!(split.step(BatchStep::Named(DSA_ROOTS)).rank_batches.is_empty());
        assert_eq!(of_ranks(&split, ATTENTION_BATCH).iter().map(|batch| batch.flag(HAS_OWN_KDA_ROWS)).collect::<Vec<_>>(), [false, true, true, false]);
        // One state scan; the final state goes back unless the last segment ran on the owner.
        assert_eq!((count(&split, STATE_SCANS), count(&split, STATE_RETURNS)), (1, 1));
        let ends_on_owner = split_iteration(&split_input(owner_pairs, DsaCpScope::Layer, &[1000, 3096]), 1);
        assert_eq!((count(&ends_on_owner, STATE_SCANS), count(&ends_on_owner, STATE_RETURNS)), (1, 0));

        // A KDA group with segments only has no head-split KDA to run: its members bring no rows.
        let grouped = split_iteration(&split_input(vec![(8192, 4096)], DsaCpScope::Layer, &EVEN), 2);
        let groups = &grouped.step(BatchStep::Named(KDA_GROUPS)).rank_batches;
        assert_eq!(groups.iter().map(|group| rows(group, RowCountSource::Tokens)).collect::<Vec<_>>(), [[0, 0], [1, 0]]);
        assert_eq!(groups.iter().map(|group| group.flag(HAS_OWN_KDA_ROWS)).collect::<Vec<_>>(), [false, true]);
        assert_eq!(groups[1].decode_request_count(), 1);

        // A one-token segment is part of a chunk, not a one-token append: it stays a prefill row.
        let one_token = dsa_batch(&[], [(3, 1)].into_iter(), std::iter::empty(), 1);
        assert_eq!(one_token.prefill_chunk_pairs, [(3, 1)]);
        assert!(one_token.decode_requests.is_empty());
    }
}
