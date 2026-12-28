//! 投机部署里跨 DP rank 的 attention：KDA 层把几个 rank 的请求合成一组切头算（[`KdaGroup`]），长 prefill chunk 拆成几段
//! 放到各 rank 上算（[`DsaCpChunk`]：只拆 DSA，或整层都拆）。
//!
//! 两者都不改变“一个 rank 一份批次”的主体，只是个别子层在另一份批次上跑，所以规则全部在这里算成 named batch：
//!
//! | 名字 | 挂在 | 内容 |
//! |---|---|---|
//! | [`KDA_GROUPS`] | 迭代 | `rank_batches[g]` 是第 g 组合并的 attention 批次，它的 `rank_batches` 是各成员的行 |
//! | [`DSA_REDISTRIBUTED`] | rank | 拆开的 chunk 离开 root、各段加到算它的 rank 之后，这个 rank 的 DSA 批次 |
//! | [`KDA_SEGMENTS`] | rank | 整层拆开的 chunk 落在这个 rank 上的各段 |
//! | [`DSA_ROOTS`] | 迭代 | `rank_batches[i]` 是第 i 个 root，它的 `rank_batches` 是发给其余各 rank 的行 |
//! | [`PREFIX_ROOTS`] | 迭代 | `rank_batches[r]` 是 rank r 要广播前缀的请求 |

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
/// 迭代：有拆开的 chunk。
const HAS_CHUNKS: &str = "context_parallel";
/// attention 批次：有不属于拆开的段的 KDA 工作。
const HAS_OWN_KDA_ROWS: &str = "own_kda_rows";
/// 每个 rank 在 [`DSA_REDISTRIBUTED`] 里的行、新写的 MLA latent 行、新写的 indexer 条目。
const REDISTRIBUTED_ROWS: &str = "dsa_redistributed_rows";
const LATENT_ROWS: &str = "dsa_cp_latent_rows";
const INDEXER_ROWS: &str = "dsa_cp_indexer_rows";
/// 整层拆开的 chunk 数，以及其中最后一段不在 root 上、要把末尾状态发回去的。
const STATE_SCANS: &str = "kda_cp_state_scans";
const STATE_RETURNS: &str = "kda_cp_state_returns";
/// Row counts [`with_context_parallel`] gives.
pub(super) const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[RowCountSource::Named(REDISTRIBUTED_ROWS), RowCountSource::Named(LATENT_ROWS),
    RowCountSource::Named(INDEXER_ROWS), RowCountSource::Named(STATE_SCANS), RowCountSource::Named(STATE_RETURNS)];

// ───────────────────────── 图 ─────────────────────────

/// 相邻 size 个 DP rank 合成一组，一起跑一个切头的子层：前面收齐组里各 rank 的输入行，后面把部分和相加分回各 rank。
/// 收和发各自逐次取 MNNVL 与 NCCL 里快的。
pub(super) struct KdaGroup {
    size: u32,
    exchange: ExpertParallelGroup,
}

impl KdaGroup {
    pub(super) fn new(size: u32, rank_token_budget: u32) -> Self {
        let exchange = ExpertParallelGroup { max_rank_tokens_per_launch: Some(MAX_RANK_TOKENS), ..ExpertParallelGroup::new(size, Fabric::Nvlink, rank_token_budget * size) };
        KdaGroup { size, exchange }
    }

    /// inputs 是每个 DP rank 的 [PaddedTokens, hidden]。sublayer 在组的批次上算收齐的 [Tokens, hidden]，返回部分和。
    pub(super) fn forward(&self, inputs: &[Tensor], sublayer: impl Fn(Tensor) -> Tensor) -> Vec<Tensor> {
        // 各成员带自己的行；NCCL 版本要的组只有 rank 数和 fabric。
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
            // 补齐的行一起收发，子层只算真实行。
            let partial = sublayer(dsl::view_with_rows(gathered, RowCountSource::Tokens, "attn_tp.rows"));
            let partial = dsl::view_with_rows(partial, RowCountSource::GatheredTokens, "attn_tp.partial");
            op::fastest("attn_tp.output", vec![
                // 与 MoE 的 combine 同一个 L1 kind，那边的 backend 由部署的交换方式定。
                Candidate::new(|| op::moe_ep_reduce_scatter("reduce_scatter", &[partial], RowCountSource::PaddedTokens, &self.exchange))
                    .with_backends(BackendDefaults::new().kind::<MoeEpReduceScatterSpec>(&["mnnvl_lamport", "mnnvl_pull"])),
                Candidate::new(|| op::reduce_rows("reduce", partial, RowCountSource::PaddedTokens, nccl_group)).only_if(has_rows),
            ])
        }));
        outputs.into_iter().flatten().collect()
    }
}

/// 部署编译了 context parallel 时，一层里多出来的部分。
pub(super) struct ContextParallelExchange {
    pub(super) rank_count: u32,
    pub(super) rank_token_budget: u32,
}

/// 这一迭代有拆开的 chunk。
pub(super) fn has_chunks() -> BatchPredicate {
    BatchPredicate::flag(HAS_CHUNKS)
}

/// 在 attention 批次上：除了整层拆开的段，还有自己的 KDA 工作。
pub(super) fn has_own_kda_rows() -> BatchPredicate {
    BatchPredicate::flag(HAS_OWN_KDA_ROWS)
}

impl ContextParallelExchange {
    fn group(&self, max_total_rows: u32) -> ExpertParallelGroup {
        ExpertParallelGroup::new(self.rank_count, Fabric::Nvlink, max_total_rows)
    }

    /// 前向开头一次：各 root 广播其余 rank 还没有的前缀 cache（全部 DSA 层合成一个 buffer）。
    pub(super) fn broadcast_prefixes(&self, parts: &[crate::contract::kv_layout::KvCachePart]) {
        dsl::when(&has_chunks(), || dsl::on_batch(PREFIX_ROOTS, || op::nccl_broadcast_prefixes("dsa_cp.prefix_broadcast", parts, CommunicationGroup { rank_count: self.rank_count, fabric: Fabric::Nvlink })));
    }

    /// DSA 子层跨 rank：root 分发 hidden → 各 rank 算自己的请求和段 → 收齐新写的 KV → 输出还给 root。
    /// inputs 和返回值都是每个 rank 的 [PaddedTokens, hidden]。
    pub(super) fn dsa(&self, inputs: &[Tensor], attention: impl Fn(Tensor) -> Tensor) -> Vec<Tensor> {
        let redistributed_rows = RowCountSource::Named(REDISTRIBUTED_ROWS);
        let rows = dsl::on_batch(DSA_ROOTS, || op::scatter_rows("dsa_cp.hidden_scatter", inputs, redistributed_rows, &self.group(self.rank_token_budget)));
        let attended = dsl::per_rank_with_local_batch(self.rank_count, |rank| {
            let hidden = dsl::view_with_rows(rows[rank as usize], RowCountSource::Tokens, "dsa_cp.attention_input");
            let attended = dsl::on_batch(DSA_REDISTRIBUTED, || attention(hidden));
            dsl::view_with_rows(attended, redistributed_rows, "dsa_cp.attention_output")
        });
        // 新写的 cache 行不在录制里，用 attention 的输出表示先后。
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

    /// KDA 子层里整层拆开的段：各 rank 算自己的段（全部头），按段扫描状态，末尾的状态发回 root。
    pub(super) fn kda_segments(&self, inputs: &[Tensor], whole_heads: &KdaAttentionBlock) {
        dsl::per_rank_with_local_batch(self.rank_count, |rank| {
            let hidden = dsl::view_with_rows(inputs[rank as usize], RowCountSource::Tokens, "kda_cp.segments_input");
            dsl::on_batch(KDA_SEGMENTS, || dsl::when(&BatchPredicate::has_prefill(), || whole_heads.forward_segments(hidden)))
        });
        op::kda_state_scan("kda_cp.state_exchange", whole_heads.ssm_state(), RowCountSource::Named(STATE_SCANS), self.rank_count);
        op::send_request_state("kda_cp.state_return", whole_heads.ssm_state(), RowCountSource::Named(STATE_RETURNS), Fabric::Nvlink);
    }
}

// ───────────────────────── 批次 ─────────────────────────

/// 一个 rank 在拆分之后的工作。
pub(super) struct RankWork {
    /// 留在这个 rank 的 prefill chunk：整层拆开的不算。
    pub(super) prefill_chunk_pairs: Vec<(u32, u32)>,
    /// 整层拆开的 chunk 落在这个 rank 上的各段的 token 数。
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

/// rank 的 prefill chunk 去掉 moves 说要搬走的。
fn pairs_staying(input: &SpeculativeArchInput, rank: usize, moves: impl Fn(&DsaCpChunk) -> bool) -> Vec<(u32, u32)> {
    let moved = |index: usize| input.dsa_cp.iter().any(|chunk| usize::from(chunk.owner) == rank && chunk.pair_index as usize == index && moves(chunk));
    input.groups[rank].prefill_chunk_pairs.iter().enumerate().filter(|&(index, _)| !moved(index)).map(|(_, &pair)| pair).collect()
}

/// 部署编译了 context parallel 时，一个 rank 的批次另带的几份。attention 是它没拆时的 attention 批次。
pub(super) fn with_context_parallel(rank_batch: IterationBatch, attention: &IterationBatch, input: &SpeculativeArchInput, rank: usize, work: &RankWork,
    verify_width: u32) -> IterationBatch {
    let segments: Vec<_> = input.dsa_cp.iter().flat_map(|chunk| &chunk.segments).filter(|segment| usize::from(segment.rank) == rank).collect();
    let owns_chunk = input.dsa_cp.iter().any(|chunk| usize::from(chunk.owner) == rank);
    let redistributed = if segments.is_empty() && !owns_chunk {
        attention.clone()
    } else {
        // 只有一个 token 的段仍是 prefill 行：它是 chunk 的一部分，不是追加一个 token 的请求。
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

/// attention 批次标上有没有自己的 KDA 工作；没有时里面是占位的 decode 请求，KDA 写零。
pub(super) fn mark_own_kda_rows(attention: IterationBatch, work: &RankWork, decode_requests: usize) -> IterationBatch {
    let idle = work.prefill_chunk_pairs.is_empty() && decode_requests == 0 && !work.segment_tokens.is_empty();
    attention.with_flag(HAS_OWN_KDA_ROWS, !idle)
}

fn prefill_batch(prefill_chunk_pairs: Vec<(u32, u32)>) -> IterationBatch {
    let rows = prefill_chunk_pairs.iter().map(|&(_, appended)| appended).sum();
    IterationBatch { token_count: rows, padded_token_count: rows, request_count: prefill_chunk_pairs.len() as u32, prefill_chunk_pairs, ..IterationBatch::default() }
}

/// DSA 的批次：自己的请求照常分（追加一个 token 的并进 decode），再加上拆来的段。可以是空的。
pub(super) fn dsa_batch(own_pairs: &[(u32, u32)], segments: impl Iterator<Item = (u32, u32)>, decode_kv_lens: impl Iterator<Item = u32>, verify_width: u32) -> IterationBatch {
    let (mut prefills, appended_contexts) = split_short_appends(own_pairs);
    prefills.extend(segments);
    kda_verify_batch(verify_attention_batch(prefills, decode_kv_lens.chain(appended_contexts), verify_width))
}

/// 各 rank 的批次合成一次迭代，加上 KDA 组和 context parallel 的几份。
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

/// 一组的批次：成员的 attention 请求合在一起；`rank_batches` 只带各成员进出子层的行（整层拆开的段不参加）。
fn kda_group_batch(members: &[IterationBatch], segment_rows: impl Fn(usize) -> u32, context_parallel: bool) -> IterationBatch {
    let attention: Vec<&IterationBatch> = members.iter().map(|member| member.step(BatchStep::Named(ATTENTION_BATCH))).collect();
    let working: Vec<&IterationBatch> = attention.iter().copied().filter(|batch| !context_parallel || batch.flag(HAS_OWN_KDA_ROWS)).collect();
    // 都没有时留一个占位的请求，Input 照常有值。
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

/// 只拆 DSA 的 chunk 的 root，按 chunk 出现的顺序；同一个 root 的几个 chunk 合成一次收发。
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

/// 拆开的 chunk 是否自洽（与原 arch 的 `context_parallel_traffic` 相同的规则）。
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
