//! 引擎规则：每次迭代由调度器的输入算出各份批次（补齐到捕获尺寸、短 append 按 decode 跑、按 rank 均分、投影走哪条路、
//! 全局 attention 的均衡 decode）。模型代码只引用这里的名字。
//!
//! 批次的树：
//! ```text
//! 整个迭代
//! ├─ rank_batches[g]      第 g 个投影组（attention DP 组）：Tokens 是真实行，PaddedTokens 是补齐后的行
//! │  └─ DECODE_*          这个组的 decode 请求按均衡规则分成的三次发射（全局 attention 层用）
//! └─ EXPERT_RANK          MoE 看的批次：每个 EP rank 行数相同，按最忙的组补齐
//! ```

use crate::arch::contract::{split_short_appends, SpeculativeArchInput, UnifiedArchInput};
use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::{graph_padded, ErgoParallel};
use crate::unison::batch::{BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};
use crate::unison::model::dspark_draft::with_draft_rows;
use crate::worklet::split_balanced_decode;

// ───── 批次名 ─────
pub const EXPERT_RANK: &str = "expert_rank";
/// 全局 attention 的 decode：大部分请求一次发射，最长的 1 个和其次的至多 3 个各自单独发射。
pub const DECODE_MAIN: &str = "decode_main";
pub const DECODE_LONGEST: &str = "decode_longest";
pub const DECODE_LONG: &str = "decode_long";

// ───── 组批次的行数 ─────
/// 残差流在组里每个 rank 上的行数。
pub const SHARD_ROWS: RowCountSource = RowCountSource::Named("shard_rows");
/// QKV 投影的两条路，部署按行数门槛选一条，没走的那条行数是 0：all-gather（每 rank 的行）再 GEMM（全部行），或融合的一次发射
/// （全部行补齐到 rank 数的倍数）。
pub const GATHERED_SHARD_ROWS: RowCountSource = RowCountSource::Named("gathered_shard_rows");
pub const GATHERED_ROWS: RowCountSource = RowCountSource::Named("gathered_rows");
pub const FUSED_GATHER_ROWS: RowCountSource = RowCountSource::Named("fused_gather_rows");
/// 输出投影的两条路，同上：GEMM（全部行）再 reduce-scatter（每 rank 的行），或融合的一次发射。
pub const SCATTERED_ROWS: RowCountSource = RowCountSource::Named("scattered_rows");
pub const SCATTERED_SHARD_ROWS: RowCountSource = RowCountSource::Named("scattered_shard_rows");
pub const FUSED_SCATTER_ROWS: RowCountSource = RowCountSource::Named("fused_scatter_rows");
/// prefill 请求已缓存的前缀之和。
pub const CACHED_PREFIX_ROWS: RowCountSource = RowCountSource::Named("cached_prefix_rows");
/// 要算 logits 的行：decode 的全部验证行，加每个 prefill 请求一行。
pub const LOGITS_ROWS: RowCountSource = RowCountSource::Named("logits_rows");
/// 采样按 batch 切到组内各 rank：最忙的 rank 采的行、汇报的请求。
pub const SAMPLED_ROWS: RowCountSource = RowCountSource::Named("sampled_rows");
pub const SAMPLED_REQUESTS: RowCountSource = RowCountSource::Named("sampled_requests");
/// Row counts the batches built here give (some only the named batch they are counted on).
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    SHARD_ROWS, GATHERED_SHARD_ROWS, GATHERED_ROWS, FUSED_GATHER_ROWS, SCATTERED_ROWS, SCATTERED_SHARD_ROWS, FUSED_SCATTER_ROWS,
    CACHED_PREFIX_ROWS, LOGITS_ROWS, SAMPLED_ROWS, SAMPLED_REQUESTS,
];

/// 当前批次有行（没有请求的组、没走的路整段写零）。
pub fn has_rows(rows: RowCountSource) -> BatchPredicate {
    BatchPredicate::row_count_at_most(rows, 0).negated()
}

/// 部署里和批次有关的几个数。
#[derive(Clone, Debug)]
pub struct BatchRules {
    pub parallel: ErgoParallel,
    pub draft_window: u32,
}

impl BatchRules {
    /// 不投机：每个 decode 请求一行。
    pub fn iterwise(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        self.iteration(input.groups.iter().map(IterationBatch::from_group).collect())
    }

    pub fn speculative(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        if input.draft_tokens != self.parallel.draft_tokens {
            return Err(format!("built for {} draft tokens, got {}", self.parallel.draft_tokens, input.draft_tokens));
        }
        self.iteration(input.groups.iter().map(IterationBatch::from_speculative_group).collect())
    }

    /// 拒绝的输入与原 arch 的 `normalize_*` 相同。
    fn iteration(&self, groups: Vec<IterationBatch>) -> Result<IterationBatch, String> {
        let expected = usize::from(self.parallel.dp_size);
        if groups.len() != expected {
            return Err(format!("expected {expected} DP group(s), got {}", groups.len()));
        }
        let most_rows = groups.iter().map(|group| group.token_count).max().unwrap_or(0);
        let groups = groups.into_iter().map(|group| self.group(group)).collect::<Result<Vec<_>, _>>()?;
        if most_rows == 0 {
            return Err("an iteration must carry at least one token".into());
        }
        let expert_rows = self.padded(most_rows).div_ceil(u32::from(self.parallel.tp_size));
        let expert_rank = IterationBatch { token_count: expert_rows, padded_token_count: expert_rows, ..IterationBatch::default() };
        Ok(IterationBatch::from_rank_batches(groups).with_named_batch(EXPERT_RANK, expert_rank))
    }

    fn padded(&self, rows: u32) -> u32 {
        graph_padded(&self.parallel.cudagraph_capture_sizes, rows)
    }

    /// 一个投影组自己的步：检查、短 append 变 decode、补齐，再补上模型引用的行数和子批次。
    fn group(&self, mut batch: IterationBatch) -> Result<IterationBatch, String> {
        let parallel = &self.parallel;
        let context_sum = check_group(&batch, parallel.max_model_len)?;
        let ranks = u32::from(parallel.tp_size);
        let logits_rows = batch.decode_row_count() + batch.prefill_chunk_pairs.len() as u32;
        let mean_context = context_sum.checked_div(u64::from(batch.request_count)).unwrap_or(0) as u32;

        // 短 append 按 decode 跑：和 decode 请求一样占 k + 1 行的位置，所以上下文不短于它。
        let (prefills, short_appends) = split_short_appends(&batch.prefill_chunk_pairs);
        batch.prefill_chunk_pairs = prefills;
        batch.decode_requests.extend(short_appends.into_iter().map(|context| DecodeRequest::single(context.max(parallel.draft_tokens + 1))));
        batch.padded_token_count = self.padded(batch.token_count);

        let rows = batch.padded_token_count;
        let shard_rows = rows.div_ceil(ranks);
        let even_rows = shard_rows * ranks;
        let has_tensor_parallel = ranks > 1 && rows > 0;
        let fuses_gather = has_tensor_parallel && even_rows >= parallel.fused_ag_min_rows;
        let fuses_scatter = has_tensor_parallel && rows >= parallel.fused_rs_min_rows;
        let taken = |path: bool, rows: u32| if path { rows } else { 0 };

        let cached_prefix_rows = batch.prefill_chunk_pairs.iter().fold(0_u32, |sum, &(prefix, _)| sum.saturating_add(prefix));
        let (main, longest, long) = split_balanced_decode(&batch.decode_kv_lens());
        let launch = |contexts: Vec<u32>| {
            let rows = contexts.len() as u32 * (parallel.draft_tokens + 1);
            IterationBatch { token_count: rows, padded_token_count: rows, decode_requests: contexts.into_iter().map(DecodeRequest::single).collect(), ..IterationBatch::default() }
        };
        let sampled_requests = if logits_rows == 0 { 0 } else { batch.request_count.div_ceil(ranks).max(1) };
        let batch = batch
            .with_row_count("shard_rows", shard_rows)
            .with_row_count("gathered_shard_rows", taken(!fuses_gather, shard_rows))
            .with_row_count("gathered_rows", taken(!fuses_gather, rows))
            .with_row_count("fused_gather_rows", taken(fuses_gather, even_rows))
            .with_row_count("scattered_rows", taken(!fuses_scatter, rows))
            .with_row_count("scattered_shard_rows", taken(!fuses_scatter, shard_rows))
            .with_row_count("fused_scatter_rows", taken(fuses_scatter, rows))
            .with_row_count("cached_prefix_rows", cached_prefix_rows)
            .with_row_count("logits_rows", logits_rows)
            .with_row_count("sampled_rows", logits_rows.div_ceil(ranks))
            .with_row_count("sampled_requests", sampled_requests)
            .with_named_batch(DECODE_MAIN, launch(main))
            .with_named_batch(DECODE_LONGEST, launch(longest))
            .with_named_batch(DECODE_LONG, launch(long));
        Ok(with_draft_rows(batch, mean_context, parallel.draft_tokens, self.draft_window))
    }
}

/// 检查一个组的输入，返回全部请求的上下文之和。
fn check_group(batch: &IterationBatch, max_model_len: u32) -> Result<u64, String> {
    let mut context_sum = 0_u64;
    for &(prefix, append) in &batch.prefill_chunk_pairs {
        if append == 0 {
            return Err("a prefill chunk appends no tokens".into());
        }
        let context = prefix.checked_add(append).filter(|&context| context <= max_model_len)
            .ok_or_else(|| format!("prefill context {prefix} + {append} exceeds max_model_len"))?;
        context_sum += u64::from(context);
    }
    for request in &batch.decode_requests {
        if !(1..=max_model_len).contains(&request.kv_len) {
            return Err(format!("decode context {} out of range", request.kv_len));
        }
        context_sum += u64::from(request.kv_len);
    }
    let rows = batch.prefill_token_count() + batch.decode_row_count();
    if rows != batch.token_count {
        return Err(format!("batch_tokens {} != prefill+decode rows {rows}", batch.token_count));
    }
    Ok(context_sum)
}
