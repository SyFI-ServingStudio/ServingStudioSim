//! 引擎规则 → 这一迭代的批次。模型里没有引擎规则：补齐、bounded replay、deferred back pass、空 rank 的 dummy 都在这里算成
//! 命名批次、命名行数和条件。
//!
//! 批次树（TP 只有一组请求；DP 时每个节点另有 `rank_batches`，每个 rank 一份）：
//!
//! ```text
//! 整个迭代              cut 之前的层跑的行（不 replay 时就是全部层）
//! ├─ DRAFT              （投机时）draft 模型跑的行，和这一步采样、记账用的行数
//! └─ LATE               cut 层及以后的层跑的行：replay 时每个请求只留最后 window 行，不 replay 时同上
//!    └─ EVERY_ROW       （只有 cut 层用）cut 之前那份行：cut 层先对它写一遍 KV，再把要留的行收集起来
//! ```
//!
//! 规则本身直接用原 arch 的归一化函数，这里只把它的结果写成批次。

use crate::contract::{SpeculativeArchInput, UnifiedArchInput};
use crate::unison::model::deepseek_v41::config::{
    BoundedReplay, DeepseekV41CudaGraphs, DeepseekV41Step, LayerInput, NormalizedInput, group_back_pairs, normalize_step,
};
use crate::unison::model::deepseek_v41::data_parallel::{DpStep, normalize_ranks};
use crate::unison::model::deepseek_v41::plumbing::PlumbingShape;
use crate::unison::model::deepseek_v41::config::{DeepseekV41KvGroups, KV_BLOCK_SIZE, MAX_NUM_SEQS, SWA_BLOCK_SIZE};
use crate::unison::model::deepseek_v41::deepinfer_dflash::normalize_dp_dspark_input;
use crate::unison::model::deepseek_v41::dspark::normalize_dspark_input;
use crate::unison::batch::{BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};

/// cut 层及以后的层跑的行。
pub const LATE: &str = "late_layers";
/// draft 模型跑的行；request_count 是 draft graph 里的请求数（含补齐）。
pub const DRAFT: &str = "draft";
/// LATE 里：cut 之前的那份行。
pub const EVERY_ROW: &str = "every_row";

// ───── 每份行的条件 ─────

/// 有行要跑。deferred back pass 没有存货、或只有 back pass 的一步，cut 的一侧没有行，那些层整个跳过。
pub const RUNS: &str = "runs";
/// 小批次的 FULL graph：mHC 系数在旁边的 stream 上算。
pub const MHC_OVERLAP: &str = "mhc_overlap";
/// attention 的 aux stream 开着（FULL graph）。
pub const AUX_STREAM: &str = "aux_stream";
pub const HAS_DECODE: &str = "has_decode";
/// 这一步在 cut 处分开（inline replay 或 deferred back pass）。
pub const SPLITS_AT_CUT: &str = "splits_at_cut";
/// replay 的行要写回整个批次（deferred 时不写回）。
pub const SCATTERS: &str = "scatters";

// ───── 命名行数 ─────

/// decode 段的发射覆盖几行：FULL graph 里是补齐后的行，否则是真实的 decode 行。
pub const DECODE_LAUNCH_ROWS: RowCountSource = RowCountSource::Named("decode_launch_rows");
/// 补齐后的行里去掉 prefill 的行；没有 decode 时为 0。
pub const DECODE_SEGMENT_ROWS: RowCountSource = RowCountSource::Named("decode_segment_rows");
pub const PREFILL_ROWS: RowCountSource = RowCountSource::Named("prefill_rows");
/// prefill 段加 decode 段的行；只有 prefill 时不含补齐。
pub const SEGMENT_ROWS: RowCountSource = RowCountSource::Named("segment_rows");
/// 每个 prefill 请求从滑窗 cache 里读的 key 数之和。
pub const WINDOW_KEYS: RowCountSource = RowCountSource::Named("window_keys");
/// 头部各段的行数。
pub const HEAD_POST_ROWS: RowCountSource = RowCountSource::Named("head_post_rows");
pub const HEAD_ROWS: RowCountSource = RowCountSource::Named("head_rows");
pub const LOGITS_ROWS: RowCountSource = RowCountSource::Named("logits_rows");

// ───── DRAFT 批次上的命名行数 ─────

/// target 这一步排进来的行（写 draft KV）。
pub const CONTEXT_ROWS: RowCountSource = RowCountSource::Named("context_rows");
/// target 实际跑的行，含补齐。
pub const TARGET_ROWS: RowCountSource = RowCountSource::Named("target_rows");
/// target 这一步出 logits 的行。
pub const SAMPLED_ROWS: RowCountSource = RowCountSource::Named("sampled_rows");
/// 要做拒绝采样时等于 SAMPLED_ROWS；没有 decode 请求时为 0。
pub const REJECTION_ROWS: RowCountSource = RowCountSource::Named("rejection_rows");
/// 重采的请求（decode 请求）。
pub const RESAMPLED_REQUESTS: RowCountSource = RowCountSource::Named("resampled_requests");
/// 这一步真实的请求。
pub const STEP_REQUESTS: RowCountSource = RowCountSource::Named("step_requests");
/// 每个请求的起点再加一个终点。
pub const REQUEST_OFFSETS: RowCountSource = RowCountSource::Named("request_offsets");
/// 一步的 token 上限，和其中没用到的部分。
pub const BATCH_CAPACITY_ROWS: RowCountSource = RowCountSource::Named("batch_capacity_rows");
pub const UNFILLED_ROWS: RowCountSource = RowCountSource::Named("unfilled_rows");
/// 每个 KV 组一份 token 上限。
pub const KV_SLOT_ROWS: RowCountSource = RowCountSource::Named("kv_slot_rows");
/// 引擎的请求槽位数。
pub const SEQUENCE_SLOTS: RowCountSource = RowCountSource::Named("sequence_slots");
/// 这一步的请求一共占多少个 KV 块。
pub const BLOCK_TABLE_ENTRIES: RowCountSource = RowCountSource::Named("block_table_entries");
/// Row counts the batches built here give (some only the named batch they are counted on).
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    DECODE_LAUNCH_ROWS, DECODE_SEGMENT_ROWS, PREFILL_ROWS, SEGMENT_ROWS, WINDOW_KEYS, HEAD_POST_ROWS, HEAD_ROWS, LOGITS_ROWS, CONTEXT_ROWS,
    TARGET_ROWS, SAMPLED_ROWS, REJECTION_ROWS, RESAMPLED_REQUESTS, STEP_REQUESTS, REQUEST_OFFSETS, BATCH_CAPACITY_ROWS, UNFILLED_ROWS,
    KV_SLOT_ROWS, SEQUENCE_SLOTS, BLOCK_TABLE_ENTRIES, RowCountSource::Named("stored_keys_ratio1"),
    RowCountSource::Named("stored_keys_ratio2"), RowCountSource::Named("loaded_keys_ratio1"), RowCountSource::Named("loaded_keys_ratio2"),
];

/// 这一步新写的压缩 KV 条数：每个 prefill 块凑满几条写几条（至少一条），decode 行在它的位置凑满一条时写一条。
pub fn stored_keys(compress_ratio: u32) -> RowCountSource {
    RowCountSource::Named(if compress_ratio == 2 { "stored_keys_ratio2" } else { "stored_keys_ratio1" })
}

/// prefill 请求的上下文一共多少条压缩 KV。
pub fn loaded_keys(compress_ratio: u32) -> RowCountSource {
    RowCountSource::Named(if compress_ratio == 2 { "loaded_keys_ratio2" } else { "loaded_keys_ratio1" })
}

pub fn has_rows(source: RowCountSource) -> BatchPredicate {
    BatchPredicate::row_count_at_most(source, 0).negated()
}

/// KV cache 的组数：全部的，和其中 draft 的。
#[derive(Clone, Copy, Debug)]
pub struct DraftGroups {
    pub(crate) kv: DeepseekV41KvGroups,
    pub draft_kv: u32,
}

/// 投机的批次规则。`BatchRules::graphs` 这时按验证宽度建。
pub struct SpeculationRules {
    pub draft_tokens: u32,
    pub kv_groups: DraftGroups,
    pub max_num_batched_tokens: u32,
    /// DeepInfer 的 target graph 和 draft graph 的尺寸；vLLM 的两种 graph 都在 `graphs` 里。
    pub deepinfer_graphs: Option<(Vec<u32>, Vec<u32>)>,
}

/// 一个 rank 的 draft 和采样。
struct DraftStep<'a> {
    layer: &'a LayerInput,
    context_rows: u32,
    resampled_requests: u32,
    shape: &'a PlumbingShape,
}

/// 部署的批次规则。
pub struct BatchRules {
    /// DP rank 数；None 是一组请求（TP）。
    pub data_parallel: Option<u32>,
    pub graphs: DeepseekV41CudaGraphs,
    pub max_model_len: u32,
    pub sliding_window: u32,
    pub replay: Option<BoundedReplay>,
    pub speculation: Option<SpeculationRules>,
}

/// 一步在一个 rank 上的样子。
pub struct RankStep<'a> {
    pub full: &'a LayerInput,
    pub late: Option<&'a LayerInput>,
    pub deferred: bool,
    pub logits_rows: u32,
}

impl BatchRules {
    pub fn iteration_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        match self.data_parallel {
            None => {
                let step = DeepseekV41Step::from_unified(input, self.max_model_len)?;
                let back = group_back_pairs(input, self.max_model_len)?;
                // 每个请求一行 logits；不投机时一个 decode 请求一行。
                let normalized = normalize_step(&self.graphs, &step, 1, step.request_count(), self.replay.as_ref(), back.as_deref());
                Ok(self.tensor_parallel_batch(&normalized))
            }
            Some(ranks) => {
                let step = normalize_ranks(&self.graphs, input, ranks as usize, self.max_model_len, self.replay.as_ref())?;
                Ok(self.data_parallel_batch(&step))
            }
        }
    }

    /// 投机的一步：target 验证，然后 draft。
    pub fn speculative_batch(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        let speculation = self.speculation.as_ref().expect("部署没有投机");
        if self.data_parallel.is_none() {
            let (target, resampled_requests, draft, shape) = normalize_dspark_input(&self.graphs, input, speculation.draft_tokens, self.max_model_len, self.replay.as_ref())?;
            let layer = LayerInput { rows: draft.rows, scheduled_rows: draft.scheduled_rows, attention: draft.attention };
            let draft = self.draft(speculation, &DraftStep { layer: &layer, context_rows: draft.context_tokens, resampled_requests, shape: &shape });
            return Ok(self.tensor_parallel_batch(&target).with_named_batch(DRAFT, draft));
        }
        let (target, ranks, _) = normalize_dp_dspark_input(&self.graphs, speculation.deepinfer_graphs.as_ref(), input, speculation.draft_tokens, self.max_model_len, self.replay.as_ref())?;
        let drafts = ranks.iter().map(|rank| self.draft(speculation, &DraftStep {
            layer: &rank.layer,
            context_rows: rank.context_tokens,
            resampled_requests: rank.decode_requests,
            shape: &rank.plumbing,
        })).collect();
        Ok(self.data_parallel_batch(&target).with_named_batch(DRAFT, over_ranks(drafts)))
    }

    fn draft(&self, rules: &SpeculationRules, step: &DraftStep) -> IterationBatch {
        let (shape, kv) = (step.shape, rules.kv_groups.kv);
        let capacity = rules.max_num_batched_tokens;
        let block_table_entries = shape.contexts.iter().map(|&kv_len| kv.swa * kv_len.div_ceil(SWA_BLOCK_SIZE) + kv.full * kv_len.div_ceil(KV_BLOCK_SIZE) + kv.ring).sum();
        let mut batch = self.rows(step.layer);
        batch.request_count = shape.draft_requests;
        batch.named_row_counts.extend([
            // draft 的每行都出 base logits。
            ("head_post_rows", step.layer.rows),
            ("head_rows", step.layer.rows),
            ("logits_rows", step.layer.rows),
            ("context_rows", step.context_rows),
            ("target_rows", shape.padded_tokens),
            ("sampled_rows", shape.logits_rows),
            ("rejection_rows", if step.resampled_requests == 0 { 0 } else { shape.logits_rows }),
            ("resampled_requests", step.resampled_requests),
            ("step_requests", shape.requests),
            ("request_offsets", if shape.requests == 0 { 0 } else { shape.requests + 1 }),
            ("batch_capacity_rows", capacity),
            ("unfilled_rows", capacity.saturating_sub(shape.padded_tokens)),
            ("kv_slot_rows", (kv.swa + kv.full + kv.ring) * capacity),
            ("sequence_slots", MAX_NUM_SEQS),
            ("block_table_entries", block_table_entries),
        ]);
        batch
    }

    pub fn tensor_parallel_batch(&self, step: &NormalizedInput) -> IterationBatch {
        let rank = RankStep { full: &step.full, late: step.replay.as_ref(), deferred: step.deferred, logits_rows: step.logits_rows };
        self.front(&rank).with_named_batch(LATE, self.late(&rank))
    }

    pub(crate) fn data_parallel_batch(&self, step: &DpStep) -> IterationBatch {
        let ranks: Vec<RankStep> = step.full.ranks.iter().enumerate().map(|(rank, full)| RankStep {
            full,
            late: step.replay.as_ref().map(|late| &late.ranks[rank]),
            deferred: step.deferred,
            logits_rows: step.logits_rows[rank],
        }).collect();
        let late = over_ranks(ranks.iter().map(|rank| self.late(rank)).collect());
        over_ranks(ranks.iter().map(|rank| self.front(rank)).collect()).with_named_batch(LATE, late)
    }

    /// cut 之前的行，和头部各段的行数。
    fn front(&self, rank: &RankStep) -> IterationBatch {
        let post_rows = rank.late.map_or(rank.full.rows, |late| late.rows);
        let head_rows = if rank.deferred { post_rows } else { rank.full.rows };
        self.rows(rank.full)
            .with_flag(SCATTERS, rank.late.is_some() && !rank.deferred)
            .with_row_count("head_post_rows", post_rows)
            .with_row_count("head_rows", head_rows)
            .with_row_count("logits_rows", rank.logits_rows)
    }

    fn late(&self, rank: &RankStep) -> IterationBatch {
        self.rows(rank.late.unwrap_or(rank.full))
            .with_flag(SPLITS_AT_CUT, rank.late.is_some())
            .with_named_batch(EVERY_ROW, self.rows(rank.full))
    }

    /// 一组层跑的行。
    pub fn rows(&self, layer: &LayerInput) -> IterationBatch {
        let attention = &layer.attention;
        let pairs = &attention.prefill_query_context_pairs;
        let live_decode_rows = attention.decode_kv_lens.len() as u32;
        let prefill_rows: u32 = pairs.iter().map(|&(query, _)| query).sum();
        let stored = |ratio: u32| {
            pairs.iter().map(|&(query, context)| (context / ratio - (context - query) / ratio).max(1)).sum::<u32>()
                + attention.decode_kv_lens.iter().filter(|&&kv| kv % ratio == 0).count() as u32
        };
        let loaded = |ratio: u32| pairs.iter().map(|&(_, context)| (context / ratio).max(1)).sum::<u32>();
        let decode_segment_rows = if live_decode_rows == 0 { 0 } else { layer.rows.saturating_sub(prefill_rows) };
        IterationBatch {
            token_count: layer.scheduled_rows,
            padded_token_count: layer.rows,
            request_count: pairs.len() as u32 + live_decode_rows,
            prefill_chunk_pairs: pairs.iter().map(|&(query, context)| (context - query, query)).collect(),
            // 投机验证的每一行也是单独的一条：decode 段把它们摊平成一行一个请求。
            decode_requests: attention.decode_kv_lens.iter().map(|&kv| DecodeRequest::single(kv + 1)).collect(),
            replays_full_graph: attention.full_graph,
            rank_batches: Vec::new(),
            named_batches: Vec::new(),
            query_shard: None,
            named_row_counts: vec![
                ("decode_launch_rows", if attention.full_graph { layer.rows } else { live_decode_rows }),
                ("decode_segment_rows", decode_segment_rows),
                ("segment_rows", prefill_rows + decode_segment_rows),
                ("prefill_rows", prefill_rows),
                ("window_keys", pairs.len() as u32 * self.sliding_window),
                ("stored_keys_ratio1", stored(1)),
                ("stored_keys_ratio2", stored(2)),
                ("loaded_keys_ratio1", loaded(1)),
                ("loaded_keys_ratio2", loaded(2)),
            ],
            flags: vec![
                (RUNS, layer.rows > 0),
                (MHC_OVERLAP, layer.rows > 0 && attention.mhc_overlap),
                (AUX_STREAM, attention.aux_stream_live),
                (HAS_DECODE, live_decode_rows > 0),
            ],
        }
    }
}

/// 各 rank 的批次合成一份；整组有没有行看有没有 rank 有行。
pub fn over_ranks(ranks: Vec<IterationBatch>) -> IterationBatch {
    let runs = ranks.iter().any(|rank| rank.flag(RUNS));
    IterationBatch::from_rank_batches(ranks).with_flag(RUNS, runs)
}
