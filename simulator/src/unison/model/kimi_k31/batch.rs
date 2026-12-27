//! 部署：从一次迭代的输入构造 forward 用的各份批次。引擎规则（graph 补齐、按 TP 均分、走哪个 top-k kernel、要不要 ShardQ、
//! draft 的批次）都在这里，规则和原 arch 的 `normalize`、`worklet/kimi_k31_local.rs` 的 eval 相同。

use crate::arch::contract::{SpeculativeArchGroupInput, SpeculativeArchInput};
use crate::arch::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark::{KimiDsparkCfg, KimiK31ModelCfg, KimiK31Parallel, SHARED_STREAM_TOKENS};
use crate::timing::kernels::sparse_indexer_topk::COOPERATIVE_MAX_ROWS;
use crate::unison::batch::{fits_capture, BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};

/// 每个 DP 组一份：token_count 是真实行，padded_token_count 是进 attention 的行（补齐、按 TP 取整之后）。
pub const ATTENTION_GROUPS: &str = "attention_groups";
/// 一个 DP 组内每个 TP rank 一份（序列并行；各组补齐到同样的行数，所以只需一份划分）。
pub const TENSOR_PARALLEL_RANKS: &str = "tensor_parallel_ranks";
/// 每个 EP rank 一份（序列并行）。
pub const EXPERT_RANKS: &str = "expert_ranks";
/// 每个 DP 组一份 draft 批次。
pub const DRAFT: &str = "draft";
/// DP 组批次里：这个 rank 分到的 prefill 块。没有 ShardQ 时就是组里的全部 prefill 块。
pub const PREFILL_SHARE: &str = "prefill_share";

/// DP 组批次里的行数。
pub const PREFILL_TOKENS: RowCountSource = RowCountSource::Named("prefill_tokens");
pub const PREFILL_REQUESTS: RowCountSource = RowCountSource::Named("prefill_requests");
/// 要算 logits 的行：全部 verify 行，加每个 prefill 块一行。
pub const LOGITS_ROWS: RowCountSource = RowCountSource::Named("logits_rows");
/// draft 批次里的行数：这一步目标模型新算的行（要写进 draft 的 KV），以及它加上 draft 块的行。
pub const CONTEXT_ROWS: RowCountSource = RowCountSource::Named("context_rows");
pub const CONTEXT_AND_BLOCK_ROWS: RowCountSource = RowCountSource::Named("context_and_block_rows");

const SHARED_EXPERTS_ON_AUX_STREAM: &str = "shared_experts_on_aux_stream";
const SHARD_Q: &str = "shard_q";
const COOPERATIVE_TOPK: &str = "cooperative_topk";
const PERSISTENT_TOPK: &str = "persistent_topk";
const GRAPH_TOPK: &str = "graph_topk";

/// 共享专家在 aux stream 上和 routed 一路并行（行数不超过 [`SHARED_STREAM_TOKENS`]）。
pub fn shared_experts_on_aux_stream() -> BatchPredicate {
    BatchPredicate::flag(SHARED_EXPERTS_ON_AUX_STREAM)
}

/// prefill 的 query 按 token 重新分片（vLLM `sparse_mla_shard_q`）。
pub fn shard_q() -> BatchPredicate {
    BatchPredicate::flag(SHARD_Q)
}

pub fn cooperative_topk() -> BatchPredicate {
    BatchPredicate::flag(COOPERATIVE_TOPK)
}

pub fn persistent_topk() -> BatchPredicate {
    BatchPredicate::flag(PERSISTENT_TOPK)
}

pub fn graph_topk() -> BatchPredicate {
    BatchPredicate::flag(GRAPH_TOPK)
}

pub fn has_rows(row_count_source: RowCountSource) -> BatchPredicate {
    BatchPredicate::row_count_at_most(row_count_source, 0).negated()
}

/// vLLM `attention_config.sparse_mla_shard_q_min_tokens` 的默认值。
const SHARD_Q_MIN_TOKENS: u32 = 1024;

/// 构造批次要用的部署参数。
pub struct BatchRules {
    pub tp_size: u32,
    pub dp_size: u32,
    pub draft_tokens: u32,
    pub max_model_len: u32,
    /// 升序、无重复。
    pub capture_sizes: Vec<u32>,
    pub index_topk: u32,
    /// draft 每个请求的块长。
    pub draft_block: u32,
}

impl BatchRules {
    pub fn new(model: &KimiK31ModelCfg, draft: &KimiDsparkCfg, parallel: &KimiK31Parallel) -> Self {
        let mut capture_sizes = parallel.cudagraph_capture_sizes.clone();
        capture_sizes.sort_unstable();
        capture_sizes.dedup();
        BatchRules {
            tp_size: u32::from(parallel.tp_size),
            dp_size: u32::from(parallel.dp_size),
            draft_tokens: parallel.draft_tokens,
            max_model_len: parallel.max_model_len,
            capture_sizes,
            index_topk: model.index_topk,
            draft_block: draft.block_size,
        }
    }

    /// 引擎每个 decode 请求发射的行数；请求实际验证的行更少时，按请求发射的 kernel 仍是这么多行。
    pub fn verify_width(&self) -> u32 {
        self.draft_tokens + 1
    }

    /// 检查输入并构造这一次迭代的批次。
    pub fn iteration_batch(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        if input.draft_tokens != self.draft_tokens {
            return Err(format!("built for {} draft tokens, got {}", self.draft_tokens, input.draft_tokens));
        }
        if input.groups.len() != self.dp_size as usize {
            return Err(format!("expected {} attention DP groups, got {}", self.dp_size, input.groups.len()));
        }
        for (index, group) in input.groups.iter().enumerate() {
            self.check_group(group).map_err(|reason| format!("group {index}: {reason}"))?;
        }
        if input.groups.iter().all(|group| group.batch_tokens == 0) {
            return Err("an iteration must carry at least one token".into());
        }
        // 各组补齐到最忙那组的图尺寸；超过最大捕获尺寸时用真实行。
        let padded_rows = input.groups.iter()
            .map(|group| IterationBatch { token_count: group.batch_tokens, ..Default::default() }.with_graph_padding(&self.capture_sizes).padded_token_count)
            .max().unwrap_or(0);
        // 序列并行把一组的行均分到 TP 个 rank；纯 TP 时每个 rank 都有全部行。
        let sequence_parallel = self.dp_size > 1;
        let group_rows = if sequence_parallel { padded_rows.div_ceil(self.tp_size) * self.tp_size } else { padded_rows };
        let rows_per_gpu = if sequence_parallel { group_rows / self.tp_size } else { group_rows };
        // 有一组带 prefill，所有组都走分段的图、attention eager。
        let replays_full_graph = input.groups.iter()
            .all(|group| group.prefill_chunk_pairs.is_empty() && fits_capture(&self.capture_sizes, group.batch_tokens));

        let attention_groups = input.groups.iter().map(|group| self.attention_batch(group, group_rows, replays_full_graph)).collect();
        let draft = input.groups.iter().map(|group| self.draft_batch(group)).collect();
        let gpu_batch = IterationBatch { token_count: rows_per_gpu, padded_token_count: rows_per_gpu, replays_full_graph, ..Default::default() };
        let mut batch = gpu_batch.clone()
            .with_named_batch(ATTENTION_GROUPS, partition(attention_groups))
            .with_named_batch(DRAFT, partition(draft))
            .with_flag(SHARED_EXPERTS_ON_AUX_STREAM, rows_per_gpu <= SHARED_STREAM_TOKENS);
        if sequence_parallel {
            batch = batch
                .with_named_batch(TENSOR_PARALLEL_RANKS, partition(vec![gpu_batch.clone(); self.tp_size as usize]))
                .with_named_batch(EXPERT_RANKS, partition(vec![gpu_batch; (self.tp_size * self.dp_size) as usize]));
        }
        Ok(batch)
    }

    fn check_group(&self, group: &SpeculativeArchGroupInput) -> Result<(), String> {
        for &(prefix_tokens, appended_tokens) in &group.prefill_chunk_pairs {
            if appended_tokens == 0 {
                return Err("a prefill chunk appends no tokens".into());
            }
            let context = prefix_tokens + appended_tokens;
            if context > self.max_model_len {
                return Err(format!("context {context} exceeds max_model_len"));
            }
        }
        if let Some(request) = group.decode_requests.iter().find(|request| !(1..=self.max_model_len).contains(&request.kv_len)) {
            return Err(format!("decode context {} out of range", request.kv_len));
        }
        let rows = group.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).sum::<u32>()
            + group.decode_requests.iter().map(|request| request.query_len).sum::<u32>();
        if rows != group.batch_tokens {
            return Err(format!("batch_tokens {} != rows {rows}", group.batch_tokens));
        }
        Ok(())
    }

    fn attention_batch(&self, group: &SpeculativeArchGroupInput, group_rows: u32, replays_full_graph: bool) -> IterationBatch {
        let mut batch = IterationBatch::from_speculative_group(group);
        batch.padded_token_count = group_rows;
        batch.replays_full_graph = replays_full_graph;
        let prefill_tokens = batch.prefill_token_count();
        let prefill_requests = batch.prefill_chunk_pairs.len() as u32;
        let shard_q = self.uses_shard_q(&batch);
        let prefill_share = self.prefill_share(&batch, shard_q);
        // vLLM `indexer_topk.py`：按发射的 verify 行数选 kernel；图里重放的 persistent top-k 是捕获时的 max_seq_len。
        let verify_rows = batch.decode_request_count() * self.verify_width();
        let above_cooperative = verify_rows > COOPERATIVE_MAX_ROWS;
        let logits_rows = batch.decode_row_count() + prefill_requests;
        batch
            .with_row_count("prefill_tokens", prefill_tokens)
            .with_row_count("prefill_requests", prefill_requests)
            .with_row_count("logits_rows", logits_rows)
            .with_named_batch(PREFILL_SHARE, prefill_share)
            .with_flag(SHARD_Q, shard_q)
            .with_flag(COOPERATIVE_TOPK, verify_rows > 0 && !above_cooperative)
            .with_flag(PERSISTENT_TOPK, above_cooperative && !replays_full_graph)
            .with_flag(GRAPH_TOPK, above_cooperative && replays_full_graph)
    }

    /// vLLM `build_shardq_split`：prefill token 够多、有请求的上下文超过 top-k、最长的块够每个 rank 分到 zigzag 的两段。
    fn uses_shard_q(&self, batch: &IterationBatch) -> bool {
        let pairs = &batch.prefill_chunk_pairs;
        self.tp_size > 1
            && batch.prefill_token_count() >= SHARD_Q_MIN_TOKENS
            && pairs.iter().any(|&(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens > self.index_topk)
            && pairs.iter().any(|&(_, appended_tokens)| appended_tokens >= 2 * self.tp_size)
    }

    /// 这个 rank 分到的 prefill 块。ShardQ 时每块的 query 按 zigzag 分给各 rank，平均因果跨度不变（`上下文 − append/2`），
    /// 所以一个 rank 的那份等价于 `q' = ceil(append / tp)` 个 query、结尾在 `上下文 − append/2 + q'/2` 的一块。
    fn prefill_share(&self, batch: &IterationBatch, shard_q: bool) -> IterationBatch {
        let prefill_chunk_pairs: Vec<(u32, u32)> = batch.prefill_chunk_pairs.iter()
            .map(|&(prefix_tokens, appended_tokens)| {
                if !shard_q {
                    return (prefix_tokens, appended_tokens);
                }
                let share = appended_tokens.div_ceil(self.tp_size);
                let context = (prefix_tokens + appended_tokens - appended_tokens / 2 + share / 2).max(share);
                (context - share, share)
            })
            .collect();
        let token_count = prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).sum();
        IterationBatch { token_count, padded_token_count: token_count, request_count: batch.request_count, prefill_chunk_pairs, ..Default::default() }
    }

    /// 每个请求（prefill 的也算）draft 一整块；kv_len 是这一步之后目标模型的上下文。
    fn draft_batch(&self, group: &SpeculativeArchGroupInput) -> IterationBatch {
        let contexts = group.prefill_chunk_pairs.iter().map(|&(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens)
            .chain(group.decode_requests.iter().map(|request| request.kv_len));
        let decode_requests: Vec<DecodeRequest> = contexts.map(|kv_len| DecodeRequest { kv_len, query_len: self.draft_block, committed_rows: 0 }).collect();
        let request_count = decode_requests.len() as u32;
        let block_rows = request_count * self.draft_block;
        IterationBatch { token_count: block_rows, padded_token_count: block_rows, request_count, decode_requests, ..Default::default() }
            .with_row_count("context_rows", group.batch_tokens)
            .with_row_count("context_and_block_rows", group.batch_tokens + block_rows)
    }
}

/// 一种 rank 划分。只有 `rank_batches` 有意义：各份共用同一批 token，加起来不是整个迭代的行数，所以不用 `from_rank_batches` 求和。
fn partition(rank_batches: Vec<IterationBatch>) -> IterationBatch {
    IterationBatch { rank_batches, ..Default::default() }
}
