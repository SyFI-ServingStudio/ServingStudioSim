//! Connects a whole-iteration inference model to the simulator: a compiled forward, a deployment rule that turns the iteration input
//! into a batch, and the deployment's facts (KV layout, weight layout, GPU count). A model file writes only the forward and the rule.

use contract::{IterwiseUnifiedModel, UnifiedArchInput};
use contract::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision, gqa_kv_bytes_per_token, gqa_placement};
use contract::weight_layout::WeightLayout;
use kernel::bridge::DType;
use kernel::{CostManifest, LeafMetrics, SlotInput};
use language::batch::{IterationBatch, RowCountSource};
use language::compile::CompiledProgram;

/// The deployment's batch rule: checks the input and builds the batch (padding, short appends, rows per rank, conditions).
pub type BatchRule = Box<dyn Fn(&UnifiedArchInput) -> Result<IterationBatch, String> + Send + Sync>;

pub struct UnisonIterwiseModel {
    pub name: String,
    pub forward: CompiledProgram,
    pub batch_rule: BatchRule,
    pub kv_cache_layout: KvCacheLayout,
    pub weight_layout: Option<WeightLayout>,
    pub gpus_per_replica: u16,
    pub attention_dp_groups: u16,
    /// Whether cost_log records each decode request's context length (only for models whose price uses it).
    pub logs_decode_kv_lens: bool,
}

impl UnisonIterwiseModel {
    fn batch(&self, input: &UnifiedArchInput) -> IterationBatch {
        (self.batch_rule)(input).unwrap_or_else(|reason| panic!("{}: {reason}", self.name))
    }
}

impl IterwiseUnifiedModel for UnisonIterwiseModel {
    fn check_input(&self, input: &UnifiedArchInput) -> Result<(), String> {
        (self.batch_rule)(input).map(drop)
    }
    fn eval_iter(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.batch(input), slots, scratch)
    }
    fn eval_iter_with_inputs(&self, input: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.forward.eval_with_inputs(&self.batch(input), slots, scratch, inputs)
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }
    fn weight_layout(&self) -> Option<WeightLayout> {
        self.weight_layout.clone()
    }
    fn logs_decode_kv_lens(&self) -> bool {
        self.logs_decode_kv_lens
    }
    fn gpus_per_replica(&self) -> u16 {
        self.gpus_per_replica
    }
    fn num_attn_dp_groups(&self) -> u16 {
        self.attention_dp_groups
    }
}

/// What a DP rank without requests runs while another rank has work, by the engine that the program follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdleRank {
    /// vLLM: one dummy decode request ([`IterationBatch::dummy_decode`]).
    DummyDecode,
    /// SGLang: a batch of no tokens (`schedule_batch.py`, `prepare_for_idle`). The rank only takes part in the exchanges.
    NoTokens,
}

/// One batch per DP group; a wrong group count is a wiring error.
pub fn one_batch_per_group(input: &UnifiedArchInput, group_count: u16, idle_rank: IdleRank) -> Result<IterationBatch, String> {
    if input.groups.len() != usize::from(group_count) {
        return Err(format!("expected {group_count} groups, got {}", input.groups.len()));
    }
    let groups = input.groups.iter().map(IterationBatch::from_group).collect();
    Ok(match idle_rank {
        IdleRank::DummyDecode => IterationBatch::from_data_parallel_ranks(groups),
        IdleRank::NoTokens => IterationBatch::from_rank_batches(groups),
    })
}

/// Deployments with one TP group: checks that the input is consistent and no context exceeds max_model_len, and returns the batch.
pub fn single_group(input: &UnifiedArchInput, max_model_len: u32) -> Result<IterationBatch, String> {
    let [group] = input.groups.as_slice() else { return Err(format!("expected 1 group, got {}", input.groups.len())) };
    let mut prefill_tokens = 0_u32;
    for (request, &(prefix_tokens, appended_tokens)) in group.prefill_chunk_pairs.iter().enumerate() {
        if appended_tokens == 0 {
            return Err(format!("prefill request {request} appends no tokens"));
        }
        let context = prefix_tokens.checked_add(appended_tokens).ok_or_else(|| format!("the context of prefill request {request} overflows u32"))?;
        if context > max_model_len {
            return Err(format!("prefill request {request} has context {context}, above {max_model_len}"));
        }
        prefill_tokens = prefill_tokens.checked_add(appended_tokens).ok_or("the prefill token count overflows u32")?;
    }
    if let Some((request, context)) = group.decode_kv_lens.iter().enumerate().find(|(_, context)| !(1..=max_model_len).contains(*context)) {
        return Err(format!("decode request {request} has context {context}, outside 1..={max_model_len}"));
    }
    let given = (group.prefill_tokens, group.decode_tokens, group.batch_tokens);
    let decode_tokens = group.decode_kv_lens.len() as u32;
    let batch_tokens = prefill_tokens.checked_add(decode_tokens).ok_or("the token count overflows u32")?;
    let expected = (prefill_tokens, decode_tokens, batch_tokens);
    if given != expected {
        return Err(format!("(prefill, decode, total) token counts {given:?} do not match the request lists' {expected:?}"));
    }
    if batch_tokens == 0 {
        return Err("an iteration needs at least one token".to_string());
    }
    Ok(IterationBatch::from_group(group))
}

/// Rows the varlen attention launches with: the padded rows when every request has exactly one query token, else 0.
pub const UNIFORM_DECODE_ROWS: RowCountSource = RowCountSource::Named("uniform_decode_rows");

/// Every request has exactly one query token (a prefill that appends one token counts too).
pub fn is_uniform_decode(batch: &IterationBatch) -> bool {
    batch.prefill_chunk_pairs.iter().all(|&(_, appended_tokens)| appended_tokens == 1)
}

/// Adds [`UNIFORM_DECODE_ROWS`]; call it after padding.
pub fn with_uniform_decode_rows(batch: IterationBatch) -> IterationBatch {
    let rows = if is_uniform_decode(&batch) { batch.padded_token_count } else { 0 };
    batch.with_row_count("uniform_decode_rows", rows)
}

/// The deployment's CUDA graph capture sizes, ascending without duplicates.
pub fn sorted_capture_sizes(capture_sizes: &[u32]) -> Vec<u32> {
    let mut sizes = capture_sizes.to_vec();
    sizes.sort_unstable();
    sizes.dedup();
    sizes
}

/// The sizes vLLM's MRV1 runner captures when a decode request presents `verify_width` rows (`CompilationConfig.
/// adjust_cudagraph_sizes_for_spec_decode`): each size rounded up to whole requests, without those above the largest one asked for.
/// Ascending, no duplicates.
pub fn verify_capture_sizes(capture_sizes: &[u32], verify_width: u32) -> Vec<u32> {
    let largest = capture_sizes.iter().copied().max().unwrap_or(0);
    let whole_requests: Vec<u32> = capture_sizes.iter().map(|size| size.next_multiple_of(verify_width)).filter(|&size| size <= largest).collect();
    sorted_capture_sizes(&whole_requests)
}

/// Layout where every layer is GQA and the KV grows only with tokens: bytes per token, over all layers and one attention TP group.
pub fn gqa_kv_cache_layout(num_layers: u32, kv_heads: u32, head_dim: u32, kv_dtype: DType, attention_tp: u16) -> KvCacheLayout {
    let bytes_per_token = gqa_kv_bytes_per_token(u64::from(num_layers), u64::from(kv_heads), u64::from(head_dim), u64::from(head_dim), u64::from(kv_dtype.size_bytes()));
    let part = KvCachePart::per_token("gqa", bytes_per_token, KvPrecision::of(kv_dtype)).placed(gqa_placement(u64::from(kv_heads), u64::from(attention_tp)));
    KvCacheLayout::new().with_part(part)
}
