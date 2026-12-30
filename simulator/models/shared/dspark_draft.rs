//! DSpark draft: projects hidden states of a few target layers into the draft's context, runs a block of k mask tokens through a few
//! sliding-window attention layers in one pass, then k sequential Markov steps (add the previous token's bias to the logits, argmax).
//!
//! The whole draft runs inside one projection group, as one `per_rank` region, so layers and Markov steps use [`op::repeat`].

use kernel::bridge::DType;
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Approximation, Extent, Tensor};
use op::{self, AllReducePath, AttentionHeads, CommunicationGroup, GemmOutput};

use crate::logits_exchange::{gather_logits, LogitsExchange};

use std::path::Path;
use anyhow::{Context, Result};
use serde_json::Value;

/// Row counts the deployment gives through [`with_draft_rows`]: the draft's query rows (requests · k), its KV length, its requests, and the
/// requests and query rows whose tokens one rank picks when the ranks split them.
pub const DRAFT_QUERY_ROWS: RowCountSource = RowCountSource::Named("draft_query_rows");
pub const DRAFT_KV_LEN: RowCountSource = RowCountSource::Named("draft_kv_len");
const DRAFT_REQUESTS: RowCountSource = RowCountSource::Named("draft_requests");
const DRAFT_OWN_REQUESTS: RowCountSource = RowCountSource::Named("draft_own_requests");
const DRAFT_OWN_QUERY_ROWS: RowCountSource = RowCountSource::Named("draft_own_query_rows");
/// Row counts the batches built here give (some only the named batch they are counted on).
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    DRAFT_QUERY_ROWS, DRAFT_KV_LEN, DRAFT_REQUESTS, DRAFT_OWN_REQUESTS, DRAFT_OWN_QUERY_ROWS,
];

/// The context the draft reads for all requests together: each request's context after this step, clipped to the sliding window.
pub fn context_in_window(batch: &IterationBatch, sliding_window: u32) -> u64 {
    batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| prefix + append)
        .chain(batch.decode_requests.iter().map(|request| request.kv_len))
        .map(|context| u64::from(context.min(sliding_window)))
        .sum()
}

/// The rows the busiest of a group's `ranks` samples when each rank samples whole requests, given the rows of every request. vLLM gives a
/// request to rank (its slot in the engine) mod ranks (`v1/worker/gpu/sample/batch_shard.py`). The simulator's input has no slots, so the
/// requests are dealt in turn, those with the most rows first. That is the most even deal of the requests; the slots of a real batch
/// have gaps where requests ended, so its busiest rank can have more.
pub fn busiest_rank_sampled_rows(mut rows_per_request: Vec<u32>, ranks: u32) -> u32 {
    rows_per_request.sort_unstable_by(|a, b| b.cmp(a));
    rows_per_request.iter().step_by(ranks as usize).sum()
}

/// The rows of each request that need logits: all rows of a decode request, one row of a prefill request. None for a dummy batch, which
/// has rows but no request to sample.
pub fn logits_rows_per_request(batch: &IterationBatch) -> Vec<u32> {
    if batch.request_count == 0 {
        return Vec::new();
    }
    batch.decode_requests.iter().map(|request| request.query_len).chain(batch.prefill_chunk_pairs.iter().map(|_| 1)).collect()
}

/// Adds a group's draft rows: draft_tokens per request, each reading its context in the window (the mean of [`context_in_window`]: L1
/// takes one length) plus the block. Each of the group's `ranks` picks the tokens of its share of the requests.
pub fn with_draft_rows(batch: IterationBatch, context_in_window: u64, draft_tokens: u32, ranks: u32) -> IterationBatch {
    // An idle rank's dummy batch has rows and no request to sample; the engine drafts for its one dummy request.
    let requests = if batch.token_count > 0 { batch.request_count.max(1) } else { 0 };
    let query_rows = requests * draft_tokens;
    let kv_len = if requests == 0 { 0 } else { (context_in_window / u64::from(requests)) as u32 + draft_tokens };
    let own_requests = requests.div_ceil(ranks);
    batch
        .with_row_count("draft_query_rows", query_rows)
        .with_row_count("draft_kv_len", kv_len)
        .with_row_count("draft_requests", requests)
        .with_row_count("draft_own_requests", own_requests)
        .with_row_count("draft_own_query_rows", own_requests * draft_tokens)
}

/// Whether this draft can produce draft_tokens tokens at once on tensor_parallel_size ranks.
pub fn check_draft(draft: &DsparkConfig, draft_tokens: u32, tensor_parallel_size: u32) -> Result<(), String> {
    if draft_tokens == 0 || draft_tokens > draft.block_size {
        return Err(format!("DSpark draft_tokens must be in 1..={}, got {draft_tokens}", draft.block_size));
    }
    for (what, width) in [("heads", draft.num_attention_heads), ("intermediate", draft.intermediate_size), ("vocab", draft.vocab_size)] {
        if width % tensor_parallel_size != 0 {
            return Err(format!("draft {what} {width} must divide by TP {tensor_parallel_size}"));
        }
    }
    if draft.kv_heads_per_rank(tensor_parallel_size).is_none() {
        return Err(format!("draft kv heads {} neither divide by nor divide TP {tensor_parallel_size}", draft.num_key_value_heads));
    }
    if !matches!(draft.layer_dtype, DType::Bf16 | DType::Mxfp8E4m3) {
        return Err(format!("draft layer format {:?} has no GEMM path", draft.layer_dtype));
    }
    Ok(())
}

pub struct DsparkDraft {
    config: DsparkConfig,
    draft_tokens: u32,
    group: CommunicationGroup,
    all_reduce_path: AllReducePath,
    logits_exchange: LogitsExchange,
    hidden: Dim,
    heads: AttentionHeads,
    intermediate: Dim,
    context_projection: Tensor,
    context_norm: Tensor,
    mask_embedding: Tensor,
    layer: DraftLayer,
    lm_head: Tensor,
    markov_embedding: Tensor,
    markov_head: Tensor,
}

/// One layer's weights; the layers have the same config, so one is recorded.
struct DraftLayer {
    input_norm: Tensor,
    /// The next layer's input norm; after the last layer, the final norm.
    next_input_norm: Tensor,
    context_kv: Tensor,
    qkv: Tensor,
    o_proj: Tensor,
    post_norm: Tensor,
    gate_up: Tensor,
    down: Tensor,
}

impl DsparkDraft {
    /// The caller has already run [`check_draft`].
    pub fn new(config: &DsparkConfig, draft_tokens: u32, group: CommunicationGroup, all_reduce_path: AllReducePath, logits_exchange: LogitsExchange) -> Self {
        let ranks = Dim::param("tp", group.rank_count);
        let hidden = Dim::param("draft_hidden", config.hidden_size);
        let heads = AttentionHeads {
            query_heads: Dim::param("draft_heads", config.num_attention_heads) / ranks.clone(),
            kv_heads: Dim::lit(config.kv_heads_per_rank(group.rank_count).expect("KV heads and group size were checked")),
            head_dim: Dim::param("draft_head_dim", config.head_dim),
        };
        let intermediate = Dim::param("draft_intermediate", config.intermediate_size) / ranks.clone();
        let vocab = Dim::param("vocab", config.vocab_size);
        let rank = Dim::param("markov_rank", config.markov_rank);
        let weight = |name: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("draft.{name}.weight"), shape, dtype);
        let norm = |name: &str| weight(name, vec![hidden.clone()], DType::Bf16);
        let kv_width = heads.kv_heads.clone() * heads.head_dim.clone() * 2;
        let query_width = heads.query_heads.clone() * heads.head_dim.clone();
        let layer = config.layer_dtype;
        DsparkDraft {
            context_projection: weight("fc", vec![hidden.clone(), hidden.clone() * config.num_aux_layers], DType::Bf16),
            context_norm: norm("hidden_norm"),
            mask_embedding: weight("mask_embedding", vec![Dim::lit(1), hidden.clone()], DType::Bf16),
            layer: DraftLayer {
                input_norm: norm("layers.input_norm"),
                next_input_norm: norm("layers.next_input_norm"),
                context_kv: weight("layers.context_kv", vec![kv_width.clone(), hidden.clone()], layer),
                qkv: weight("layers.qkv_proj", vec![query_width.clone() + kv_width, hidden.clone()], layer),
                o_proj: weight("layers.o_proj", vec![hidden.clone(), query_width], layer),
                post_norm: norm("layers.post_norm"),
                gate_up: weight("layers.gate_up", vec![intermediate.clone() * 2, hidden.clone()], layer),
                down: weight("layers.down", vec![hidden.clone(), intermediate.clone()], layer),
            },
            lm_head: weight("lm_head", vec![vocab.clone() / ranks, hidden.clone()], DType::Bf16),
            markov_embedding: weight("markov_w1", vec![vocab.clone(), rank.clone()], DType::Bf16),
            markov_head: weight("markov_w2", vec![vocab, rank], DType::Bf16),
            config: config.clone(),
            draft_tokens,
            group,
            all_reduce_path,
            logits_exchange,
            hidden,
            heads,
            intermediate,
        }
    }

    /// aux_hidden: several layers' hidden states for the group's real rows, [Tokens, num_aux_layers·hidden]. Returns the chosen token ids.
    pub fn forward(&self, aux_hidden: Tensor) -> Tensor {
        let context = op::gemm("draft.fc", aux_hidden, self.context_projection.transposed(), GemmOutput::New);
        let context = op::rms_norm("draft.hidden_norm", context, self.context_norm, None);
        let mask_ids = dsl::omitted_writer("draft.prepare_mask_ids", &[], vec![Extent::BatchRows(DRAFT_QUERY_ROWS)], DType::Fp32,
            "writes each request's block of draft inputs: the token just sampled, then noise tokens");
        let embedded = op::embedding("draft.mask_embedding", mask_ids, self.mask_embedding);
        let embedded = self.all_reduce("draft.embedding_all_reduce", embedded);
        let first_input = op::rms_norm("draft.first_input_norm", embedded, self.layer.input_norm, None);
        let normed = op::repeat("draft.layers", self.config.num_hidden_layers, || self.layer(embedded, first_input, context));
        let logits = op::gemm("draft.lm_head", normed, self.lm_head.transposed(), GemmOutput::New);
        match self.logits_exchange {
            // The ranks trade vocabulary shards for requests, then each picks its own requests' tokens.
            LogitsExchange::TradeForRequests => {
                let logits = op::all_to_all_as_all_reduce("draft.logits_all_to_all", logits, DRAFT_OWN_QUERY_ROWS, self.group);
                let token = op::repeat("draft.markov", self.draft_tokens, || self.markov_step(logits));
                dsl::omitted_launch("draft.gather_tokens", &[token], "gathers the token ids every rank picked; measured 16 µs on B300 with TP8");
                token
            }
            LogitsExchange::GatherOnEveryRank => {
                let logits = gather_logits("draft.", logits, self.group);
                op::repeat("draft.markov", self.draft_tokens, || self.markov_step_of_every_request(logits))
            }
        }
    }

    fn all_reduce(&self, name: &str, input: Tensor) -> Tensor {
        if self.group.rank_count == 1 { input } else { op::tensor_parallel_all_reduce(name, input, self.all_reduce_path, self.group) }
    }

    /// Takes the residual stream and this layer's normalized input, returns the next layer's (after the last layer, the final norm's output).
    /// Each norm also adds the sublayer's output to the residual, in one launch: Ergo's capture has two `fused_add_rms_norm` per layer.
    fn layer(&self, residual: Tensor, normed: Tensor, context: Tensor) -> Tensor {
        let layer = &self.layer;
        let rows = |name: &str, input: Tensor| op::approximate_dtype(name, input, self.config.layer_dtype,
            Approximation::PriceOnly("the kernel before writes the quantized rows; it is priced without that"));
        let head_dim = &self.heads.head_dim;
        let kv_width = self.heads.kv_heads.clone() * head_dim.clone();
        let query_width = self.heads.query_heads.clone() * head_dim.clone();

        // This iteration's new context is written to the sliding-window KV first.
        let context_kv = op::gemm("context_kv", rows("context_rows", context), layer.context_kv.transposed(), GemmOutput::New);
        op::elementwise("context_kv_store", &[context_kv], vec![kv_width.clone() * 2], DType::Bf16);
        let qkv = op::gemm("qkv_proj", rows("query_rows", normed), layer.qkv.transposed(), GemmOutput::New);
        dsl::define_parts(qkv, &[("query_key", query_width.clone() + kv_width.clone()), ("value", kv_width.clone())]);
        let query_key = op::elementwise("qk_norm_rope", &[dsl::part(qkv, "query_key")], vec![query_width.clone() + kv_width.clone()], DType::Bf16);
        dsl::define_parts(query_key, &[("query", query_width), ("key", kv_width)]);
        let attended = op::rectangular_attention("attention", dsl::part(query_key, "query"), dsl::part(query_key, "key"), dsl::part(qkv, "value"),
            self.draft_tokens, DRAFT_KV_LEN, &self.heads);
        let output = op::gemm("o_proj", rows("attended_rows", attended), layer.o_proj.transposed(), GemmOutput::New);
        let output = self.all_reduce("attn_all_reduce", output);
        let normed = op::residual_rms_norm("post_norm", output, residual, layer.post_norm);
        let gate_up = op::gemm("gate_up", rows("mlp_rows", normed), layer.gate_up.transposed(), GemmOutput::New);
        let activated = op::silu_and_mul("silu_and_mul", gate_up, self.intermediate.clone());
        let output = op::gemm("down", rows("activated_rows", activated), layer.down.transposed(), GemmOutput::New);
        dsl::expect_shape("down", output, &[Extent::BatchRows(DRAFT_QUERY_ROWS), Extent::Fixed(self.hidden.clone())]);
        let output = self.all_reduce("mlp_all_reduce", output);
        op::residual_rms_norm("next_input_norm", output, residual, layer.next_input_norm)
    }

    /// One row for each of this rank's requests: the previous token's rank-wide vector → a vocabulary-wide bias, added to this position's logits, then argmax.
    fn markov_step(&self, logits: Tensor) -> Tensor {
        let vocab = Dim::param("vocab", self.config.vocab_size);
        let bias = self.markov_bias(DRAFT_OWN_REQUESTS);
        let logits = op::approximate_view("position_logits", logits, vec![Extent::BatchRows(DRAFT_OWN_REQUESTS), Extent::Fixed(vocab.clone())], DType::Fp32,
            Approximation::Undefined("the row of one position of each request"));
        let biased = op::elementwise("bias_add", &[logits, bias], vec![vocab], DType::Fp32);
        op::row_reduction("greedy_argmax", biased, Dim::lit(2), DType::Fp32)
    }

    /// [`Self::markov_step`] when every rank has every request's logits. One launch adds the bias and picks the token
    /// (SGLang `_markov_sample_partial_kernel`; the 2 us launch that writes the token is not priced).
    fn markov_step_of_every_request(&self, logits: Tensor) -> Tensor {
        let bias = self.markov_bias(DRAFT_REQUESTS);
        let logits = op::approximate_view("position_logits", logits, vec![Extent::BatchRows(DRAFT_REQUESTS), Extent::Fixed(logits.last_dim())], logits.dtype(),
            Approximation::Undefined("the row of one position of each request"));
        // Priced like an argmax over the same bytes (`op::row_reduction`): half read, half written.
        let token_bytes = 2 * DType::Fp32.size_bytes();
        let half = (logits.last_dim().get() * (logits.dtype().size_bytes() + bias.dtype().size_bytes()) + token_bytes).div_ceil(2);
        op::elementwise_in_units("biased_argmax", &[logits, bias], vec![Dim::lit(2)], DType::Fp32, (half, half))
    }

    /// The vocabulary-wide bias of each request's previous token.
    fn markov_bias(&self, requests: RowCountSource) -> Tensor {
        // A token id is int64, which the sim's DType lacks; two 4-byte columns stand for it.
        let previous_token = dsl::omitted_writer("previous_token", &[], vec![Extent::BatchRows(requests), Extent::Fixed(Dim::lit(2))], DType::Fp32,
            "the token the step before picked; for the first step, the one the target sampled");
        let factor = op::embedding_with_token_ids("markov_w1_gather", previous_token, self.markov_embedding);
        op::gemm("markov_w2", factor, self.markov_head.transposed(), GemmOutput::New)
    }
}

#[derive(Clone, Debug)]
pub struct DsparkConfig {
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_hidden_layers: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub sliding_window: u32,
    pub block_size: u32,
    pub num_aux_layers: u32,
    pub markov_rank: u32,
    pub vocab_size: u32,
    /// Weight format of the decoder layers' projections (q/k/v/o, gate/up,
    /// down): `quantization_config.layers` (`bf16` or `mxfp8`), BF16 when the
    /// config has none. `fc`, the norms and the Markov head stay BF16.
    pub layer_dtype: DType,
}

/// Resident bytes of `params` dense GEMM weights stored as `dtype`: BF16 2 B,
/// MXFP8 1 B + one UE8M0 scale per 32, FP8 (per-128 block) 1 B with its
/// block scales left out (< 0.01%).
pub fn dense_weight_bytes(dtype: DType, params: u64) -> u64 {
    match dtype {
        DType::Bf16 | DType::Fp16 => params * 2,
        DType::Mxfp8E4m3 => params + params / 32,
        DType::Fp8E4m3 => params,
        other => panic!("dense_weight_bytes: no dense weight format {other:?}"),
    }
}

impl DsparkConfig {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading Ergo DSpark config {}", path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing Ergo DSpark config {}", path.display()))?;
        let num_aux_layers = root
            .get("dflash_config")
            .and_then(|d| d.get("target_layer_ids"))
            .and_then(Value::as_array)
            .or_else(|| {
                root.get("aux_hidden_state_layer_ids")
                    .and_then(Value::as_array)
            })
            .context("missing dflash_config.target_layer_ids")?
            .len() as u32;
        Ok(Self {
            hidden_size: u_field(&root, "hidden_size")?,
            intermediate_size: u_field(&root, "intermediate_size")?,
            num_hidden_layers: u_field(&root, "num_hidden_layers")?,
            num_attention_heads: u_field(&root, "num_attention_heads")?,
            num_key_value_heads: u_field(&root, "num_key_value_heads")?,
            head_dim: u_field(&root, "head_dim")?,
            sliding_window: u_field(&root, "sliding_window")?,
            block_size: u_field(&root, "block_size")?,
            num_aux_layers,
            markov_rank: u_field(&root, "markov_rank")?,
            vocab_size: u_field(&root, "vocab_size")?,
            layer_dtype: match root
                .get("quantization_config")
                .and_then(|q| q.get("layers"))
                .map(|v| v.as_str().context("quantization_config.layers must be a string"))
                .transpose()?
            {
                None | Some("bf16") => DType::Bf16,
                Some("mxfp8") => DType::Mxfp8E4m3,
                Some(other) => anyhow::bail!(
                    "DSpark quantization_config.layers must be bf16 or mxfp8, got {other:?}"
                ),
            },
        })
    }

    /// KV heads one rank holds under TP `tp`: its share, or one whole head
    /// (replicated) when TP exceeds the head count, as vLLM
    /// (`max(1, num_kv_heads // tp)`). `None` when neither divides the other.
    pub fn kv_heads_per_rank(&self, tp: u32) -> Option<u32> {
        let heads = self.num_key_value_heads;
        (heads.is_multiple_of(tp) || tp.is_multiple_of(heads)).then(|| (heads / tp).max(1))
    }

    /// Exact per-GPU resident DSpark draft weight bytes under TP `tp`.
    /// About 1.54 GiB/GPU for Ergo at TP8; the draft shares the target's embed and lm_head.
    pub fn per_gpu_weight_bytes(&self, tp: u32) -> u64 {
        let h = u64::from(self.hidden_size);
        let tp64 = u64::from(tp);
        let fc = u64::from(self.num_aux_layers) * h * h * 2;
        let kv = self.kv_heads_per_rank(tp).unwrap_or(self.num_key_value_heads / tp);
        let qkv = u64::from(self.num_attention_heads / tp + 2 * kv) * u64::from(self.head_dim) * h;
        let ctx_kv = u64::from(2 * kv) * u64::from(self.head_dim) * h;
        let o_proj = u64::from(self.num_attention_heads / tp) * u64::from(self.head_dim) * h;
        let mlp = 3 * (u64::from(self.intermediate_size) / tp64) * h;
        let layers = u64::from(self.num_hidden_layers)
            * dense_weight_bytes(self.layer_dtype, qkv + ctx_kv + o_proj + mlp);
        // markov_w1 and markov_w2, V x r in BF16, whole on every rank: vLLM's
        // `DSparkMarkovHead` builds markov_w2 with `disable_tp=True`.
        let markov = 2 * u64::from(self.vocab_size) * u64::from(self.markov_rank) * 2;
        fc + layers + markov
    }
}

fn u_field(obj: &Value, key: &str) -> Result<u32> {
    let v = obj
        .get(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("missing integer field `{key}`"))?;
    u32::try_from(v).with_context(|| format!("field `{key}` = {v} overflows u32"))
}

#[cfg(test)]
mod tests {
    use super::busiest_rank_sampled_rows;

    #[test]
    fn a_request_is_sampled_on_one_rank() {
        for (requests, ranks, rows) in [
            // One request: one rank samples all its rows.
            (vec![9], 8, 9),
            (vec![9; 8], 8, 9),
            (vec![9; 9], 8, 18),
            // Two decode requests over two ranks, then prefill requests: the first rank gets every other one.
            (vec![1, 9, 1, 9, 1], 2, 9 + 1 + 1),
            (vec![9; 3], 1, 27),
            (vec![], 8, 0),
        ] {
            assert_eq!(busiest_rank_sampled_rows(requests, ranks), rows);
        }
    }
}
