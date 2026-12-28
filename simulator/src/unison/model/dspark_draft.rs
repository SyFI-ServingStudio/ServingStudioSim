//! DSpark draft：把 target 几层的隐状态投影成 draft 的上下文，一块 k 个 mask token 过几层滑窗 attention 一次算完，
//! 再顺序走 k 步 Markov 头（每步把上一个 token 的 bias 加进 logits 取 argmax）。
//!
//! 整个 draft 在一个投影组里跑完，是一个 `per_rank` 区域，所以层和 Markov 步用 [`op::repeat`]。

use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Approximation, Extent, Tensor};
use crate::unison::op::{self, AllReducePath, AttentionHeads, CommunicationGroup, GemmOutput};

/// The draft checkpoint's config, shared by every target with this draft. Defined in the hand-written arch until that is removed.
pub use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoDsparkCfg as DsparkConfig;

/// 部署给的行数：draft 的 query 行（请求数 · k）和它的 KV 长度。由 [`with_draft_rows`] 填。
pub const DRAFT_QUERY_ROWS: RowCountSource = RowCountSource::Named("draft_query_rows");
pub const DRAFT_KV_LEN: RowCountSource = RowCountSource::Named("draft_kv_len");
/// Row counts the batches built here give (some only the named batch they are counted on).
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    DRAFT_QUERY_ROWS, DRAFT_KV_LEN,
];

/// 给一个投影组的批次补上 draft 的行数：每个请求 draft_tokens 行，看滑窗里的上下文（L1 只收一个长度，取平均）加整块自己。
pub fn with_draft_rows(batch: IterationBatch, mean_context: u32, draft_tokens: u32, sliding_window: u32) -> IterationBatch {
    let query_rows = batch.request_count * draft_tokens;
    let kv_len = if query_rows == 0 { 0 } else { mean_context.min(sliding_window) + draft_tokens };
    batch.with_row_count("draft_query_rows", query_rows).with_row_count("draft_kv_len", kv_len)
}

/// 这个 draft 能不能在 tensor_parallel_size 个 rank 上一次出 draft_tokens 个 token。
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
    hidden: Dim,
    heads: AttentionHeads,
    intermediate: Dim,
    context_projection: Tensor,
    context_norm: Tensor,
    mask_embedding: Tensor,
    layer: DraftLayer,
    final_norm: Tensor,
    lm_head: Tensor,
    markov_embedding: Tensor,
    markov_head: Tensor,
}

/// 一层的权重；各层 config 相同，录一份。
struct DraftLayer {
    input_norm: Tensor,
    context_kv: Tensor,
    qkv: Tensor,
    o_proj: Tensor,
    post_norm: Tensor,
    gate_up: Tensor,
    down: Tensor,
}

impl DsparkDraft {
    /// 调用方已用 [`check_draft`] 检查过。
    pub fn new(config: &DsparkConfig, draft_tokens: u32, group: CommunicationGroup, all_reduce_path: AllReducePath) -> Self {
        let ranks = Dim::param("tp", group.rank_count);
        let hidden = Dim::param("draft_hidden", config.hidden_size);
        let heads = AttentionHeads {
            query_heads: Dim::param("draft_heads", config.num_attention_heads) / ranks.clone(),
            kv_heads: Dim::lit(config.kv_heads_per_rank(group.rank_count).expect("KV 头和组大小已检查")),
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
                context_kv: weight("layers.context_kv", vec![kv_width.clone(), hidden.clone()], layer),
                qkv: weight("layers.qkv_proj", vec![query_width.clone() + kv_width, hidden.clone()], layer),
                o_proj: weight("layers.o_proj", vec![hidden.clone(), query_width], layer),
                post_norm: norm("layers.post_norm"),
                gate_up: weight("layers.gate_up", vec![intermediate.clone() * 2, hidden.clone()], layer),
                down: weight("layers.down", vec![hidden.clone(), intermediate.clone()], layer),
            },
            final_norm: norm("final_norm"),
            lm_head: weight("lm_head", vec![vocab.clone() / ranks, hidden.clone()], DType::Bf16),
            markov_embedding: weight("markov_w1", vec![vocab.clone(), rank.clone()], DType::Bf16),
            markov_head: weight("markov_w2", vec![vocab, rank], DType::Bf16),
            config: config.clone(),
            draft_tokens,
            group,
            all_reduce_path,
            hidden,
            heads,
            intermediate,
        }
    }

    /// aux_hidden: 组里全部真实行的几层隐状态，[Tokens, num_aux_layers·hidden]。返回选出的 token id。
    pub fn forward(&self, aux_hidden: Tensor) -> Tensor {
        let context = op::gemm("draft.fc", aux_hidden, self.context_projection.transposed(), GemmOutput::New);
        let context = op::rms_norm("draft.hidden_norm", context, self.context_norm, None);
        let mask_ids = dsl::omitted_writer("draft.prepare_mask_ids", &[], vec![Extent::BatchRows(DRAFT_QUERY_ROWS)], DType::Fp32,
            "writes each request's block of draft inputs: the token just sampled, then noise tokens");
        let embedded = op::embedding("draft.mask_embedding", mask_ids, self.mask_embedding);
        let embedded = self.all_reduce("draft.embedding_all_reduce", embedded);
        let hidden = op::repeat("draft.layers", self.config.num_hidden_layers, || self.layer(embedded, context));
        let normed = op::rms_norm("draft.final_norm", hidden, self.final_norm, None);
        let logits = op::gemm("draft.lm_head", normed, self.lm_head.transposed(), GemmOutput::New);
        op::repeat("draft.markov", self.draft_tokens, || self.markov_step(logits))
    }

    fn all_reduce(&self, name: &str, input: Tensor) -> Tensor {
        if self.group.rank_count == 1 { input } else { op::tensor_parallel_all_reduce(name, input, self.all_reduce_path, self.group) }
    }

    fn layer(&self, hidden: Tensor, context: Tensor) -> Tensor {
        let layer = &self.layer;
        let rows = |name: &str, input: Tensor| op::approximate_dtype(name, input, self.config.layer_dtype,
            Approximation::PriceOnly("the kernel before writes the quantized rows; it is priced without that"));
        let head_dim = &self.heads.head_dim;
        let kv_width = self.heads.kv_heads.clone() * head_dim.clone();
        let query_width = self.heads.query_heads.clone() * head_dim.clone();

        let normed = op::rms_norm("input_norm", hidden, layer.input_norm, None);
        // 这一迭代的新上下文先写进滑窗 KV。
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
        let not_added = "adds the sublayer's output to the residual stream; the addition is not recorded and the next call reads the output alone";
        dsl::omitted_launch("attn_residual_add", &[hidden, output], not_added);

        let normed = op::rms_norm("post_norm", output, layer.post_norm, None);
        let gate_up = op::gemm("gate_up", rows("mlp_rows", normed), layer.gate_up.transposed(), GemmOutput::New);
        let activated = op::silu_and_mul("silu_and_mul", gate_up, self.intermediate.clone());
        let output = op::gemm("down", rows("activated_rows", activated), layer.down.transposed(), GemmOutput::New);
        dsl::expect_shape("down", output, &[Extent::BatchRows(DRAFT_QUERY_ROWS), Extent::Fixed(self.hidden.clone())]);
        let output = self.all_reduce("mlp_all_reduce", output);
        dsl::omitted_launch("mlp_residual_add", &[output], not_added);
        output
    }

    /// 每个请求一行：上一个 token 的 rank 维向量 → 全词表 bias，加进这个位置的 logits，取 argmax。
    fn markov_step(&self, logits: Tensor) -> Tensor {
        let row = |width: Dim| vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(width)];
        let vocab = Dim::param("vocab", self.config.vocab_size);
        // token id 是 int64；Sim 的 DType 没有它，用两个 4 字节的列表示。
        let previous_token = dsl::omitted_writer("previous_token", &[], row(Dim::lit(2)), DType::Fp32, "the token the step before picked; for the first step, the one the target sampled");
        let factor = op::embedding_with_token_ids("markov_w1_gather", previous_token, self.markov_embedding);
        let bias = op::gemm("markov_w2", factor, self.markov_head.transposed(), GemmOutput::New);
        let logits = op::approximate_view("position_logits", logits, row(vocab.clone()), DType::Fp32,
            Approximation::Undefined("one position's row of each request, over the whole vocabulary; how the ranks' vocabulary shards are gathered is not recorded"));
        let biased = op::elementwise("bias_add", &[logits, bias], vec![vocab], DType::Fp32);
        op::row_reduction("greedy_argmax", biased, Dim::lit(2), DType::Fp32)
    }
}
