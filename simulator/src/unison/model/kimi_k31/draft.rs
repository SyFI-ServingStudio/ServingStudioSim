//! DSpark draft: one per DP group, with TP across the whole group. A block of mask queries passes through a few sliding-window attention
//! layers at once, then a Markov head samples position by position. Runs on the draft's own batch (requests × block length rows); the
//! rows the target just computed are first projected and written to the draft's KV.

use crate::unison::model::kimi_k31::config::KimiDsparkCfg;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Extent, Tensor};
use crate::unison::op::{self, AttentionHeads, BlockQueryKv, GemmOutput};

use super::batch::{has_rows, CONTEXT_AND_BLOCK_ROWS, CONTEXT_ROWS};
use super::model::TensorParallelGroup;

struct DraftLayer {
    input_norm: Tensor,
    context_kv: Tensor,
    qkv_proj: Tensor,
    o_proj: Tensor,
    post_norm: Tensor,
    gate_up: Tensor,
    down: Tensor,
}

pub struct DsparkDraft {
    aux_projection: Tensor,
    embedding: Tensor,
    layers: Vec<DraftLayer>,
    final_norm: Tensor,
    lm_head: Tensor,
    markov_w1: Tensor,
    markov_w2: Tensor,
    heads: AttentionHeads,
    intermediate: Dim,
    block_size: u32,
    sliding_window: u32,
    draft_tokens: u32,
    group: TensorParallelGroup,
}

impl DsparkDraft {
    pub fn new(draft: &KimiDsparkCfg, draft_tokens: u32, tensor_parallel_size: &Dim, group: TensorParallelGroup) -> Self {
        let hidden = Dim::param("draft_hidden", draft.hidden);
        let heads = AttentionHeads {
            query_heads: Dim::param("draft_heads", draft.num_heads) / tensor_parallel_size.clone(),
            kv_heads: Dim::param("draft_kv_heads", draft.num_kv_heads) / tensor_parallel_size.clone(),
            head_dim: Dim::param("draft_head_dim", draft.head_dim),
        };
        let intermediate = Dim::param("draft_intermediate", draft.intermediate_size) / tensor_parallel_size.clone();
        let vocab = Dim::param("draft_vocab", draft.vocab_size);
        let rank = Dim::param("markov_rank", draft.markov_rank);
        let query_width = heads.query_heads.clone() * heads.head_dim.clone();
        let kv_width = heads.kv_heads.clone() * heads.head_dim.clone();
        let weight = |name: &str, shape: Vec<Dim>| dsl::parameter(&format!("draft.{name}.weight"), shape, DType::Bf16);
        DsparkDraft {
            aux_projection: weight("fc", vec![hidden.clone(), draft.num_aux_layers * hidden.clone()]),
            embedding: weight("mask_embedding", vec![vocab.clone(), hidden.clone()]),
            layers: (0..draft.num_layers).map(|layer| {
                let weight = |name: &str, shape: Vec<Dim>| weight(&format!("layers.{layer}.{name}"), shape);
                DraftLayer {
                    input_norm: weight("input_norm", vec![hidden.clone()]),
                    context_kv: weight("context_kv", vec![2 * kv_width.clone(), hidden.clone()]),
                    qkv_proj: weight("qkv_proj", vec![query_width.clone() + 2 * kv_width.clone(), hidden.clone()]),
                    o_proj: weight("o_proj", vec![hidden.clone(), query_width.clone()]),
                    post_norm: weight("post_norm", vec![hidden.clone()]),
                    gate_up: weight("gate_up", vec![2 * intermediate.clone(), hidden.clone()]),
                    down: weight("down", vec![hidden.clone(), intermediate.clone()]),
                }
            }).collect(),
            final_norm: weight("final_norm", vec![hidden.clone()]),
            lm_head: weight("lm_head", vec![vocab.clone() / tensor_parallel_size.clone(), hidden]),
            markov_w1: weight("markov_w1", vec![vocab.clone(), rank.clone()]),
            markov_w2: weight("markov_w2", vec![vocab, rank]),
            heads,
            intermediate,
            block_size: draft.block_size,
            sliding_window: draft.sliding_window,
            draft_tokens,
            group,
        }
    }

    /// The outputs of the target's aux layers, concatenated per row. The concat launches no kernel, so the result is a port.
    fn aux_hidden_states(&self, dp_group: u32) -> Tensor {
        dsl::input_port(&format!("draft.aux_hidden_states.dp_group{dp_group}"),
            vec![Extent::BatchRows(CONTEXT_ROWS), Extent::Fixed(self.aux_projection.last_dim())], DType::Bf16, false)
    }

    /// Returns the drafted token ids [Requests, draft_tokens]. A group with no requests writes zero throughout.
    pub fn forward(&self, dp_group: u32) -> Tensor {
        let has_context = has_rows(CONTEXT_ROWS);
        let aux_hidden = self.aux_hidden_states(dp_group);
        let context = dsl::when(&has_context, || op::gemm("draft.fc", aux_hidden, self.aux_projection.transposed(), GemmOutput::New));
        dsl::when(&has_rows(RowCountSource::Requests), || {
            let mask_tokens = dsl::input_port(&format!("draft.mask_tokens.dp_group{dp_group}"), vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, false);
            let embedded = op::embedding("draft.mask_embedding", mask_tokens, self.embedding);
            let mut hidden = self.group.all_reduce("draft.embedding_all_reduce", embedded);
            // Each DP group finishes its whole draft before they wait for each other, so the layers are inside the rank region.
            for (index, layer) in self.layers.iter().enumerate() {
                hidden = dsl::in_layer(index, || self.layer_forward(layer, hidden, context));
            }
            let normed = op::rms_norm("draft.final_norm", hidden, self.final_norm, None);
            let base_logits = op::gemm("draft.lm_head", normed, self.lm_head.transposed(), GemmOutput::New);
            op::dspark_markov_steps("draft.markov", base_logits, self.markov_w1, self.markov_w2, self.draft_tokens)
        })
    }

    fn layer_forward(&self, layer: &DraftLayer, hidden: Tensor, context: Tensor) -> Tensor {
        let name = |suffix: &str| format!("draft.layer.{suffix}");
        let kv_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone();
        let query_width = self.heads.query_heads.clone() * self.heads.head_dim.clone();
        let normed = op::rms_norm(&name("input_norm"), hidden, layer.input_norm, None);
        let context_kv = dsl::when(&has_rows(CONTEXT_ROWS), || op::gemm(&name("context_kv"), context, layer.context_kv.transposed(), GemmOutput::New));
        // The KV of the new context and of the draft block is written to the fp8 sliding-window cache together.
        let new_kv = dsl::view_with_rows(context_kv, CONTEXT_AND_BLOCK_ROWS, &name("new_kv"));
        op::elementwise(&name("context_kv_store"), &[new_kv], vec![2 * kv_width.clone()], DType::Fp8E4m3);
        let qkv = op::gemm(&name("qkv_proj"), normed, layer.qkv_proj.transposed(), GemmOutput::New);
        dsl::define_parts(qkv, &[("qk", query_width + kv_width.clone()), ("value", kv_width)]);
        let query_key = dsl::part(qkv, "qk");
        let query_key = op::elementwise(&name("qk_norm_rope"), &[query_key], vec![query_key.last_dim()], DType::Bf16);
        let attended = op::sliding_window_block_attention(&name("attention"), &[query_key, dsl::part(qkv, "value")], &self.heads, DType::Fp8E4m3, DType::Bf16, self.block_size,
            self.sliding_window, BlockQueryKv::MeanContextAndBlock);
        let attended = op::gemm(&name("o_proj"), attended, layer.o_proj.transposed(), GemmOutput::New);
        let hidden = self.group.all_reduce(&name("attn_all_reduce"), attended);
        let normed = op::rms_norm(&name("post_norm"), hidden, layer.post_norm, None);
        let gate_up = op::gemm(&name("gate_up"), normed, layer.gate_up.transposed(), GemmOutput::New);
        let activated = op::silu_and_mul(&name("silu_and_mul"), gate_up, self.intermediate.clone());
        let output = op::gemm(&name("down"), activated, layer.down.transposed(), GemmOutput::New);
        self.group.all_reduce(&name("mlp_all_reduce"), output)
    }
}
