//! One Qwen3 MoE layer and the two ends of the model, in stages that can be called alone: the whole-iteration program and the layerwise
//! programs of AFD are both built from them. Modeling decisions: embedding and local_reduce are `elementwise` byte placeholders that
//! read and write one hidden row per token; RoPE, residual additions and the top-k selection are not priced; routing gives
//! only each expert's average share; lm_head runs only on each request's last token.

use std::sync::Arc;

use crate::config::MoeModelCfg;
use kernel::bridge::DType;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Extent, Tensor};
use model_shared::gqa_blocks::{paged_kv_cache, GqaAttentionBlock, GqaShape, Linear, QueryKeyValue, RESIDUAL_NOT_ADDED};
use model_shared::grouped_experts::Experts;
use crate::experts::{ExpertPlacement, EXPERT_RANKS};
use op::{self, AllReduceNormNames, CommunicationGroup, FusedAllReduceLimit, PointToPointExchange};

/// Deployment facts the model uses.
pub struct Deployment {
    /// Attention TP inside one DP group.
    pub attention_parallel: CommunicationGroup,
    pub attention_dp_groups: u32,
    /// EP dispatch / combine.
    pub exchange: Arc<PointToPointExchange>,
    pub experts: ExpertPlacement,
}

pub struct Qwen3Moe<'a> {
    model: &'a MoeModelCfg,
    deployment: &'a Deployment,
    embedding: Tensor,
    pub layers: Vec<Qwen3MoeLayer>,
    final_norm: Tensor,
    lm_head: Linear,
}

pub struct Qwen3MoeLayer {
    attention: GqaAttentionBlock,
    post_attention_norm: Tensor,
    router: Linear,
    experts: Vec<Experts>,
}

/// The residual stream, and its normalized copy that the next sublayer reads.
#[derive(Clone, Copy)]
pub struct NormedHidden {
    pub residual: Tensor,
    pub normed: Tensor,
}

pub fn attention_shape(model: &MoeModelCfg, tensor_parallel_size: u32) -> GqaShape {
    GqaShape {
        hidden: model.hidden.clone(),
        heads: GqaShape::sharded_heads(&model.num_qo_heads, &model.num_kv_heads, &model.head_dim, &Dim::param("attn_tp", tensor_parallel_size)),
        activation_dtype: model.dtype,
        linear_dtype: model.compute_dtype(),
        kv_cache: paged_kv_cache(model.kv_dtype),
    }
}

impl<'a> Qwen3Moe<'a> {
    pub fn new(model: &'a MoeModelCfg, deployment: &'a Deployment, num_layers: u32) -> Self {
        let shape = attention_shape(model, deployment.attention_parallel.rank_count);
        let layers = (0..num_layers).map(|layer| Qwen3MoeLayer {
            attention: GqaAttentionBlock::new(&format!("layers.{layer}.attn_block"), shape.clone()),
            post_attention_norm: dsl::parameter(&format!("layers.{layer}.post_attn_norm.weight"), vec![model.hidden.clone()], model.dtype),
            router: Linear::new(&format!("layers.{layer}.router"), model.num_experts.clone(), model.hidden.clone(), model.dtype),
            experts: (0..deployment.experts.rank_count()).map(|rank| deployment.experts.experts(&format!("layers.{layer}.experts"), model, rank)).collect(),
        }).collect();
        Qwen3Moe {
            model,
            deployment,
            embedding: dsl::parameter("embedding.weight", vec![model.vocab.clone(), model.hidden.clone()], model.dtype),
            layers,
            final_norm: dsl::parameter("final_norm.weight", vec![model.hidden.clone()], model.dtype),
            lm_head: Linear::new("lm_head", model.vocab.clone(), model.hidden.clone(), model.dtype),
        }
    }

    /// Weight of layer layer_index's input_norm, or of final_norm after the last layer.
    pub fn norm_before_layer(&self, layer_index: usize) -> Tensor {
        self.layers.get(layer_index).map_or(self.final_norm, |layer| layer.attention.input_norm)
    }

    /// Every DP group runs the region on its own tokens; the wall time is the slowest group's.
    pub fn each_dp_group<Output>(&self, region: impl FnMut(u32) -> Output) -> Vec<Output> {
        dsl::per_rank_with_local_batch(self.deployment.attention_dp_groups, region)
    }

    /// Placeholder kernel that reads and writes one hidden row per token. Activations are bf16 also with fp8 weights.
    fn hidden_row_placeholder(&self, name: &str, reads: &[Tensor]) -> Tensor {
        let row_bytes = self.model.hidden.clone() * Dim::param("bytes", self.model.dtype.size_bytes());
        op::elementwise_with_bytes(name, reads, RowCountSource::Tokens, row_bytes.clone(), row_bytes, self.model.hidden.clone(), self.model.dtype)
    }

    pub fn embed(&self) -> Tensor {
        // Token ids are not priced; Fp32 stands for their 4 bytes each.
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, false);
        self.hidden_row_placeholder("embedding", &[token_ids, self.embedding])
    }

    /// The attention sublayer of one DP group; the output is already all-reduced in the TP group.
    pub fn attention(&self, layer: &Qwen3MoeLayer, hidden: Tensor) -> Tensor {
        let partial = layer.attention.forward("attn_block", hidden);
        let output = self.sum_attention_output("attn_block.tp_allreduce", partial);
        dsl::omitted_launch("attn_residual_add", &[hidden, output], RESIDUAL_NOT_ADDED);
        output
    }

    /// The input of vLLM's first layer; the later layers' norm is part of the all-reduce before them.
    pub fn first_input_norm(&self, embedded: Tensor) -> NormedHidden {
        NormedHidden { residual: embedded, normed: op::rms_norm("first_input_norm", embedded, self.norm_before_layer(0), None) }
    }

    /// vLLM's attention sublayer: all-reduce, residual and the norm before the FFN are one fused kernel, split above its row limit.
    pub fn attention_with_fused_norm(&self, layer: &Qwen3MoeLayer, hidden: NormedHidden) -> NormedHidden {
        let partial = layer.attention.forward_normed("attn_block", hidden.normed);
        let names = AllReduceNormNames { all_reduce: "attn_block.tp_allreduce", fused: Some("attn_block.tp_allreduce_residual_norm") };
        let (residual, normed) = op::all_reduce_then_norm(&names, partial, hidden.residual, layer.post_attention_norm, self.deployment.attention_parallel, FusedAllReduceLimit::VllmMessageSize,
            |summed| op::rms_norm("attn_block.tp_allreduce_fallback_norm", summed, layer.post_attention_norm, None));
        NormedHidden { residual, normed }
    }

    /// AFD: what the FFN side runs before attention, the norm and the QKV projection.
    pub fn pre_attention(&self, layer: &Qwen3MoeLayer, hidden: Tensor) -> QueryKeyValue {
        layer.attention.normalize_and_project("pre_attn", hidden)
    }

    /// AFD: what the FFN side runs on the received attention output, o_proj and the all-reduce.
    pub fn project_attention_output(&self, layer: &Qwen3MoeLayer, attention: Tensor) -> Tensor {
        let partial = layer.attention.project_output("post_attn", attention);
        self.sum_attention_output("post_attn.tp_allreduce", partial)
    }

    fn sum_attention_output(&self, name: &str, partial: Tensor) -> Tensor {
        op::all_reduce(name, partial, self.deployment.attention_parallel)
    }

    /// The norm before the FFN and the router GEMM, for one DP group. Returns the normed activation.
    pub fn normalize_and_route(&self, prefix: &str, layer: &Qwen3MoeLayer, hidden: Tensor) -> Tensor {
        let normed = op::rms_norm(&format!("{prefix}.post_attn_norm"), hidden, layer.post_attention_norm, None);
        self.route(prefix, layer, normed)
    }

    /// Only the router GEMM (the norm is part of the fused kernel after attention). Returns the activation unchanged.
    pub fn route(&self, prefix: &str, layer: &Qwen3MoeLayer, normed: Tensor) -> Tensor {
        layer.router.forward(&format!("{prefix}.router_gemm"), normed);
        normed
    }

    /// Dispatches to the EP ranks, and each computes its local experts. Returns every rank's expert output.
    pub fn run_experts(&self, layer: &Qwen3MoeLayer, routed: &[Tensor]) -> Vec<Tensor> {
        let dispatched = op::moe_p2p_dispatch("moe_dispatch", routed, &self.deployment.exchange);
        dsl::on_batch(EXPERT_RANKS, || {
            dsl::per_rank_with_local_batch(self.deployment.experts.rank_count(), |rank| {
                layer.experts[rank as usize].forward("moe_expert_compute", dispatched[rank as usize])
            })
        })
    }

    /// Local reduce, then every EP rank's partial output goes back to the DP groups. Returns each DP group's own rows.
    pub fn combine_point_to_point(&self, expert_outputs: &[Tensor]) -> Vec<Tensor> {
        let reduced = self.each_dp_group(|_| self.hidden_row_placeholder("moe_local_reduce", expert_outputs));
        dsl::omitted_launch("moe_residual_add", &reduced, RESIDUAL_NOT_ADDED);
        op::moe_p2p_combine("moe_combine", &reduced, &self.deployment.exchange, self.deployment.attention_dp_groups)
    }

    /// Combine for vLLM without DP: every EP rank sums its weighted outputs into a partial sum, then the EP group all-reduces them.
    /// All-reduce, residual and the next norm are one fused kernel, split above its row limit.
    pub fn finalize_and_all_reduce(&self, layer: &Qwen3MoeLayer, expert_outputs: &[Tensor], residual: Tensor, next_norm: Tensor) -> NormedHidden {
        let partials = dsl::on_batch(EXPERT_RANKS, || {
            dsl::per_rank_with_local_batch(self.deployment.experts.rank_count(), |rank| {
                layer.experts[rank as usize].finalize("moe_finalize", expert_outputs[rank as usize])
            })
        });
        let group = CommunicationGroup { rank_count: self.deployment.experts.rank_count(), fabric: self.deployment.exchange.config.intra_fabric };
        let names = AllReduceNormNames { all_reduce: "moe_combine_allreduce", fused: Some("moe_combine_allreduce_residual_norm") };
        let (residual, normed) = op::all_reduce_then_norm(&names, dsl::own_rank("moe_ranks", partials), residual, next_norm, group, FusedAllReduceLimit::VllmMessageSize,
            |summed| op::rms_norm("moe_combine_fallback_norm", summed, next_norm, None));
        NormedHidden { residual, normed }
    }

    pub fn final_norm_and_lm_head(&self, hidden: Tensor, logit_rows: RowCountSource) -> Tensor {
        self.lm_head(op::rms_norm("final_norm", hidden, self.final_norm, None), logit_rows)
    }

    pub fn lm_head(&self, normed: Tensor, logit_rows: RowCountSource) -> Tensor {
        self.lm_head.forward("lm_head", dsl::view_with_rows(normed, logit_rows, "logit_rows"))
    }
}
