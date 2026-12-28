//! Qwen3 MoE 的一层和首尾，写成可以单独调用的几段：整迭代程序和 AFD 的逐层程序都由它们拼成。
//!
//! 照搬的建模决策：embedding 和 local_reduce 是按计算 dtype 计字节的 elementwise 占位（fp8 模型每个元素 1 字节）；
//! 不计 rope、残差加法、top-k 选择；路由只有专家的平均分配比例；lm_head 只算每个请求的最后一个 token。

use std::sync::Arc;

use crate::unison::model::qwen3_moe::config::MoeModelCfg;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Extent, Tensor};
use crate::unison::model::gqa_blocks::{paged_kv_cache, GqaAttentionBlock, GqaShape, Linear, QueryKeyValue, RESIDUAL_NOT_ADDED};
use crate::unison::model::grouped_experts::Experts;
use crate::unison::model::qwen3_moe::experts::{ExpertPlacement, EXPERT_RANKS};
use crate::unison::op::{self, AllReduceNormNames, CommunicationGroup, PointToPointExchange};

/// 模型用到的部署事实。
pub struct Deployment {
    /// 一个 DP 组内的 attention TP。
    pub attention_parallel: CommunicationGroup,
    pub attention_dp_groups: u32,
    /// attention 输出求和的消息按哪个 dtype 计字节。
    pub all_reduce_dtype: DType,
    /// EP 的 dispatch / combine。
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
            router: Linear::new(&format!("layers.{layer}.router"), model.num_experts.clone(), model.hidden.clone(), model.compute_dtype()),
            experts: (0..deployment.experts.rank_count()).map(|rank| deployment.experts.experts(&format!("layers.{layer}.experts"), model, rank)).collect(),
        }).collect();
        Qwen3Moe {
            model,
            deployment,
            embedding: dsl::parameter("embedding.weight", vec![model.vocab.clone(), model.hidden.clone()], model.dtype),
            layers,
            final_norm: dsl::parameter("final_norm.weight", vec![model.hidden.clone()], model.dtype),
            lm_head: Linear::new("lm_head", model.vocab.clone(), model.hidden.clone(), model.compute_dtype()),
        }
    }

    /// 第 layer_index 层之后的那次 norm 的权重：下一层的 input_norm，最后一层是 final_norm。
    pub fn norm_after_layer(&self, layer_index: usize) -> Tensor {
        self.layers.get(layer_index + 1).map_or(self.final_norm, |layer| layer.attention.input_norm)
    }

    /// 每个 DP 组在自己的 token 上跑一段，墙钟取最慢的组。
    pub fn each_dp_group<Output>(&self, region: impl FnMut(u32) -> Output) -> Vec<Output> {
        dsl::per_rank_with_local_batch(self.deployment.attention_dp_groups, region)
    }

    /// 每个 token 读、写一行 hidden 的占位 kernel，元素按计算 dtype 计字节。
    fn hidden_row_placeholder(&self, name: &str, reads: &[Tensor]) -> Tensor {
        let row_bytes = self.model.hidden.clone() * Dim::param("bytes", self.model.compute_dtype().size_bytes());
        op::elementwise_with_bytes(name, reads, RowCountSource::Tokens, row_bytes.clone(), row_bytes, self.model.hidden.clone(), self.model.dtype)
    }

    pub fn embed(&self) -> Tensor {
        // token id 不计价，借 Fp32 表示每个 4 字节。
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, false);
        self.hidden_row_placeholder("embedding", &[token_ids, self.embedding])
    }

    /// attention 子层（一个 DP 组），输出已在 TP 组内求和。
    pub fn attention(&self, layer: &Qwen3MoeLayer, hidden: Tensor) -> Tensor {
        let partial = layer.attention.forward("attn_block", hidden);
        let output = self.sum_attention_output("attn_block.tp_allreduce", partial);
        dsl::omitted_launch("attn_residual_add", &[hidden, output], RESIDUAL_NOT_ADDED);
        output
    }

    /// vLLM 的 attention 子层：求和、加残差、FFN 前的 norm 是一个融合 kernel，行数超过它的上限时拆开。
    pub fn attention_with_fused_norm(&self, layer: &Qwen3MoeLayer, hidden: Tensor) -> Tensor {
        let partial = layer.attention.forward("attn_block", hidden);
        let names = AllReduceNormNames { all_reduce: "attn_block.tp_allreduce", fused: Some("attn_block.tp_allreduce_residual_norm") };
        op::all_reduce_then_norm(&names, partial, hidden, layer.post_attention_norm, self.deployment.attention_parallel, None,
            |summed| op::rms_norm("attn_block.tp_allreduce_fallback_norm", summed, layer.post_attention_norm, None)).1
    }

    /// AFD 的 FFN 侧在 attention 之前做的一段：norm 和 QKV 投影。
    pub fn pre_attention(&self, layer: &Qwen3MoeLayer, hidden: Tensor) -> QueryKeyValue {
        layer.attention.normalize_and_project("pre_attn", hidden)
    }

    /// AFD 的 FFN 侧收到 attention 输出后的一段：o_proj 和求和。
    pub fn project_attention_output(&self, layer: &Qwen3MoeLayer, attention: Tensor) -> Tensor {
        let partial = layer.attention.project_output("post_attn", attention);
        self.sum_attention_output("post_attn.tp_allreduce", partial)
    }

    fn sum_attention_output(&self, name: &str, partial: Tensor) -> Tensor {
        op::all_reduce_counted_as(name, partial, self.deployment.all_reduce_dtype, self.deployment.attention_parallel)
    }

    /// FFN 前的 norm 和路由 gemm（一个 DP 组）。返回 norm 后的激活。
    pub fn normalize_and_route(&self, prefix: &str, layer: &Qwen3MoeLayer, hidden: Tensor) -> Tensor {
        let normed = op::rms_norm(&format!("{prefix}.post_attn_norm"), hidden, layer.post_attention_norm, None);
        self.route(prefix, layer, normed)
    }

    /// 只有路由 gemm（norm 已并入 attention 之后的融合 kernel）。返回原来的激活。
    pub fn route(&self, prefix: &str, layer: &Qwen3MoeLayer, normed: Tensor) -> Tensor {
        layer.router.forward(&format!("{prefix}.router_gemm"), normed);
        normed
    }

    /// dispatch 到各 EP rank，各 rank 算本地专家。返回各 rank 的专家输出。
    pub fn run_experts(&self, layer: &Qwen3MoeLayer, routed: &[Tensor]) -> Vec<Tensor> {
        let dispatched = op::moe_p2p_dispatch("moe_dispatch", routed, &self.deployment.exchange);
        dsl::on_batch(EXPERT_RANKS, || {
            dsl::per_rank_with_local_batch(self.deployment.experts.rank_count(), |rank| {
                layer.experts[rank as usize].forward("moe_expert_compute", dispatched[rank as usize])
            })
        })
    }

    /// 本地归约，再把各 EP rank 的部分输出送回各 DP 组。返回每个 DP 组自己的行。
    pub fn combine_point_to_point(&self, expert_outputs: &[Tensor]) -> Vec<Tensor> {
        let reduced = self.each_dp_group(|_| self.hidden_row_placeholder("moe_local_reduce", expert_outputs));
        dsl::omitted_launch("moe_residual_add", &reduced, RESIDUAL_NOT_ADDED);
        op::moe_p2p_combine("moe_combine", &reduced, &self.deployment.exchange, self.deployment.attention_dp_groups)
    }

    /// vLLM 没有 DP 时的 combine：各 EP rank 加权加回自己的部分和，再在 EP 组内求和；行数在融合 kernel 上限内时，
    /// 求和、加残差、下一层的 norm 是一次发射。这次 norm 之后下一层照样发射自己的 input_norm，超过上限时也不另计 norm
    /// （两处都照搬原 arch）。
    pub fn finalize_and_all_reduce(&self, layer: &Qwen3MoeLayer, expert_outputs: &[Tensor], residual: Tensor, next_input_norm: Tensor) -> Tensor {
        let partials = dsl::on_batch(EXPERT_RANKS, || {
            dsl::per_rank_with_local_batch(self.deployment.experts.rank_count(), |rank| {
                layer.experts[rank as usize].finalize("moe_finalize", expert_outputs[rank as usize])
            })
        });
        let group = CommunicationGroup { rank_count: self.deployment.experts.rank_count(), fabric: self.deployment.exchange.config.intra_fabric };
        let names = AllReduceNormNames { all_reduce: "moe_combine_allreduce", fused: Some("moe_combine_allreduce_residual_norm") };
        op::all_reduce_then_norm(&names, dsl::own_rank("moe_ranks", partials), residual, next_input_norm, group, None, |summed| summed).0
    }

    pub fn final_norm_and_lm_head(&self, hidden: Tensor, logit_rows: RowCountSource) -> Tensor {
        let normed = op::rms_norm("final_norm", hidden, self.final_norm, None);
        self.lm_head.forward("lm_head", dsl::view_with_rows(normed, logit_rows, "logit_rows"))
    }
}
