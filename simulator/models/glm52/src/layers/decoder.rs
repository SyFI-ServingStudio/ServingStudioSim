//! One decoder layer and what flows between layers.

use engine::timing::bridge::DType;
use engine::timing::expert_demand::ExpertDemand;
use engine::timing::Dim;
use engine::unison::dsl::{self, Tensor};

use super::attention::{AttentionPath, SparseMlaBlock};
use super::ffn::{routing, ExpertSplit, MoeWeights, SwigluMlp};
use crate::config::Glm52ModelCfg;

pub enum FeedForward {
    Dense(SwigluMlp),
    Moe(MoeWeights),
}

/// One decoder layer: the weights of its two sublayers. Attention's input norm is in the attention block.
pub struct DecoderLayer {
    pub attention: SparseMlaBlock,
    pub post_attention_norm: Tensor,
    pub feed_forward: FeedForward,
}

impl DecoderLayer {
    pub fn norm_weight(layer: usize, model: &Glm52ModelCfg) -> Tensor {
        dsl::parameter(&format!("layers.{layer}.post_attention_norm.weight"), vec![model.hidden_dim.clone()], DType::Bf16)
    }

    /// A body layer: the checkpoint's layer tables decide dense or sparse, and whether it computes top-k or shares an earlier layer's.
    /// Heads and the dense and shared-expert widths are split by path.tensor_parallel_size, the experts over expert_rank_count ranks.
    pub fn body(layer: usize, model: &Glm52ModelCfg, expert_rank_count: u32, demand: &ExpertDemand, path: &AttentionPath) -> Self {
        let dense = model.mlp_layer_types[layer] == "dense";
        DecoderLayer {
            attention: SparseMlaBlock::new(layer, model, model.full_index_layers.contains(&(layer as u32)), path),
            post_attention_norm: Self::norm_weight(layer, model),
            feed_forward: if dense {
                FeedForward::Dense(SwigluMlp::new(layer, "dense_ffn", &model.hidden_dim, model.dense_intermediate_dim.clone() / Dim::param("tp", path.tensor_parallel_size), DType::Bf16))
            } else {
                FeedForward::Moe(MoeWeights::new(layer, model, routing(model, demand), ExpertSplit::ByExpert { rank_count: expert_rank_count }, path.tensor_parallel_size, DType::Nvfp4E2m1, DType::Bf16))
            },
        }
    }
}

/// The residual stream and the latest sublayer output (the next norm's launch adds it to the residual stream).
#[derive(Clone, Copy)]
pub struct Hidden {
    pub sublayer_output: Tensor,
    pub residual: Tensor,
}
