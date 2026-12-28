//! GLM-5.3-Flash's weights ([`WeightLayout`]) for every Flash arch, from the
//! checkpoint config the arches build from ([`Glm53FlashModelCfg`]).
//!
//! The 45 decoder layers are KDA or DSA attention over a 4-stream mHC
//! residual, with a dense SwiGLU in the first `first_k_dense_replace` layers
//! and a routed + shared MoE after. Precision follows the checkpoint the arches
//! price ([`Glm53FlashQuant`]): attention, indexer, router, mHC, embedding and
//! LM head BF16 in both; dense FFN and routed experts FP8 128x128 blocks or
//! NVFP4; the shared expert FP8 blocks or BF16. The MTP layer (checkpoint
//! layer 45) no arch runs is not counted.
//!
//! Placement follows vLLM's modules on the ranks that run them
//! ([`Glm53FlashWeightPlacement`]): column/row-parallel projections cut over
//! their TP group, replicated linears (MLA `fused_qkv_a`, the indexer, KDA's
//! low-rank gate `f_a` / `g_a`, the router, mHC) whole on every rank.

use crate::contract::weight_layout::{
    AttentionDesc, IndexerDesc, LayerWeights, ModelWeights, WeightComponent, WeightFormat,
    WeightLayout, WeightRole, WeightTensor,
};
use crate::unison::model::glm53_flash_config::{swiglu, Glm53FlashWeightPlacement};
use crate::unison::model::glm53_flash_config::{Glm53FlashModelCfg, Glm53FlashQuant};

impl Glm53FlashModelCfg {
    /// The target's weights under `placement`.
    pub fn weight_layout(&self, placement: &Glm53FlashWeightPlacement) -> WeightLayout {
        let bf16 = WeightFormat::Bf16;
        let (mlp_format, shared_format) = match self.quant {
            Glm53FlashQuant::Fp8Block => (WeightFormat::Fp8Block128, WeightFormat::Fp8Block128),
            Glm53FlashQuant::Nvfp4 => (WeightFormat::Nvfp4, bf16),
        };
        let h = u64::from(self.hidden);
        let p = placement;
        let layers: Vec<LayerWeights> = (0..self.num_layers)
            .map(|index| {
                let (kind_attn, attention, mut components) = if self.is_kda(index) {
                    ("kda", self.kda_desc(p), self.kda_components(p))
                } else {
                    ("dsa", self.dsa_desc(), self.dsa_components(p))
                };
                let kind_ffn = if self.is_dense(index) {
                    components.push(
                        WeightComponent::new(
                            WeightRole::DenseMlp,
                            swiglu(h, u64::from(self.intermediate_size), mlp_format),
                        )
                        .placed(p.cut(p.mlp_tp)),
                    );
                    "dense_mlp"
                } else {
                    components.extend(self.moe_components(p, mlp_format, shared_format));
                    "moe"
                };
                components.push(
                    WeightComponent::new(
                        WeightRole::Norms,
                        vec![
                            WeightTensor::vector("input_layernorm", h, bf16),
                            WeightTensor::vector("post_attention_layernorm", h, bf16),
                        ],
                    )
                    .placed(p.whole()),
                );
                components.push(self.mhc_component(p));
                let layer = LayerWeights {
                    index,
                    kind: format!("{kind_attn}+{kind_ffn}"),
                    attention,
                    components,
                };
                match p.layer_stages.get(index as usize) {
                    Some(&stage) => layer.on_stage(stage),
                    None => layer,
                }
            })
            .collect();
        let vocab = u64::from(self.vocab_size);
        let last = p.stages() - 1;
        let vocab_placement = p.cut(p.vocab_tp);
        let mut embedding = WeightComponent::new(
            WeightRole::Embedding,
            vec![WeightTensor::matrix("embed_tokens", vocab, h, bf16)],
        )
        .lookup()
        .placed(vocab_placement);
        embedding.stage = 0;
        let mut norm = WeightComponent::new(
            WeightRole::Norms,
            vec![WeightTensor::vector("norm", h, bf16)],
        )
        .placed(p.whole());
        norm.stage = last;
        let mut lm_head = WeightComponent::new(
            WeightRole::LmHead,
            vec![WeightTensor::matrix("lm_head", vocab, h, bf16)],
        )
        .placed(vocab_placement);
        lm_head.stage = last;
        WeightLayout::new(
            p.gpus,
            ModelWeights::target(layers, vec![embedding, norm, lm_head]),
        )
        .with_stages(p.stages())
    }

    fn kda_desc(&self, p: &Glm53FlashWeightPlacement) -> AttentionDesc {
        AttentionDesc {
            kind: "kda",
            q_heads: self.kda_num_heads,
            kv_heads: self.kda_num_heads,
            qk_head_dim: self.kda_head_dim,
            v_head_dim: self.kda_head_dim,
            kv_dtype: p.kda_state_dtype.to_string(),
            extra: [
                (
                    "state",
                    "per request, one head_dim x head_dim matrix per head".to_string(),
                ),
                ("short_conv_kernel", self.short_conv_kernel_size.to_string()),
            ]
            .into_iter()
            .collect(),
            ..Default::default()
        }
    }

    fn kda_components(&self, p: &Glm53FlashWeightPlacement) -> Vec<WeightComponent> {
        let bf16 = WeightFormat::Bf16;
        let h = u64::from(self.hidden);
        let heads = u64::from(self.kda_num_heads);
        let width = heads * u64::from(self.kda_head_dim);
        let rank = u64::from(self.kda_head_dim);
        let conv = u64::from(self.short_conv_kernel_size);
        vec![
            WeightComponent::new(
                WeightRole::Attention,
                vec![
                    WeightTensor::matrix("q_proj", width, h, bf16),
                    WeightTensor::matrix("k_proj", width, h, bf16),
                    WeightTensor::matrix("v_proj", width, h, bf16),
                    WeightTensor::matrix("b_proj", heads, h, bf16),
                    WeightTensor::matrix("f_b_proj", width, rank, bf16),
                    WeightTensor::matrix("g_b_proj", width, rank, bf16),
                    WeightTensor::matrix("q_conv1d", width, conv, bf16),
                    WeightTensor::matrix("k_conv1d", width, conv, bf16),
                    WeightTensor::matrix("v_conv1d", width, conv, bf16),
                    WeightTensor::matrix("o_proj", h, width, bf16),
                    WeightTensor::vector("A_log", heads, WeightFormat::Fp32),
                    WeightTensor::vector("dt_bias", width, WeightFormat::Fp32),
                ],
            )
            .placed(p.cut(p.kda_tp)),
            // The low-rank gate inputs are replicated linears in vLLM.
            WeightComponent::new(
                WeightRole::Attention,
                vec![
                    WeightTensor::matrix("f_a_proj", rank, h, bf16),
                    WeightTensor::matrix("g_a_proj", rank, h, bf16),
                ],
            )
            .placed(p.whole()),
            WeightComponent::new(
                WeightRole::Norms,
                vec![WeightTensor::vector("o_norm", rank, bf16)],
            )
            .placed(p.whole()),
        ]
    }

    fn dsa_desc(&self) -> AttentionDesc {
        AttentionDesc {
            kind: "dsa",
            q_heads: self.num_attention_heads,
            kv_heads: 1,
            qk_head_dim: self.qk_nope_head_dim,
            v_head_dim: self.v_head_dim,
            qk_nope_head_dim: Some(self.qk_nope_head_dim),
            qk_rope_head_dim: Some(0),
            q_lora_rank: Some(self.q_lora_rank),
            kv_lora_rank: Some(self.kv_lora_rank),
            sparse_top_k: Some(self.index_topk),
            indexer: Some(IndexerDesc {
                heads: self.index_n_heads,
                head_dim: self.index_head_dim,
                top_k: self.index_topk,
                pool: Some(self.index_kpool),
            }),
            kv_dtype: "fp8_e4m3".to_string(),
            ..Default::default()
        }
    }

    fn dsa_components(&self, p: &Glm53FlashWeightPlacement) -> Vec<WeightComponent> {
        let bf16 = WeightFormat::Bf16;
        let h = u64::from(self.hidden);
        let heads = u64::from(self.num_attention_heads);
        let (q_lora, kv_lora) = (u64::from(self.q_lora_rank), u64::from(self.kv_lora_rank));
        let (nope, v) = (u64::from(self.qk_nope_head_dim), u64::from(self.v_head_dim));
        let (index_heads, index_dim) = (
            u64::from(self.index_n_heads),
            u64::from(self.index_head_dim),
        );
        vec![
            // `fused_qkv_a_proj` is a replicated linear.
            WeightComponent::new(
                WeightRole::Attention,
                vec![
                    WeightTensor::matrix("q_a_proj", q_lora, h, bf16),
                    WeightTensor::matrix("kv_a_proj_with_mqa", kv_lora, h, bf16),
                ],
            )
            .placed(p.whole()),
            WeightComponent::new(
                WeightRole::Attention,
                vec![
                    WeightTensor::matrix("q_b_proj", heads * nope, q_lora, bf16),
                    WeightTensor::matrix("kv_b_proj", heads * (nope + v), kv_lora, bf16),
                    WeightTensor::matrix("o_proj", h, heads * v, bf16),
                ],
            )
            .placed(p.cut(p.dsa_tp)),
            WeightComponent::new(
                WeightRole::Indexer,
                vec![
                    WeightTensor::matrix("wq_b", index_heads * index_dim, q_lora, bf16),
                    WeightTensor::matrix("wk", index_dim, h, bf16),
                    WeightTensor::matrix("weights_proj", index_heads, h, bf16),
                    WeightTensor::matrix("index_kpool_compress_gate", index_dim, h, bf16),
                    WeightTensor::vector(
                        "kpool_ape",
                        u64::from(self.index_kpool) * index_dim,
                        bf16,
                    ),
                ],
            )
            .placed(p.whole()),
            WeightComponent::new(
                WeightRole::Norms,
                vec![
                    WeightTensor::vector("q_a_layernorm", q_lora, bf16),
                    WeightTensor::vector("kv_a_layernorm", kv_lora, bf16),
                    // The indexer's k_norm is a LayerNorm: weight and bias.
                    WeightTensor::vector("indexer.k_norm", 2 * index_dim, bf16),
                ],
            )
            .placed(p.whole()),
        ]
    }

    fn moe_components(
        &self,
        p: &Glm53FlashWeightPlacement,
        routed: WeightFormat,
        shared: WeightFormat,
    ) -> Vec<WeightComponent> {
        let h = u64::from(self.hidden);
        let inter = u64::from(self.moe_intermediate_size);
        let experts = u64::from(self.n_routed_experts);
        vec![
            WeightComponent::experts(
                WeightRole::RoutedExperts,
                experts,
                u64::from(self.num_experts_per_tok),
                swiglu(h, inter, routed),
            )
            .placed(p.cut(p.expert_ep * p.expert_tp))
            .sliced(p.expert_tp),
            WeightComponent::new(
                WeightRole::SharedExperts,
                swiglu(h, inter * u64::from(self.n_shared_experts), shared),
            )
            .placed(p.cut(p.mlp_tp)),
            WeightComponent::new(
                WeightRole::Router,
                vec![
                    WeightTensor::matrix("gate", experts, h, WeightFormat::Bf16),
                    WeightTensor::vector("e_score_correction_bias", experts, WeightFormat::Fp32),
                ],
            )
            .placed(p.whole()),
        ]
    }

    /// The two mHC boundaries of one layer: `hc_{attn,ffn}_fn` maps the
    /// `hc_mult` streams to `(2 + hc_mult) × hc_mult` mixing weights, plus a
    /// base of that width and three scales per boundary.
    fn mhc_component(&self, p: &Glm53FlashWeightPlacement) -> WeightComponent {
        let streams = u64::from(self.hc_mult);
        let mix = (2 + streams) * streams;
        let h = u64::from(self.hidden);
        let f = WeightFormat::Bf16;
        WeightComponent::new(
            WeightRole::ResidualMix,
            vec![
                WeightTensor::matrix("hc_attn_fn", mix, streams * h, f),
                WeightTensor::vector("hc_attn_base", mix, f),
                WeightTensor::vector("hc_attn_scale", 3, f),
                WeightTensor::matrix("hc_ffn_fn", mix, streams * h, f),
                WeightTensor::vector("hc_ffn_base", mix, f),
                WeightTensor::vector("hc_ffn_scale", 3, f),
            ],
        )
        .placed(p.whole())
    }
}
