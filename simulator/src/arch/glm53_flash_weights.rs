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

use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::{Glm53FlashModelCfg, Glm53FlashQuant};
use crate::arch::weight_layout::{
    AttentionDesc, IndexerDesc, LayerWeights, ModelWeights, WeightComponent, WeightFormat,
    WeightLayout, WeightPlacement, WeightRole, WeightTensor,
};

/// How one Flash deployment spreads the weights over the GPUs a component
/// spans (a replica, or one pipeline stage).
#[derive(Clone, Debug)]
pub struct Glm53FlashWeightPlacement {
    /// GPUs one replica spans.
    pub gpus: u32,
    /// Pipeline stage of each decoder layer; empty without pipeline
    /// parallelism. Stages are one GPU each.
    pub layer_stages: Vec<u32>,
    /// Ranks the DSA attention heads are cut over.
    pub dsa_tp: u32,
    /// Ranks the KDA heads are cut over.
    pub kda_tp: u32,
    /// Ranks the dense FFN and the shared expert are cut over.
    pub mlp_tp: u32,
    /// Ranks the routed experts are split over by expert (EP).
    pub expert_ep: u32,
    /// Ranks each routed expert is sliced over (MoE TP without EP).
    pub expert_tp: u32,
    /// Ranks the vocabulary of the embedding and LM head is cut over.
    pub vocab_tp: u32,
    /// The KDA recurrent state's element type.
    pub kda_state_dtype: &'static str,
}

impl Glm53FlashWeightPlacement {
    /// vLLM TP: attention, FFN and vocabulary cut over `tp` ranks; experts
    /// split by EP when `expert_parallel`, else sliced.
    pub fn tensor_parallel(tp: u32, expert_parallel: bool) -> Self {
        Self {
            gpus: tp,
            layer_stages: Vec::new(),
            dsa_tp: tp,
            kda_tp: tp,
            mlp_tp: tp,
            expert_ep: if expert_parallel { tp } else { 1 },
            expert_tp: if expert_parallel { 1 } else { tp },
            vocab_tp: tp,
            kda_state_dtype: "fp32",
        }
    }

    /// vLLM DP attention + EP: every rank keeps the whole dense model and
    /// `1 / dp` of the experts; KDA heads cut over groups of `kda_tp` ranks.
    pub fn data_parallel(dp: u32, kda_tp: u32) -> Self {
        Self {
            gpus: dp,
            layer_stages: Vec::new(),
            dsa_tp: 1,
            kda_tp,
            mlp_tp: 1,
            expert_ep: dp,
            expert_tp: 1,
            vocab_tp: 1,
            kda_state_dtype: "fp32",
        }
    }

    /// vLLM PP: one GPU per stage, each holding its layers whole; the
    /// embedding on the first stage, final norm and LM head on the last.
    pub fn pipeline(layer_stages: Vec<u32>) -> Self {
        let stages = layer_stages.iter().max().map_or(1, |s| s + 1);
        Self {
            gpus: stages,
            layer_stages,
            dsa_tp: 1,
            kda_tp: 1,
            mlp_tp: 1,
            expert_ep: 1,
            expert_tp: 1,
            vocab_tp: 1,
            kda_state_dtype: "fp32",
        }
    }

    fn stages(&self) -> u32 {
        self.layer_stages.iter().max().map_or(1, |s| s + 1)
    }

    /// GPUs one component spans: a stage's.
    fn span(&self) -> u32 {
        self.gpus / self.stages()
    }

    fn cut(&self, shards: u32) -> WeightPlacement {
        WeightPlacement::split(shards, self.span() / shards)
    }

    fn whole(&self) -> WeightPlacement {
        WeightPlacement::replicated(self.span())
    }
}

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

/// A SwiGLU MLP of width `inter`: fused gate/up and down.
pub(super) fn swiglu(hidden: u64, inter: u64, format: WeightFormat) -> Vec<WeightTensor> {
    vec![
        WeightTensor::matrix("gate_up_proj", 2 * inter, hidden, format),
        WeightTensor::matrix("down_proj", hidden, inter, format),
    ]
}

/// A DFlash2 draft's own weights (`DFlash2DraftModel`), one copy per rank of
/// `ranks` (one TP1 draft per attention DP rank). The draft embeds through and
/// scores with the target's embedding and LM head, so it lists them in
/// `shares_target` rather than keeping its own. Per layer: a Qwen3 sliding-
/// window attention and SwiGLU MLP, each wrapped by a grouped dynamic
/// convolution (a `hidden -> 2·taps·hidden/group` coefficient projection and a
/// learned `[2, taps, hidden]` base); outside them the `fc` fusion of the
/// target's hidden states, its norm, the final norm, and the candidate
/// selector's projection and two `[vocab, rank]` codebooks, read by row.
/// BF16, the checkpoint's dtype.
pub fn dflash2_draft_weights(
    checkpoint: &crate::worklet::dflash2_checkpoint::Dflash2Checkpoint,
    ranks: u32,
    kv_dtype: &str,
) -> ModelWeights {
    use crate::arch::weight_layout::{gqa_attention, ModelRole};
    let f = WeightFormat::Bf16;
    let h = u64::from(checkpoint.hidden_dim);
    let d = u64::from(checkpoint.head_dim);
    let taps = u64::from(checkpoint.conv_taps);
    let conv_n = 2 * taps * (h / u64::from(checkpoint.conv_group_size));
    let everywhere = WeightPlacement::replicated(ranks);
    let attention = AttentionDesc {
        kind: "swa",
        q_heads: checkpoint.num_qo_heads,
        kv_heads: checkpoint.num_kv_heads,
        qk_head_dim: checkpoint.head_dim,
        v_head_dim: checkpoint.head_dim,
        window: Some(checkpoint.sliding_window),
        kv_dtype: kv_dtype.to_string(),
        extra: [(
            "causal",
            "false: block-parallel inside the window".to_string(),
        )]
        .into_iter()
        .collect(),
        ..Default::default()
    };
    let layers = (0..checkpoint.num_draft_layers)
        .map(|index| LayerWeights {
            index,
            kind: "swa+dense_mlp".to_string(),
            attention: attention.clone(),
            components: [
                gqa_attention(
                    h,
                    u64::from(checkpoint.num_qo_heads),
                    u64::from(checkpoint.num_kv_heads),
                    d,
                    f,
                    1,
                    ranks,
                ),
                vec![
                    WeightComponent::new(
                        WeightRole::Attention,
                        vec![
                            WeightTensor::matrix("attention_conv.kernel_projection", conv_n, h, f),
                            WeightTensor::vector("attention_conv.base", 2 * taps * h, f),
                        ],
                    )
                    .placed(everywhere),
                    WeightComponent::new(
                        WeightRole::DenseMlp,
                        [
                            swiglu(h, u64::from(checkpoint.intermediate_dim), f),
                            vec![
                                WeightTensor::matrix("mlp_conv.kernel_projection", conv_n, h, f),
                                WeightTensor::vector("mlp_conv.base", 2 * taps * h, f),
                            ],
                        ]
                        .concat(),
                    )
                    .placed(everywhere),
                    WeightComponent::new(
                        WeightRole::Norms,
                        vec![
                            WeightTensor::vector("input_layernorm", h, f),
                            WeightTensor::vector("post_attention_layernorm", h, f),
                            WeightTensor::vector("q_norm", d, f),
                            WeightTensor::vector("k_norm", d, f),
                        ],
                    )
                    .placed(everywhere),
                ],
            ]
            .concat(),
        })
        .collect();
    let vocab = u64::from(checkpoint.vocab_size);
    let rank = u64::from(checkpoint.selector_rank);
    let outside = vec![
        WeightComponent::new(
            WeightRole::Other,
            vec![
                WeightTensor::matrix("fc", h, u64::from(checkpoint.num_aux_layers) * h, f),
                WeightTensor::matrix("candidate_selector.hidden_projection", rank, h, f),
            ],
        )
        .placed(everywhere),
        WeightComponent::new(
            WeightRole::Norms,
            vec![
                WeightTensor::vector("hidden_norm", h, f),
                WeightTensor::vector("norm", h, f),
            ],
        )
        .placed(everywhere),
        WeightComponent::new(
            WeightRole::Other,
            vec![
                WeightTensor::matrix("candidate_selector.predecessor_codebook", vocab, rank, f),
                WeightTensor::matrix("candidate_selector.successor_codebook", vocab, rank, f),
            ],
        )
        .lookup()
        .placed(everywhere),
    ];
    ModelWeights {
        role: ModelRole::Draft,
        layers,
        outside,
        shares_target: vec![WeightRole::Embedding, WeightRole::LmHead],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn cfg(file: &str) -> Glm53FlashModelCfg {
        Glm53FlashModelCfg::from_json(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("model/config")
                .join(file),
        )
        .unwrap()
    }

    fn report(layout: &WeightLayout) -> serde_json::Value {
        layout.check_placement().unwrap();
        serde_json::to_value(layout.report()).unwrap()
    }

    #[test]
    fn every_placement_holds_the_same_model() {
        let model = cfg("glm53_flash.json");
        let mut stages = vec![0; 12];
        stages.extend([1; 11].iter().chain(&[2; 11]).chain(&[3; 11]));
        for placement in [
            Glm53FlashWeightPlacement::tensor_parallel(4, true),
            Glm53FlashWeightPlacement::tensor_parallel(4, false),
            Glm53FlashWeightPlacement::data_parallel(8, 2),
            Glm53FlashWeightPlacement::pipeline(stages.clone()),
        ] {
            let summary = &report(&model.weight_layout(&placement))["models"][0]["summary"];
            // model.work's count of the same checkpoint (MTP layer excluded).
            assert_eq!(summary["params"], 313_326_811_966u64, "{placement:?}");
            assert_eq!(summary["active_params_per_token"], 17_376_721_726u64);
        }
    }

    #[test]
    fn expert_tp_slices_each_expert_and_ep_splits_the_bank() {
        let model = cfg("glm53_flash.json");
        let bank = |placement| {
            report(&model.weight_layout(&placement))["models"][0]["decode_reads"]["expert_banks"][0]
                .clone()
        };
        let ep = bank(Glm53FlashWeightPlacement::tensor_parallel(4, true));
        let tp = bank(Glm53FlashWeightPlacement::tensor_parallel(4, false));
        assert_eq!(
            (ep["experts_per_gpu"].clone(), tp["experts_per_gpu"].clone()),
            (72.into(), 288.into())
        );
        let ratio = ep["bytes_per_expert_per_gpu"].as_f64().unwrap()
            / tp["bytes_per_expert_per_gpu"].as_f64().unwrap();
        assert_eq!(ratio, 4.0);
        assert_eq!(ep["layers"], 42);
    }

    #[test]
    fn layers_name_their_mechanism_and_the_dense_prefix() {
        let model = cfg("glm53_flash_nvfp4.json");
        let report = report(&model.weight_layout(&Glm53FlashWeightPlacement::data_parallel(8, 1)));
        let layers = &report["models"][0]["layers"];
        assert_eq!(report["models"][0]["summary"]["majority_kind"], "kda+moe");
        assert_eq!(layers[0]["kind"], "kda+dense_mlp");
        assert_eq!(layers[3]["kind"], "dsa+moe");
        assert_eq!(layers[3]["attention"]["indexer"]["top_k"], 2048);
        assert_eq!(
            layers[3]["differs_from_majority"][0],
            "attention dsa (majority kda)"
        );
        assert_eq!(layers[4]["differs_from_majority"], serde_json::json!([]));
    }

    #[test]
    fn the_dflash2_draft_shares_the_targets_vocabulary_tables() {
        let model = cfg("glm53_flash_nvfp4.json");
        let draft = dflash2_draft_weights(
            &crate::worklet::dflash2_checkpoint::GLM53_FLASH_DFLASH2,
            8,
            "fp8_e4m3",
        );
        let layout = model
            .weight_layout(&Glm53FlashWeightPlacement::data_parallel(8, 1))
            .with_draft(draft);
        let report = report(&layout);
        let draft = &report["models"][1];
        assert_eq!(
            draft["shares_target"],
            serde_json::json!(["embedding", "lm_head"])
        );
        assert_eq!(draft["summary"]["layers"], 5);
        assert!(draft["by_role"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row["role"] != "embedding" && row["role"] != "lm_head"));
    }
}
