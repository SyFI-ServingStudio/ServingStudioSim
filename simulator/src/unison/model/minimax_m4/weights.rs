//! MiniMax-M4's weights ([`WeightLayout`]) for the `minimax_m4_*` archs, and
//! its DSpark draft's, from the configs the archs build from.
//!
//! 68 MSA2 layers (one shared K/V vector per token, V a slice of K, plus a
//! block indexer), a dense SwiGLU in the first `first_k_dense_replace` layers
//! and a routed + shared MoE after. Precision is the released one the archs
//! price: every projection (attention, indexer, dense FFN, shared expert)
//! MXFP8, routed experts NVFP4, router, norms, embedding and LM head BF16, the
//! router bias FP32. The Q/K norm scales and the index pooling query follow
//! `model/work/attention/msa2.py` (one scale vector shared by the heads: an
//! assumption, no checkpoint is public).
//!
//! Placement: attention heads, dense FFN and vocabulary cut over the `tp` ranks
//! of each DP group; the shared K vector, the indexer, the router, the shared
//! expert and the norms whole on every rank; routed experts split over the EP
//! group (every GPU of the replica, or of one pipeline stage).

use crate::contract::kv_layout::ModelRole;
use crate::contract::weight_layout::{
    gqa_attention, AttentionDesc, IndexerDesc, LayerWeights, ModelWeights, WeightComponent,
    WeightFormat, WeightLayout, WeightPlacement, WeightRole, WeightTensor,
};
use crate::timing::bridge::DType;
use crate::unison::model::dspark_draft::DsparkConfig;
use crate::unison::model::minimax_m4::config::MinimaxM4ModelCfg;

/// The two matrices of a SwiGLU block, gate and up stored as one.
fn swiglu(hidden: u64, inter: u64, format: WeightFormat) -> Vec<WeightTensor> {
    vec![
        WeightTensor::matrix("gate_up_proj", 2 * inter, hidden, format),
        WeightTensor::matrix("down_proj", hidden, inter, format),
    ]
}

/// How one M4 deployment spreads the target's weights.
#[derive(Clone, Debug)]
pub struct MinimaxM4WeightPlacement {
    /// Attention TP ranks of one DP group.
    pub tp: u32,
    /// Attention DP groups of the replica, or of one pipeline stage.
    pub dp: u32,
    /// Pipeline stage of each decoder layer; empty without pipeline
    /// parallelism.
    pub layer_stages: Vec<u32>,
    /// Redundant (EPLB) expert slots over one EP group.
    pub redundant_experts: u32,
}

impl MinimaxM4WeightPlacement {
    pub fn tp_dp(tp: u32, dp: u32) -> Self {
        Self {
            tp,
            dp,
            layer_stages: Vec::new(),
            redundant_experts: 0,
        }
    }

    /// Stages of `dp` GPUs, each a DP-attention + EP group.
    pub fn pipeline(layer_stages: Vec<u32>, dp: u32) -> Self {
        Self {
            layer_stages,
            ..Self::tp_dp(1, dp)
        }
    }

    pub fn redundant(mut self, experts: u32) -> Self {
        self.redundant_experts = experts;
        self
    }

    fn stages(&self) -> u32 {
        self.layer_stages.iter().max().map_or(1, |s| s + 1)
    }

    /// Cut over each group's TP ranks.
    fn cut(&self) -> WeightPlacement {
        WeightPlacement::split(self.tp, self.dp)
    }

    fn whole(&self) -> WeightPlacement {
        WeightPlacement::replicated(self.tp * self.dp)
    }
}

impl MinimaxM4ModelCfg {
    /// The target's weights under `placement`.
    pub fn weight_layout(&self, placement: &MinimaxM4WeightPlacement) -> WeightLayout {
        let bf16 = WeightFormat::Bf16;
        let p = placement;
        let h = u64::from(self.hidden_size);
        let layers = (0..self.num_hidden_layers)
            .map(|index| {
                let mut components = self.attention_components(p);
                let kind = if index < self.num_dense_layers() {
                    components.push(
                        WeightComponent::new(
                            WeightRole::DenseMlp,
                            swiglu(h, u64::from(self.intermediate_size), WeightFormat::Mxfp8),
                        )
                        .placed(p.cut()),
                    );
                    "msa2+dense_mlp"
                } else {
                    components.extend(self.moe_components(p));
                    "msa2+moe"
                };
                let layer = LayerWeights {
                    index,
                    kind: kind.to_string(),
                    attention: self.attention_desc(),
                    components,
                };
                match p.layer_stages.get(index as usize) {
                    Some(&stage) => layer.on_stage(stage),
                    None => layer,
                }
            })
            .collect();
        let vocab = u64::from(self.vocab_size);
        let table = |name| vec![WeightTensor::matrix(name, vocab, h, bf16)];
        let embedding = WeightComponent::new(WeightRole::Embedding, table("embed_tokens"))
            .lookup()
            .placed(p.cut());
        let mut norm = WeightComponent::new(
            WeightRole::Norms,
            vec![WeightTensor::vector("norm", h, bf16)],
        )
        .placed(p.whole());
        let mut lm_head =
            WeightComponent::new(WeightRole::LmHead, table("lm_head")).placed(p.cut());
        norm.stage = p.stages() - 1;
        lm_head.stage = p.stages() - 1;
        WeightLayout::new(
            p.tp * p.dp * p.stages(),
            ModelWeights::target(layers, vec![embedding, norm, lm_head]),
        )
        .with_stages(p.stages())
    }

    fn attention_desc(&self) -> AttentionDesc {
        AttentionDesc {
            kind: "msa2",
            q_heads: self.num_attention_heads,
            kv_heads: self.num_key_value_heads,
            qk_head_dim: self.head_dim,
            v_head_dim: self.v_head_dim,
            qk_nope_head_dim: Some(self.head_dim - self.qk_rope_head_dim),
            qk_rope_head_dim: Some(self.qk_rope_head_dim),
            sparse_top_k: Some(self.sparse_topk_blocks * self.sparse_block_size),
            indexer: Some(IndexerDesc {
                heads: self.index_n_heads,
                head_dim: self.index_head_dim,
                top_k: self.sparse_topk_blocks,
                pool: Some(self.index_compress_ratio),
            }),
            kv_dtype: "fp8_e4m3".to_string(),
            extra: [
                (
                    "cached",
                    "one shared vector per token; V is its nope slice".to_string(),
                ),
                (
                    "selection",
                    format!(
                        "top {} blocks of {} tokens",
                        self.sparse_topk_blocks, self.sparse_block_size
                    ),
                ),
                ("index_dtype", "nvfp4".to_string()),
            ]
            .into_iter()
            .collect(),
            ..Default::default()
        }
    }

    fn attention_components(&self, p: &MinimaxM4WeightPlacement) -> Vec<WeightComponent> {
        let (bf16, mxfp8) = (WeightFormat::Bf16, WeightFormat::Mxfp8);
        let h = u64::from(self.hidden_size);
        let heads = u64::from(self.num_attention_heads);
        let d = u64::from(self.head_dim);
        let e = u64::from(self.index_head_dim);
        vec![
            WeightComponent::new(
                WeightRole::Attention,
                vec![
                    WeightTensor::matrix("q_proj", heads * d, h, mxfp8),
                    WeightTensor::matrix("o_proj", h, heads * u64::from(self.v_head_dim), mxfp8),
                ],
            )
            .placed(p.cut()),
            WeightComponent::new(
                WeightRole::Attention,
                vec![WeightTensor::matrix("kv_proj", d, h, mxfp8)],
            )
            .placed(p.whole()),
            WeightComponent::new(
                WeightRole::Indexer,
                vec![
                    WeightTensor::matrix(
                        "index_q_proj",
                        u64::from(self.index_n_heads) * e,
                        h,
                        mxfp8,
                    ),
                    WeightTensor::matrix("index_k_proj", e, h, mxfp8),
                    WeightTensor::vector("index_pool_query", e, bf16),
                ],
            )
            .placed(p.whole()),
            WeightComponent::new(
                WeightRole::Norms,
                vec![
                    WeightTensor::vector("input_layernorm", h, bf16),
                    WeightTensor::vector("post_attention_layernorm", h, bf16),
                    WeightTensor::vector("q_norm", d, bf16),
                    WeightTensor::vector("k_norm", d, bf16),
                    WeightTensor::vector("index_q_norm", e, bf16),
                    WeightTensor::vector("index_k_norm", e, bf16),
                ],
            )
            .placed(p.whole()),
        ]
    }

    fn moe_components(&self, p: &MinimaxM4WeightPlacement) -> Vec<WeightComponent> {
        let h = u64::from(self.hidden_size);
        let inter = u64::from(self.moe_intermediate_size);
        let experts = u64::from(self.n_routed_experts);
        vec![
            WeightComponent::experts(
                WeightRole::RoutedExperts,
                experts,
                u64::from(self.num_experts_per_tok),
                swiglu(h, inter, WeightFormat::Nvfp4),
            )
            .with_redundant(u64::from(p.redundant_experts))
            .placed(WeightPlacement::sharded(p.tp * p.dp)),
            WeightComponent::new(
                WeightRole::SharedExperts,
                swiglu(
                    h,
                    inter * u64::from(self.n_shared_experts),
                    WeightFormat::Mxfp8,
                ),
            )
            .placed(p.whole()),
            WeightComponent::new(
                WeightRole::Router,
                vec![
                    WeightTensor::matrix("gate", experts, h, WeightFormat::Bf16),
                    WeightTensor::vector("bias", experts, WeightFormat::Fp32),
                ],
            )
            .placed(p.whole()),
        ]
    }
}

/// A dense-GQA DSpark draft's own weights over `dp` groups of `tp` ranks. It
/// reads the target's embedding and LM head. Heads and FFN are cut over TP, KV
/// heads fewer than the TP ranks repeated; `fc` and the Markov head are whole
/// on every rank (vLLM's `ParallelLMHead(disable_tp=True)`, as
/// `DsparkMarkovStepOp` prices it). The context pass projects its K/V with the
/// layers' own K/V weights, so they are counted once and read twice a step.
pub fn dspark_draft_weights(draft: &DsparkConfig, tp: u32, dp: u32) -> ModelWeights {
    let bf16 = WeightFormat::Bf16;
    let layer_format = match draft.layer_dtype {
        DType::Mxfp8E4m3 => WeightFormat::Mxfp8,
        other => WeightFormat::of_master(other),
    };
    let h = u64::from(draft.hidden_size);
    let d = u64::from(draft.head_dim);
    let everywhere = WeightPlacement::replicated(tp * dp);
    let attention = AttentionDesc {
        kind: "swa",
        q_heads: draft.num_attention_heads,
        kv_heads: draft.num_key_value_heads,
        qk_head_dim: draft.head_dim,
        v_head_dim: draft.head_dim,
        window: Some(draft.sliding_window),
        kv_dtype: "bf16".to_string(),
        extra: [(
            "causal",
            "false: block-parallel inside the window".to_string(),
        )]
        .into_iter()
        .collect(),
        ..Default::default()
    };
    let layers = (0..draft.num_hidden_layers)
        .map(|index| {
            let mut components = gqa_attention(
                h,
                u64::from(draft.num_attention_heads),
                u64::from(draft.num_key_value_heads),
                d,
                layer_format,
                tp,
                dp,
            );
            components.push(
                WeightComponent::new(
                    WeightRole::DenseMlp,
                    swiglu(h, u64::from(draft.intermediate_size), layer_format),
                )
                .placed(WeightPlacement::split(tp, dp)),
            );
            components.push(
                WeightComponent::new(
                    WeightRole::Norms,
                    vec![
                        WeightTensor::vector("input_layernorm", h, bf16),
                        WeightTensor::vector("post_attention_layernorm", h, bf16),
                        WeightTensor::vector("q_norm", d, bf16),
                        WeightTensor::vector("k_norm", d, bf16),
                    ],
                )
                .placed(everywhere),
            );
            LayerWeights {
                index,
                kind: "swa+dense_mlp".to_string(),
                attention: attention.clone(),
                components,
            }
        })
        .collect();
    let (vocab, rank) = (u64::from(draft.vocab_size), u64::from(draft.markov_rank));
    let outside = vec![
        WeightComponent::new(
            WeightRole::Other,
            vec![
                WeightTensor::matrix("fc", h, u64::from(draft.num_aux_layers) * h, bf16),
                WeightTensor::matrix("markov_w2", vocab, rank, bf16),
            ],
        )
        .placed(everywhere),
        WeightComponent::new(
            WeightRole::Other,
            vec![WeightTensor::matrix("markov_w1", vocab, rank, bf16)],
        )
        .lookup()
        .placed(everywhere),
        WeightComponent::new(
            WeightRole::Norms,
            vec![
                WeightTensor::vector("hidden_norm", h, bf16),
                WeightTensor::vector("norm", h, bf16),
            ],
        )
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
    use crate::arch::minimax_m4_ep_moe_dspark::tests::{load_draft, load_target};
    use crate::unison::model::minimax_m4::weights::*;

    fn report(layout: &WeightLayout) -> serde_json::Value {
        layout.check_placement().unwrap();
        serde_json::to_value(layout.report()).unwrap()
    }

    fn per_gpu(report: &serde_json::Value, model: usize) -> Vec<f64> {
        report["models"][model]["summary"]["per_gpu_bytes_by_stage"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    }

    #[test]
    fn every_placement_holds_the_same_model() {
        let model = load_target();
        let stages = (0..68).map(|i| i / 34).collect();
        for placement in [
            MinimaxM4WeightPlacement::tp_dp(8, 1),
            MinimaxM4WeightPlacement::tp_dp(1, 8),
            MinimaxM4WeightPlacement::tp_dp(2, 4).redundant(8),
            MinimaxM4WeightPlacement::pipeline(stages, 4),
        ] {
            let report = report(&model.weight_layout(&placement));
            assert_eq!(report["gpus_per_replica"], 8);
            let summary = &report["models"][0]["summary"];
            // model.work's count of the same config.
            assert_eq!(summary["params"], 2_746_819_037_696u64, "{placement:?}");
            assert_eq!(summary["active_params_per_token"], 69_175_364_096u64);
        }
    }

    /// The per-GPU bytes agree with the arch's own resident-weight formula,
    /// which leaves out the norms, biases and NVFP4 input scales.
    #[test]
    fn per_gpu_bytes_match_the_resident_weight_formula() {
        let model = load_target();
        for (tp, dp, redundant) in [(8, 1, 0), (1, 8, 0), (1, 8, 8), (1, 64, 64), (2, 4, 0)] {
            let placement = MinimaxM4WeightPlacement::tp_dp(tp, dp).redundant(redundant);
            let layout = per_gpu(&report(&model.weight_layout(&placement)), 0)[0];
            let formula = model.per_gpu_weight_bytes(tp, tp * dp, redundant) as f64;
            assert!(
                layout >= formula && (layout - formula) / formula < 1e-4,
                "tp {tp} dp {dp} r {redundant}: layout {layout}, formula {formula}"
            );
        }
    }

    #[test]
    fn redundant_slots_add_to_each_gpu_but_not_to_the_model() {
        let model = load_target();
        let at =
            |r| report(&model.weight_layout(&MinimaxM4WeightPlacement::tp_dp(1, 8).redundant(r)));
        let (base, eplb) = (at(0), at(8));
        assert_eq!(
            base["models"][0]["summary"]["bytes"],
            eplb["models"][0]["summary"]["bytes"]
        );
        let bank =
            |r: &serde_json::Value| r["models"][0]["decode_reads"]["expert_banks"][0].clone();
        assert_eq!(bank(&base)["experts_per_gpu"], 48);
        assert_eq!(bank(&eplb)["experts_per_gpu"], 49);
        assert_eq!(bank(&eplb)["expert_slots"], 392);
        let slot = bank(&base)["bytes_per_expert_per_gpu"].as_f64().unwrap();
        assert_eq!(per_gpu(&eplb, 0)[0] - per_gpu(&base, 0)[0], 64.0 * slot);
    }

    #[test]
    fn a_pipeline_puts_the_ends_on_the_outer_stages() {
        let model = load_target();
        let stages: Vec<u32> = (0..68).map(|i| i / 34).collect();
        let report = report(&model.weight_layout(&MinimaxM4WeightPlacement::pipeline(stages, 4)));
        assert_eq!(report["stages"], 2);
        let outside = report["models"][0]["outside"].as_array().unwrap();
        let stage = |i: usize| outside[i]["stage"].as_u64().unwrap_or(0);
        assert_eq!((stage(0), stage(1), stage(2)), (0, 1, 1));
        assert_eq!(report["models"][0]["layers"][3]["kind"], "msa2+dense_mlp");
        assert_eq!(report["models"][0]["summary"]["majority_kind"], "msa2+moe");
    }

    /// Under TP the draft's one KV head repeats on every rank, and the Markov
    /// head and `fc` stay whole.
    #[test]
    fn the_draft_shares_the_vocabulary_and_repeats_its_kv_head() {
        let draft = dspark_draft_weights(&load_draft(), 8, 1);
        let layout = load_target()
            .weight_layout(&MinimaxM4WeightPlacement::tp_dp(8, 1))
            .with_draft(draft);
        let report = report(&layout);
        let draft = &report["models"][1];
        assert_eq!(
            draft["shares_target"],
            serde_json::json!(["embedding", "lm_head"])
        );
        assert_eq!(draft["layers"].as_array().unwrap().len(), 5);
        let kv = &draft["layers"][0]["components"][1];
        assert_eq!(kv["tensors"][0]["name"], "kv_proj");
        assert_eq!(
            kv["placement"],
            serde_json::json!({"shards": 1, "replicas": 8})
        );
        assert_eq!(draft["outside"][0]["placement"]["shards"], 1);
    }
}
