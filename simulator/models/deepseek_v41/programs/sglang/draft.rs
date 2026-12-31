//! The DSpark draft: a block of tokens per request from one forward, then one Markov step per token; and the draft's KV, which the target
//! writes after each step (`models/deepseek_v4_dspark.py`).

use kernel::bridge::DType;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Extent, Tensor};
use op::{self, GemmOutput, RowGatherTable};

use model_shared::logits_exchange::gather_logits;

use super::layers::{live, Attention, Moe, Pass, Seam, Selection};
use super::{Deployment, Head};
use crate::rules::sglang::{GPUS, PAGE_TOKENS};

pub struct Draft {
    layers: Vec<(Attention, Moe)>,
    norm: Tensor,
    context: ContextWeights,
    markov_embedding: Tensor,
    markov_projection: Tensor,
}

/// Makes the draft layers' KV from the target's hidden states.
struct ContextWeights {
    projection: Tensor,
    norm: Tensor,
    /// The KV projections of all draft layers, stacked (`models/deepseek_v4_dspark.py:841`).
    key_values: Tensor,
    window_norms: Vec<Tensor>,
}

impl Draft {
    pub fn new(deployment: &Deployment) -> Self {
        let dspark = &deployment.dspark;
        let hidden = deployment.hidden();
        let (vocab, rank) = (Dim::param("vocab", deployment.model.vocab_size), Dim::param("markov_rank", dspark.markov_rank));
        let head_dim = Dim::param("head_dim", deployment.model.head_dim);
        let weight = |name: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("draft.{name}.weight"), shape, dtype);
        let layers: Vec<(Attention, Moe)> = (0..dspark.num_draft_layers)
            .map(|stage| {
                let moe = Moe::new(deployment, &format!("draft.layers.{stage}.ffn"), dspark.num_experts, dspark.top_k, &deployment.draft_demand);
                (Attention::draft(deployment, stage), moe)
            })
            .collect();
        let context = ContextWeights {
            projection: weight("main_proj", vec![hidden.clone(), hidden.clone() * dspark.target_layer_ids.len() as u32], DType::Fp8E4m3),
            norm: deployment.norm_weight("draft.main_norm"),
            key_values: weight("stacked_wkv", vec![head_dim * dspark.num_draft_layers, hidden], DType::Fp8E4m3),
            window_norms: layers.iter().map(|(attention, _)| attention.window_norm).collect(),
        };
        Draft {
            layers,
            norm: deployment.norm_weight("draft.norm"),
            context,
            // The embedding is whole on every rank; the projection is split by vocabulary.
            markov_embedding: weight("markov_w1", vec![vocab.clone(), rank.clone()], DType::Bf16),
            markov_projection: weight("markov_w2", vec![vocab / GPUS, rank], DType::Bf16),
        }
    }
}

impl Deployment {
    /// Drafts `draft_tokens` tokens for every request of the graph. Returns the last step's token ids.
    pub fn propose(&self, draft: &Draft, embedding: Tensor, head: &Head) -> Tensor {
        let pass = Pass::Draft;
        let mut entry = self.first_entry(pass, self.embed(pass, embedding), draft.layers[0].0.norm);
        for (stage, (attention, moe)) in draft.layers.iter().enumerate() {
            // Numbered after the target's layers, so that no draft stage folds into one of them.
            let layer = self.model.num_layers as usize + stage;
            let exit = dsl::in_layer(layer, || {
                let exit = self.attention(pass, attention, entry, Seam::Alone, &mut Selection::default());
                self.moe(pass, moe, self.enter(pass, "ffn", exit, moe.norm), Seam::Alone)
            });
            if let Some((next, _)) = draft.layers.get(stage + 1) {
                entry = dsl::in_layer(layer + 1, || self.enter(pass, "attn", exit, next.norm));
                continue;
            }
            let output = self.enter(pass, "head", exit, draft.norm).input;
            return self.markov_steps(draft, self.logits_shard(pass, output, head));
        }
        unreachable!("the draft has a layer")
    }

    /// One step per token: the token before biases this position's logits, and the largest of the whole vocabulary is the next token. The
    /// engine keeps every step's whole logits (`SGLANG_DSPARK_USE_GREEDY_DRAFT` off), so each step gathers them. All launches have the
    /// graph's request count: the steps are part of the draft's graph.
    fn markov_steps(&self, draft: &Draft, logits: Tensor) -> Tensor {
        let requests = self.engine.max_running_requests;
        let mut tokens = dsl::input_port("draft.anchor_tokens", vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(Dim::lit(1))], DType::Fp32, false);
        for step in 0..self.engine.draft_tokens {
            let name = |call: &str| format!("draft.markov.step{step}.{call}");
            let table = RowGatherTable { table: draft.markov_embedding, heads: 1, residency: "device".into(), id_rows: None };
            let embedded = op::embedding_row_gather(&name("w1"), tokens, &table);
            let bias = op::gemm(&name("w2"), embedded, draft.markov_projection.transposed(), GemmOutput::New);
            let position = dsl::view_with_rows(logits, RowCountSource::Requests, &name("base_logits"));
            let shard = op::store_biased_logits(&name("add_bias"), position, bias, DType::Fp32, requests);
            tokens = op::select_tokens(&name("select"), gather_logits(&name(""), shard, self.group()), DType::Fp32, requests).1;
        }
        tokens
    }

    /// Writes the draft layers' KV from the target's hidden states [rows, layers·hidden] (`speculative/dspark_components/dspark_kv_inject.py`).
    pub fn write_draft_kv(&self, pass: Pass, draft: &Draft, hidden_states: Tensor) {
        let hidden_states = live(pass, hidden_states, "draft_kv.live");
        let context = op::gemm_with_quantized_weight(&pass.name("draft_kv.main_proj"), hidden_states, draft.context.projection);
        let context = op::rms_norm(&pass.name("draft_kv.main_norm"), context, draft.context.norm, self.norm_eps);
        let stacked = op::gemm_with_quantized_weight(&pass.name("draft_kv.stacked_wkv"), context, draft.context.key_values);
        let stages: Vec<String> = (0..draft.layers.len()).map(|stage| format!("stage{stage}")).collect();
        let width = Dim::param("head_dim", self.model.head_dim);
        dsl::define_parts(stacked, &stages.iter().map(|stage| (stage.as_str(), width.clone())).collect::<Vec<_>>());
        for (stage, norm) in stages.iter().zip(&draft.context.window_norms) {
            op::latent_norm_rope_cache_write(&pass.name("draft_kv.store"), dsl::part(stacked, stage), *norm, self.model.rope_dim, DType::Fp8E4m3, PAGE_TOKENS);
        }
    }
}
