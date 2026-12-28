//! Training of the DSA sublayer (CP), as one rank sees it. The projections have the shapes of inference in `glm53_flash_tp/dsa.rs` (heads
//! are not split here); attention uses the training signatures (`op::dsa_train`): local queries against the all-gathered full-sequence
//! latent KV.
//!
//! CP: the latent KV [local tokens, 512] and the pooled indexer keys are all-gathered in the CP group into the full sequence; in backward
//! the fp32 gradient of the full-sequence latent KV is reduce-scattered in the CP group back to the local tokens.
//!
//! Approximations (each one is a modeling decision):
//! - The indexer has only a forward (DeepSeek V3.2 trains its indexer with a separate KL loss; the GLM-5.3 recipe is unverified): its four
//!   parameters (wq_b, wk_weights, head_weights, kpool_gate_score) have no gradient and stay out of the optimizer. Its query is bf16, with
//!   no FWHT quantization glue (inference uses FP8 + FWHT; what training frameworks do is unverified).
//! - q_absorb / v_up are two independent parameters (the real checkpoint has one kv_b_proj with the same parameter count). The weights of
//!   the q/kv a norm and the indexer k norm are not parameters; the backward of the q/kv a norm is an elementwise byte placeholder.

use crate::unison::model::glm53_flash_config::SELECTED_K;
use crate::unison::model::glm53_flash_config::Glm53FlashModelCfg;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Extent, Tensor};
use crate::unison::op::dsa;
use crate::unison::op::dsa_train::{self, TrainIndexer, TrainSparseMla};
use crate::unison::op::{self, CommunicationGroup, GemmOutput};

use super::sharding::{ShardedParameter, ShardingPlan};

const ACTIVATION_DTYPE: DType = DType::Bf16;
/// The Sim DType has no int32: indices use Fp32 to stand for 4 bytes each.
const INDEX_STANDIN_DTYPE: DType = DType::Fp32;

pub struct DsaTrainBlock {
    fused_qkv_a: ShardedParameter,
    q_b_proj: ShardedParameter,
    q_absorb: ShardedParameter,
    v_up: ShardedParameter,
    o_proj: ShardedParameter,
    indexer_wq_b: ShardedParameter,
    indexer_wk_weights: ShardedParameter,
    indexer_head_weights: ShardedParameter,
    kpool_gate_score: ShardedParameter,
    q_lora_rank: Dim,
    kv_lora_rank: Dim,
    index_heads: Dim,
    index_head_dim: Dim,
    rms_eps: f64,
    indexer: TrainIndexer,
    sparse_attention: TrainSparseMla,
    context_parallel: CommunicationGroup,
}

/// Full weights after the all-gather.
pub struct DsaWeights {
    fused_qkv_a: Tensor,
    q_b_proj: Tensor,
    q_absorb: Tensor,
    v_up: Tensor,
    o_proj: Tensor,
    indexer_wq_b: Tensor,
    indexer_wk_weights: Tensor,
    indexer_head_weights: Tensor,
    kpool_gate_score: Tensor,
}

impl DsaWeights {
    pub fn all(&self) -> Vec<Tensor> {
        vec![self.fused_qkv_a, self.q_b_proj, self.q_absorb, self.v_up, self.o_proj, self.indexer_wq_b, self.indexer_wk_weights,
            self.indexer_head_weights, self.kpool_gate_score]
    }
}

/// Forward tensors that backward reads after the in-layer recompute.
pub struct DsaSaved {
    input: Tensor,
    compressed: Tensor,
    normed: Tensor,
    query_nope: Tensor,
    query_latent: Tensor,
    gathered_kv: Tensor,
    token_indices: Tensor,
    attention: Tensor,
    logsumexp: Tensor,
    values: Tensor,
}

impl DsaTrainBlock {
    pub fn new(layer: usize, model: &Glm53FlashModelCfg, plan: &ShardingPlan, context_parallel: CommunicationGroup, sequence_length: u32) -> Self {
        let heads = Dim::param("num_attention_heads", model.num_attention_heads);
        let hidden = Dim::param("hidden", model.hidden);
        let q_lora_rank = Dim::param("q_lora_rank", model.q_lora_rank);
        let kv_lora_rank = Dim::param("kv_lora_rank", model.kv_lora_rank);
        let qk_nope_head_dim = Dim::param("qk_nope_head_dim", model.qk_nope_head_dim);
        let v_head_dim = Dim::param("v_head_dim", model.v_head_dim);
        let index_heads = Dim::param("index_n_heads", model.index_n_heads);
        let index_head_dim = Dim::param("index_head_dim", model.index_head_dim);
        let prefix = format!("layers.{layer}.dsa");
        let weight = |name: &str, shape: Vec<Dim>| plan.dense_parameter(&format!("{prefix}.{name}.weight"), shape);
        DsaTrainBlock {
            fused_qkv_a: weight("fused_qkv_a", vec![q_lora_rank.clone() + kv_lora_rank.clone(), hidden.clone()]),
            q_b_proj: weight("q_b_proj", vec![heads.clone() * qk_nope_head_dim.clone(), q_lora_rank.clone()]),
            q_absorb: weight("q_absorb", vec![heads.clone(), kv_lora_rank.clone(), qk_nope_head_dim.clone()]),
            v_up: weight("v_up", vec![heads.clone(), v_head_dim.clone(), kv_lora_rank.clone()]),
            o_proj: weight("o_proj", vec![hidden.clone(), heads.clone() * v_head_dim]),
            indexer_wq_b: weight("indexer.wq_b", vec![index_heads.clone() * index_head_dim.clone(), q_lora_rank.clone()]),
            indexer_wk_weights: weight("indexer.wk_weights", vec![index_head_dim.clone() + index_heads.clone(), hidden.clone()]),
            indexer_head_weights: weight("indexer.head_weights", vec![index_heads.clone(), hidden.clone()]),
            kpool_gate_score: weight("indexer.kpool_gate_score", vec![index_head_dim.clone(), hidden]),
            indexer: TrainIndexer {
                index_heads: index_heads.clone(),
                index_head_dim: index_head_dim.clone(),
                index_topk: model.index_topk,
                tokens_per_pool: model.index_kpool,
                sequence_length,
                context_parallel_size: context_parallel.rank_count,
            },
            sparse_attention: TrainSparseMla {
                heads,
                latent_dim: kv_lora_rank.clone(),
                rope_dim: Dim::param("qk_rope_head_dim", 0),
                selected_k: SELECTED_K,
                index_topk: model.index_topk,
                tokens_per_pool: model.index_kpool,
                softmax_scale_denominator: integer_sqrt(model.qk_nope_head_dim),
                sequence_length,
            },
            q_lora_rank,
            kv_lora_rank,
            index_heads,
            index_head_dim,
            rms_eps: model.rms_norm_eps,
            context_parallel,
        }
    }

    /// Shards with a gradient, in the order of the gradients `backward` returns.
    pub fn trained_shards(&self) -> Vec<&ShardedParameter> {
        vec![&self.fused_qkv_a, &self.q_b_proj, &self.q_absorb, &self.v_up, &self.o_proj]
    }

    /// Indexer shards: all-gathered for forward, no gradient.
    pub fn indexer_shards(&self) -> Vec<&ShardedParameter> {
        vec![&self.indexer_wq_b, &self.indexer_wk_weights, &self.indexer_head_weights, &self.kpool_gate_score]
    }

    /// All-gather order: shards with a gradient first, then the indexer's (as in [`weights_from`](Self::weights_from)).
    pub fn shards(&self) -> Vec<&ShardedParameter> {
        let mut shards = self.trained_shards();
        shards.extend(self.indexer_shards());
        shards
    }

    pub fn weights_from(&self, gathered: &mut impl Iterator<Item = Tensor>) -> DsaWeights {
        let mut next = || gathered.next().expect("all-gather returned fewer tensors than there are shards");
        DsaWeights {
            fused_qkv_a: next(),
            q_b_proj: next(),
            q_absorb: next(),
            v_up: next(),
            o_proj: next(),
            indexer_wq_b: next(),
            indexer_wk_weights: next(),
            indexer_head_weights: next(),
            kpool_gate_score: next(),
        }
    }

    /// hidden: [Tokens, hidden] (local tokens). Returns the o_proj output [Tokens, hidden].
    pub fn forward(&self, weights: &DsaWeights, hidden: Tensor) -> (Tensor, DsaSaved) {
        let sequence_length = Dim::param("sequence_length", self.indexer.sequence_length);
        let tokens_per_pool = self.indexer.tokens_per_pool;

        // Down projections of q and the latent kv in one gemm; one norm call covers both parts.
        let compressed = op::gemm("dsa.fused_qkv_a", hidden, weights.fused_qkv_a.transposed(), GemmOutput::New);
        dsl::define_parts(compressed, &[("q", self.q_lora_rank.clone()), ("kv", self.kv_lora_rank.clone())]);
        let normed = dsa::q_kv_rms_norm("dsa.q_kv_a_norm", compressed, None, self.rms_eps);
        dsl::define_parts(normed, &[("q", self.q_lora_rank.clone()), ("kv", self.kv_lora_rank.clone())]);
        let query_lora = dsl::part(normed, "q");
        let query_nope = op::gemm("dsa.q_b_proj", query_lora, weights.q_b_proj.transposed(), GemmOutput::New);

        // Indexer (forward only): query, key, per-head weights. Keys are pooled by tokens_per_pool, then all-gathered over the CP group.
        let index_query = op::gemm("dsa.indexer.wq_b", query_lora, weights.indexer_wq_b.transposed(), GemmOutput::New);
        let index_key_weights = op::gemm("dsa.indexer.wk_weights", hidden, weights.indexer_wk_weights.transposed(), GemmOutput::New);
        dsl::define_parts(index_key_weights, &[("key", self.index_head_dim.clone()), ("weights", self.index_heads.clone())]);
        let head_weights = dsa::indexer_head_weights("dsa.indexer.head_weights", hidden, weights.indexer_head_weights);
        // k norm, byte placeholder: per token reads and writes index_head_dim·2.
        let index_key = op::elementwise("dsa.indexer.k_norm", &[dsl::part(index_key_weights, "key")], vec![self.index_head_dim.clone()], ACTIVATION_DTYPE);
        // Per-head weight scaling, byte placeholder: per token reads index_heads·4, writes index_heads·4.
        let index_weights = op::elementwise("dsa.indexer.weight_scale", &[head_weights], vec![self.index_heads.clone()], DType::Fp32);
        let gate_score = op::gemm("dsa.indexer.kpool_gate_score", hidden, weights.kpool_gate_score.transposed(), GemmOutput::New);
        // Pooling, byte placeholder: per token reads the key and the gate score (index_head_dim·2 each) and writes
        // index_head_dim / tokens_per_pool bf16 values (one pool key per tokens_per_pool tokens, spread over the tokens).
        let pooled_keys = op::elementwise("dsa.indexer.kpool_compress", &[index_key, gate_score],
            vec![self.index_head_dim.clone() / Dim::param("index_kpool", tokens_per_pool)], ACTIVATION_DTYPE);
        // Pooled keys of the full sequence: [sequence_length / tokens_per_pool, index_head_dim] bf16 (8 MiB at 131072).
        let gathered_keys = op::all_gather("dsa.indexer.key_all_gather", pooled_keys,
            vec![Extent::Fixed(sequence_length.clone() / Dim::param("index_kpool", tokens_per_pool)), Extent::Fixed(self.index_head_dim.clone())],
            self.context_parallel);
        let selected_pools = dsa_train::indexer_train("dsa.indexer", index_query, index_weights, gathered_keys, &self.indexer);
        // Expand pool indices to token indices, byte placeholder: per token reads selected_pools (index_topk / tokens_per_pool values of
        // 4 bytes) and writes keys_per_query indices of 4 bytes.
        let token_indices = op::elementwise("dsa.indexer.expand_pools", &[selected_pools], vec![Dim::lit(self.sparse_attention.keys_per_query())],
            INDEX_STANDIN_DTYPE);

        // MLA: the local latent kv is all-gathered over the CP group into [sequence_length, kv_lora_rank] bf16 (128 MiB at 131072).
        let gathered_kv = op::all_gather("dsa.kv_all_gather", dsl::part(normed, "kv"),
            vec![Extent::Fixed(sequence_length), Extent::Fixed(self.kv_lora_rank.clone())], self.context_parallel);
        let query_latent = dsa::batched_gemm("dsa.q_absorb", query_nope, weights.q_absorb);
        let (attention, logsumexp) = dsa_train::sparse_mla_train_forward("dsa.sparse_mla", query_latent, gathered_kv, token_indices, &self.sparse_attention);
        let values = dsa::batched_gemm("dsa.v_up", attention, weights.v_up);
        let output = op::gemm("dsa.o_proj", values, weights.o_proj.transposed(), GemmOutput::New);
        let saved = DsaSaved { input: hidden, compressed, normed, query_nope, query_latent, gathered_kv, token_indices, attention, logsumexp, values };
        (output, saved)
    }

    /// Returns (gradient of hidden, full fp32 gradients in the order of [`trained_shards`](Self::trained_shards)); none for the indexer.
    pub fn backward(&self, weights: &DsaWeights, saved: &DsaSaved, output_grad: Tensor) -> (Tensor, Vec<Tensor>) {
        let values_grad = op::gemm("dsa.o_proj.dgrad", output_grad, weights.o_proj, GemmOutput::New);
        let o_proj_grad = op::gemm_wgrad_new_gradient("dsa.o_proj.wgrad", output_grad, saved.values);
        let (attention_grad, v_up_grad) = dsa_train::batched_gemm_backward("dsa.v_up", values_grad, saved.attention, weights.v_up);
        let (query_latent_grad, full_kv_grad) = dsa_train::sparse_mla_train_backward("dsa.sparse_mla.backward", attention_grad, saved.query_latent,
            saved.gathered_kv, saved.token_indices, saved.attention, saved.logsumexp, &self.sparse_attention);
        // Latent KV gradient [sequence_length, kv_lora_rank] fp32 (256 MiB at 131072), summed over CP; each rank keeps its own tokens.
        let local_kv_grad = op::reduce_scatter("dsa.kv_grad_reduce_scatter", full_kv_grad,
            vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(self.kv_lora_rank.clone())], self.context_parallel);
        let (query_nope_grad, q_absorb_grad) = dsa_train::batched_gemm_backward("dsa.q_absorb", query_latent_grad, saved.query_nope, weights.q_absorb);
        let query_lora_grad = op::gemm("dsa.q_b_proj.dgrad", query_nope_grad, weights.q_b_proj, GemmOutput::New);
        let q_b_proj_grad = op::gemm_wgrad_new_gradient("dsa.q_b_proj.wgrad", query_nope_grad, dsl::part(saved.normed, "q"));
        // q/kv a norm backward, byte placeholder: per token reads the gradients of the q part (q_lora·2) and kv part (kv_lora·4, fp32)
        // and the forward input ((q_lora + kv_lora)·2), and writes the input gradient ((q_lora + kv_lora)·2).
        let compressed_grad = op::elementwise("dsa.q_kv_a_norm.backward", &[query_lora_grad, local_kv_grad, saved.compressed],
            vec![self.q_lora_rank.clone() + self.kv_lora_rank.clone()], ACTIVATION_DTYPE);
        let input_grad = op::gemm("dsa.fused_qkv_a.dgrad", compressed_grad, weights.fused_qkv_a, GemmOutput::New);
        let fused_qkv_a_grad = op::gemm_wgrad_new_gradient("dsa.fused_qkv_a.wgrad", compressed_grad, saved.input);
        (input_grad, vec![fused_qkv_a_grad, q_b_proj_grad, q_absorb_grad, v_up_grad, o_proj_grad])
    }
}

fn integer_sqrt(value: u32) -> u32 {
    let root = f64::from(value).sqrt().round() as u32;
    assert_eq!(root * root, value, "softmax scale needs a head dim that is a perfect square");
    root
}
