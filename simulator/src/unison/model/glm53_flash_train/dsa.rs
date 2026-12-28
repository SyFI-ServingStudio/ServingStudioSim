//! DSA 子层的训练（CP）：一个 rank 的视角。投影的形状照推理的 `glm53_flash_tp/dsa.rs`（这里不切头），attention 部分换成
//! 训练的签名（`op::dsa_train`）：本地 query 对 all-gather 来的全序列 latent KV。
//!
//! CP：latent KV [本地 token, 512] 和池化的 indexer key 在 CP 组内 all-gather 成全序列；backward 里全序列 latent KV 的
//! fp32 梯度在 CP 组内 reduce-scatter 回本地 token。
//!
//! 近似（注释即建模决策）：
//! - indexer 只有 forward（DeepSeek V3.2 的 indexer 用单独的 KL 损失训练，GLM-5.3 的配方待查）：indexer 的四个参数
//!   (wq_b、wk_weights、head_weights、kpool_gate_score) 没有梯度，也不进 optimizer；indexer 的 query 是 bf16
//!   （推理是 FP8 + FWHT，训练框架的做法待查），没有推理的 FWHT 量化 glue；
//! - q_absorb / v_up 当成两个独立参数（真实 checkpoint 是一个 kv_b_proj，参数量相同）；
//! - q/kv a norm、indexer k norm 的 weight 没有建成参数；q/kv a norm 的 backward 是 elementwise 字节占位；
//! - 推理 worklet 拟合 capture 的 glue 常数（17 次杂项 kernel 等）没有搬过来：那是推理路径的。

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
/// Sim 的 DType 没有 int32：下标借 Fp32 表示每个 4 字节。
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

/// all-gather 之后的完整权重。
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

/// 层内重算之后 backward 要读的 forward 张量。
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

    /// 有梯度的分片，顺序同 backward 返回的梯度。
    pub fn trained_shards(&self) -> Vec<&ShardedParameter> {
        vec![&self.fused_qkv_a, &self.q_b_proj, &self.q_absorb, &self.v_up, &self.o_proj]
    }

    /// indexer 的分片：forward 要 all-gather，没有梯度。
    pub fn indexer_shards(&self) -> Vec<&ShardedParameter> {
        vec![&self.indexer_wq_b, &self.indexer_wk_weights, &self.indexer_head_weights, &self.kpool_gate_score]
    }

    /// all-gather 的顺序：先有梯度的，再 indexer 的（同 [`weights_from`](Self::weights_from)）。
    pub fn shards(&self) -> Vec<&ShardedParameter> {
        let mut shards = self.trained_shards();
        shards.extend(self.indexer_shards());
        shards
    }

    pub fn weights_from(&self, gathered: &mut impl Iterator<Item = Tensor>) -> DsaWeights {
        let mut next = || gathered.next().expect("all-gather 的输出少于分片数");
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

    /// hidden: [Tokens, hidden]（本地 token）。返回 o_proj 的输出 [Tokens, hidden]。
    pub fn forward(&self, weights: &DsaWeights, hidden: Tensor) -> (Tensor, DsaSaved) {
        let sequence_length = Dim::param("sequence_length", self.indexer.sequence_length);
        let tokens_per_pool = self.indexer.tokens_per_pool;

        // q 和 latent kv 的下投影，一次 norm 两段（同推理）。
        let compressed = op::gemm("dsa.fused_qkv_a", hidden, weights.fused_qkv_a.transposed(), GemmOutput::New);
        dsl::define_parts(compressed, &[("q", self.q_lora_rank.clone()), ("kv", self.kv_lora_rank.clone())]);
        let normed = dsa::q_kv_rms_norm("dsa.q_kv_a_norm", compressed, None, self.rms_eps);
        dsl::define_parts(normed, &[("q", self.q_lora_rank.clone()), ("kv", self.kv_lora_rank.clone())]);
        let query_lora = dsl::part(normed, "q");
        let query_nope = op::gemm("dsa.q_b_proj", query_lora, weights.q_b_proj.transposed(), GemmOutput::New);

        // indexer（只有 forward）：query、key、每头权重；key 先按 tokens_per_pool 池化，再在 CP 组内 all-gather 成全序列。
        let index_query = op::gemm("dsa.indexer.wq_b", query_lora, weights.indexer_wq_b.transposed(), GemmOutput::New);
        let index_key_weights = op::gemm("dsa.indexer.wk_weights", hidden, weights.indexer_wk_weights.transposed(), GemmOutput::New);
        dsl::define_parts(index_key_weights, &[("key", self.index_head_dim.clone()), ("weights", self.index_heads.clone())]);
        let head_weights = dsa::indexer_head_weights("dsa.indexer.head_weights", hidden, weights.indexer_head_weights);
        // k norm 字节占位：每 token 读写 index_head_dim·2。
        let index_key = op::elementwise("dsa.indexer.k_norm", &[dsl::part(index_key_weights, "key")], vec![self.index_head_dim.clone()], ACTIVATION_DTYPE);
        // 每头权重的缩放字节占位：每 token 读 index_heads·4、写 index_heads·4。
        let index_weights = op::elementwise("dsa.indexer.weight_scale", &[head_weights], vec![self.index_heads.clone()], DType::Fp32);
        let gate_score = op::gemm("dsa.indexer.kpool_gate_score", hidden, weights.kpool_gate_score.transposed(), GemmOutput::New);
        // 池化字节占位：每 token 读 key 和门分数（各 index_head_dim·2），写 index_head_dim / tokens_per_pool 个 bf16
        // （每 tokens_per_pool 个 token 一个池的 key，摊到每个 token）。
        let pooled_keys = op::elementwise("dsa.indexer.kpool_compress", &[index_key, gate_score],
            vec![self.index_head_dim.clone() / Dim::param("index_kpool", tokens_per_pool)], ACTIVATION_DTYPE);
        // 全序列的池化 key：[sequence_length / tokens_per_pool, index_head_dim] bf16（131072 时 8 MiB）。
        let gathered_keys = op::all_gather("dsa.indexer.key_all_gather", pooled_keys,
            vec![Extent::Fixed(sequence_length.clone() / Dim::param("index_kpool", tokens_per_pool)), Extent::Fixed(self.index_head_dim.clone())],
            self.context_parallel);
        let selected_pools = dsa_train::indexer_train("dsa.indexer", index_query, index_weights, gathered_keys, &self.indexer);
        // 池下标展开成 token 下标字节占位：每 token 读 selected_pools（index_topk / tokens_per_pool 个 4 字节），
        // 写 keys_per_query 个 4 字节下标。
        let token_indices = op::elementwise("dsa.indexer.expand_pools", &[selected_pools], vec![Dim::lit(self.sparse_attention.keys_per_query())],
            INDEX_STANDIN_DTYPE);

        // MLA：本地 latent kv 在 CP 组内 all-gather 成全序列 [sequence_length, kv_lora_rank] bf16（131072 时 128 MiB）。
        let gathered_kv = op::all_gather("dsa.kv_all_gather", dsl::part(normed, "kv"),
            vec![Extent::Fixed(sequence_length), Extent::Fixed(self.kv_lora_rank.clone())], self.context_parallel);
        let query_latent = dsa::batched_gemm("dsa.q_absorb", query_nope, weights.q_absorb);
        let (attention, logsumexp) = dsa_train::sparse_mla_train_forward("dsa.sparse_mla", query_latent, gathered_kv, token_indices, &self.sparse_attention);
        let values = dsa::batched_gemm("dsa.v_up", attention, weights.v_up);
        let output = op::gemm("dsa.o_proj", values, weights.o_proj.transposed(), GemmOutput::New);
        let saved = DsaSaved { input: hidden, compressed, normed, query_nope, query_latent, gathered_kv, token_indices, attention, logsumexp, values };
        (output, saved)
    }

    /// 返回 (hidden 的梯度，完整 fp32 梯度：顺序同 [`trained_shards`](Self::trained_shards))。indexer 不回传梯度。
    pub fn backward(&self, weights: &DsaWeights, saved: &DsaSaved, output_grad: Tensor) -> (Tensor, Vec<Tensor>) {
        let values_grad = op::gemm("dsa.o_proj.dgrad", output_grad, weights.o_proj, GemmOutput::New);
        let o_proj_grad = op::gemm_wgrad_new_gradient("dsa.o_proj.wgrad", output_grad, saved.values);
        let (attention_grad, v_up_grad) = dsa_train::batched_gemm_backward("dsa.v_up", values_grad, saved.attention, weights.v_up);
        let (query_latent_grad, full_kv_grad) = dsa_train::sparse_mla_train_backward("dsa.sparse_mla.backward", attention_grad, saved.query_latent,
            saved.gathered_kv, saved.token_indices, saved.attention, saved.logsumexp, &self.sparse_attention);
        // 全序列 latent KV 的梯度 [sequence_length, kv_lora_rank] fp32（131072 时 256 MiB）在 CP 组内求和，每个 rank 拿回自己的 token。
        let local_kv_grad = op::reduce_scatter("dsa.kv_grad_reduce_scatter", full_kv_grad,
            vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(self.kv_lora_rank.clone())], self.context_parallel);
        let (query_nope_grad, q_absorb_grad) = dsa_train::batched_gemm_backward("dsa.q_absorb", query_latent_grad, saved.query_nope, weights.q_absorb);
        let query_lora_grad = op::gemm("dsa.q_b_proj.dgrad", query_nope_grad, weights.q_b_proj, GemmOutput::New);
        let q_b_proj_grad = op::gemm_wgrad_new_gradient("dsa.q_b_proj.wgrad", query_nope_grad, dsl::part(saved.normed, "q"));
        // q/kv a norm backward 字节占位：每 token 读 q 段梯度（q_lora·2）、kv 段梯度（kv_lora·4，fp32）和 forward 的输入
        // （(q_lora + kv_lora)·2），写输入的梯度（(q_lora + kv_lora)·2）。
        let compressed_grad = op::elementwise("dsa.q_kv_a_norm.backward", &[query_lora_grad, local_kv_grad, saved.compressed],
            vec![self.q_lora_rank.clone() + self.kv_lora_rank.clone()], ACTIVATION_DTYPE);
        let input_grad = op::gemm("dsa.fused_qkv_a.dgrad", compressed_grad, weights.fused_qkv_a, GemmOutput::New);
        let fused_qkv_a_grad = op::gemm_wgrad_new_gradient("dsa.fused_qkv_a.wgrad", compressed_grad, saved.input);
        (input_grad, vec![fused_qkv_a_grad, q_b_proj_grad, q_absorb_grad, v_up_grad, o_proj_grad])
    }
}

fn integer_sqrt(value: u32) -> u32 {
    let root = f64::from(value).sqrt().round() as u32;
    assert_eq!(root * root, value, "softmax scale 需要平方数的 head dim");
    root
}
