//! GLM-5.2 NVFP4 在 SGLang 上，纯 TP：每个 GPU 有全部行、切头，专家不分给各 rank 而是各切一段宽度：
//! `arch/glm52_sglang_nvfp4_tp_dsa_moe.rs` 的 DSL 版本。
//!
//! ```text
//! embedding → all-reduce → 第一层的输入 norm
//! 78 层：attention → [all-reduce + 残差 + norm] → dense FFN 或 router、共享 ∥（routed 专家 → 加权求和并入共享）→ [all-reduce + 残差 + norm]
//! → lm_head；可选 MTP 层只对 decode 请求跑一次
//! ```
//! 方括号里是一次融合发射，行数超过 SGLang 的上限时拆成 all-reduce 和 norm；FFN 末尾并进去的是下一层的输入 norm，最后一层是 final norm。
//! 各 rank 完全一样，同原 arch 只写一个 rank。

use crate::unison::model::glm52::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::unison::model::glm52::sglang_rules::{Glm52SglangNvfp4TpDsaMoeParallel, NormalizedBatch, SGLANG_MAX_FUSED_TOKENS, kv_cache_layout, normalize_input};
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::all_reduce_fusion::fused_all_reduce_refusal;
use crate::timing::kernels::{
    AllReduceFusionSpec, AllReduceResidualRmsNormSpec, AllReduceSpec, DsaIndexCacheAppendSpec, DsaIndexerQRopeQuantSpec, DsaMqaLogitsPrefillSpec, DsaPagedMqaLogitsDecodeSpec,
    DsaPersistentTopkDecodeSpec, DsaSparseMlaAttentionSpec, DsaSparseMlaPrefillSpec, DsaTopkPrefillSpec, ElementwiseSpec, GemmFp32OutputSpec, MlaCacheAppendSpec,
    MlaRopeQuantizeFp8Spec, MoeFinalizeFuseSharedSpec, Nvfp4FusedMoeSpec, Nvfp4QuantSpec, ResidualRmsNormSpec, RmsNormSpec, SingleGemmSpec,
};
use crate::timing::{BackendDefaults, BuildError, Dim, PerfApiBridge};
use crate::unison::batch::{BatchPredicate, IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, program, Extent, Tensor};
use crate::unison::model::iterwise::UnisonIterwiseModel;
use crate::unison::op::{self, AllReduceNormNames, CommunicationGroup, GemmOutput};

use super::attention::{AttentionKernels, AttentionPath, SelectedTokens, SparseMlaBlock};
use super::batch::{attention_batch, has_rows, rows, ATTENTION};
use super::ffn::{routing, ExpertSplit, MoeWeights, SwigluMlp, NVFP4_GROUP, SHARED_EXPERTS_STREAM};
use super::mtp::MtpEnds;
use super::tensor_parallel::{DecoderLayer, FeedForward, Hidden};

/// MTP 层的批次：只有 decode 请求，各一行。
const MTP_DECODES: &str = "mtp_decodes";
const FUSED_ALL_REDUCE_BACKENDS: &[&str] = &["flashinfer_trtllm"];

struct Mtp {
    ends: MtpEnds,
    layer: DecoderLayer,
}

struct Glm52Sglang {
    embedding: Tensor,
    layers: Vec<DecoderLayer>,
    final_norm: Tensor,
    lm_head: Tensor,
    mtp: Option<Mtp>,
    group: CommunicationGroup,
    index_top_k: u32,
}

impl Glm52Sglang {
    #[program("forward")]
    fn forward(&self) {
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(2))], DType::Fp32, false);
        let embedded = op::embedding_with_token_ids("embedding", token_ids, self.embedding);
        let embedded = op::fusion_or_nccl_all_reduce_with_fused_limit("embedding_all_reduce", embedded, self.group, SGLANG_MAX_FUSED_TOKENS);
        let first_normed = op::residual_rms_norm("first_input_norm", embedded, embedded, self.layers[0].attention.input_norm);
        let mut state = (embedded, first_normed);
        let mut selected = None;
        for (index, layer) in self.layers.iter().enumerate() {
            let next_norm = self.layers.get(index + 1).map_or(self.final_norm, |next| next.attention.input_norm);
            state = dsl::in_layer(index, || {
                let (partial, residual) = self.sublayers(layer, state.0, state.1, &mut selected);
                self.all_reduce_and_norm("ffn", partial, residual, next_norm, |summed| op::residual_rms_norm("next_input_norm", summed, residual, next_norm))
            });
        }
        let normed = state.1;
        let sampled = dsl::view_with_rows(normed, RowCountSource::Requests, "sampled_rows");
        dsl::output_port("logits", vec![op::gemm("lm_head", sampled, self.lm_head.transposed(), GemmOutput::New)]);
        if let Some(mtp) = &self.mtp {
            dsl::in_layer(self.layers.len(), || dsl::on_batch(MTP_DECODES, || dsl::when(&has_rows(RowCountSource::Tokens), || self.draft(mtp, normed))));
        }
    }

    fn draft(&self, mtp: &Mtp, previous_hidden: Tensor) {
        // decode 请求的行。SGLang 把它们排在批次的哪里没有核对过。
        let combined = mtp.ends.combine_inputs(dsl::view_with_rows(previous_hidden, RowCountSource::Tokens, "mtp.previous_hidden"));
        // IndexShare：用这个请求第一次 MTP 前向选好的下标，那次前向不在这一迭代里。
        let mut selected = (!mtp.layer.attention.computes_index()).then(|| SelectedTokens {
            indices: dsl::input_port("mtp.selected_tokens", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::param("index_topk", self.index_top_k))], DType::Fp32, false),
            indexer_query: None,
        });
        // 原 arch 把 MTP 层当成主体中间的一层记账：输入 norm 算在“上一个 FFN”的融合发射里，只有拆开时才单独计；这一层末尾的融合发射照样
        // 带一次 norm，拆开时只有 all-reduce。
        let input_norm = mtp.layer.attention.input_norm;
        let fused = BatchPredicate::row_count_at_most(RowCountSource::Tokens, self.fused_max_rows(combined));
        let separate = dsl::when(&fused.negated(), || op::residual_rms_norm("mtp.input_norm", combined, combined, input_norm));
        let normed = dsl::select(&fused, combined, separate, "mtp.layer_input");
        let (partial, residual) = self.sublayers(&mtp.layer, combined, normed, &mut selected);
        let (residual, output) = self.all_reduce_and_norm("ffn", partial, residual, input_norm, |summed| summed);
        dsl::output_port("draft_logits", vec![mtp.ends.logits(Hidden { sublayer_output: output, residual })]);
    }

    fn fused_max_rows(&self, hidden: Tensor) -> u32 {
        op::fused_all_reduce_norm_max_rows(&hidden.last_dim(), hidden.dtype(), self.group, Some(SGLANG_MAX_FUSED_TOKENS))
    }

    /// 求和、加残差、过 next_norm。separate_norm 是拆开时的 norm。返回 (新的残差流, 归一化后的激活)。
    fn all_reduce_and_norm(&self, sublayer: &str, partial: Tensor, residual: Tensor, next_norm: Tensor, separate_norm: impl Fn(Tensor) -> Tensor) -> (Tensor, Tensor) {
        let (all_reduce, fused) = (format!("{sublayer}.all_reduce"), format!("{sublayer}.all_reduce_residual_norm"));
        let names = AllReduceNormNames { all_reduce: &all_reduce, fused: Some(&fused) };
        op::all_reduce_then_norm(&names, partial, residual, next_norm, self.group, Some(SGLANG_MAX_FUSED_TOKENS), separate_norm)
    }

    /// attention（含末尾的求和与 norm）和 FFN。返回 FFN 的输出（没有跨 rank 求和）和残差流。
    fn sublayers(&self, layer: &DecoderLayer, residual: Tensor, normed: Tensor, selected: &mut Option<SelectedTokens>) -> (Tensor, Tensor) {
        let partial = dsl::on_batch(ATTENTION, || layer.attention.forward_normed(normed, selected));
        let norm = layer.post_attention_norm;
        let (residual, normed) = self.all_reduce_and_norm("attention", partial, residual, norm, |summed| op::residual_rms_norm("post_attention_norm", summed, residual, norm));
        let partial = match &layer.feed_forward {
            FeedForward::Dense(mlp) => mlp.forward(normed),
            FeedForward::Moe(moe) => {
                let router_logits = op::gemm_fp32_output("moe.router", normed, moe.router);
                // 原 arch 让共享专家和 routed 加求和整段重叠，虽然求和要读共享专家的输出。
                let (shared_done, shared) = dsl::start_async(SHARED_EXPERTS_STREAM, || moe.shared_experts.forward(normed));
                let quantized = op::nvfp4_quant("moe.routed_input_quant", normed, NVFP4_GROUP, "linear_e4m3");
                let routed = op::fused_moe("moe.routed_experts", normed, quantized, NVFP4_GROUP, router_logits, moe.experts[0], &moe.routing, 0);
                let output = op::moe_finalize_fuse_shared("moe.finalize", routed, Some(shared), moe.routing.top_k);
                dsl::wait(shared_done);
                output
            }
        };
        (partial, residual)
    }
}

fn backend_defaults() -> BackendDefaults {
    BackendDefaults::new()
        .kind::<ResidualRmsNormSpec>(&["vllm_cuda"])
        .kind::<RmsNormSpec>(&["flashinfer"])
        .kind::<SingleGemmSpec>(&["sglang_bf16_auto"])
        .call("attention.fused_qkv_a", &["sglang_fused_a_auto"])
        .call("attention.q_b", &["sglang_fused_a_auto"])
        .call("lm_head", &["torch_linear"])
        .kind::<GemmFp32OutputSpec>(&["sglang_router_auto"])
        .kind::<ElementwiseSpec>(&["triton"])
        .kind::<MlaRopeQuantizeFp8Spec>(&["flashinfer"])
        .call("attention.q_absorb", &["torch_mla_q_absorb"])
        .call("attention.v_up", &["torch_mla_v_up"])
        .kind::<DsaIndexerQRopeQuantSpec>(&["sglang_cuda"])
        .kind::<DsaIndexCacheAppendSpec>(&["sglang_fused_norm_rope_store"])
        .kind::<DsaMqaLogitsPrefillSpec>(&["deepgemm_fp8"])
        .kind::<DsaPagedMqaLogitsDecodeSpec>(&["deepgemm_fp8"])
        .kind::<DsaTopkPrefillSpec>(&["sglang_cuda"])
        .kind::<DsaPersistentTopkDecodeSpec>(&["vllm_cuda"])
        .kind::<DsaSparseMlaPrefillSpec>(&["flashinfer_trtllm_fp8"])
        .kind::<DsaSparseMlaAttentionSpec>(&["flashinfer_trtllm_fp8"])
        .kind::<MlaCacheAppendSpec>(&["sglang_cuda"])
        .kind::<Nvfp4QuantSpec>(&["flashinfer_cutedsl"])
        .kind::<Nvfp4FusedMoeSpec>(&["flashinfer_trtllm_sm100_deferred_finalize"])
        .kind::<MoeFinalizeFuseSharedSpec>(&["sglang_cuda"])
        .kind::<AllReduceSpec>(&["nccl", "nvshmem"])
        .kind::<AllReduceFusionSpec>(FUSED_ALL_REDUCE_BACKENDS)
        .kind::<AllReduceResidualRmsNormSpec>(FUSED_ALL_REDUCE_BACKENDS)
}

fn check_partition(model: &Glm52ModelCfg, parallel: &Glm52SglangNvfp4TpDsaMoeParallel) -> Result<(), String> {
    let tp_size = u32::from(parallel.tp_size);
    // 融合的 all-reduce 只在几个 TP 上测过，别的没有 profile 行可查。
    if let Some(reason) = fused_all_reduce_refusal(FUSED_ALL_REDUCE_BACKENDS, &parallel.gpu_name, tp_size) {
        return Err(format!("tp_size {tp_size}：{reason}"));
    }
    if model.moe_intermediate_dim.get() % tp_size != 0 || model.num_attention_heads.get() % tp_size != 0 {
        return Err(format!("专家宽度 {} 或 attention 头 {} 不能按 tp_size {tp_size} 切", model.moe_intermediate_dim.get(), model.num_attention_heads.get()));
    }
    if parallel.max_model_len == 0 || parallel.max_model_len > model.max_context.get() {
        return Err(format!("max_model_len {} 超出 checkpoint 的范围", parallel.max_model_len));
    }
    Ok(())
}

fn iteration_batch(batch: &NormalizedBatch) -> IterationBatch {
    let group = &batch.group;
    rows(group.batch_tokens, group.request_count).with_named_batch(ATTENTION, attention_batch(&group.attention_input, group.request_count, 1))
}

/// demand 是主体 75 个 sparse 层的，按一个 rank 有全部专家统计。mtp_mode 不是 Off 时每个 decode 请求再跑一次 MTP 层（专家也是 NVFP4，用同一份需求）。
pub fn build(name: String, model: &Glm52ModelCfg, parallel: &Glm52SglangNvfp4TpDsaMoeParallel, demand: &ExpertDemand, mtp_mode: Glm52MtpMode, folding: LayerFolding,
    bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel, BuildError> {
    check_partition(model, parallel).map_err(|reason| BuildError::InvalidProgram { program: name.clone(), reason })?;
    let tp_size = u32::from(parallel.tp_size);
    let path = AttentionPath {
        tensor_parallel_size: tp_size,
        max_model_len: parallel.max_model_len,
        verify_width: 1,
        linear_dtype: DType::Bf16,
        decode_topk_measured: false,
        kernels: AttentionKernels::SglangFp8,
        scoring_heads: None,
        prefill_rows_follow_decode: false,
    };
    let decoder_layer = |layer: usize, computes_index: bool, dense: bool| DecoderLayer {
        attention: SparseMlaBlock::new(layer, model, computes_index, &path),
        post_attention_norm: DecoderLayer::norm_weight(layer, model),
        feed_forward: if dense {
            FeedForward::Dense(SwigluMlp::new(layer, "dense_ffn", &model.hidden_dim, model.dense_intermediate_dim.clone() / Dim::param("tp", tp_size), DType::Bf16))
        } else {
            FeedForward::Moe(MoeWeights::new(layer, model, routing(model, demand), ExpertSplit::ByWidth { rank_count: tp_size }, tp_size, DType::Nvfp4E2m1, DType::Bf16))
        },
    };
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(super::batch::PROVIDED_ROW_COUNTS);
        let (hidden, mtp_layer) = (model.hidden_dim.clone(), model.num_layers as usize);
        let layers = (0..mtp_layer).map(|layer| decoder_layer(layer, model.full_index_layers.contains(&(layer as u32)), model.mlp_layer_types[layer] == "dense")).collect();
        let lm_head = dsl::parameter("lm_head.weight", vec![model.vocab_size.clone() / Dim::param("tp", tp_size), hidden.clone()], DType::Bf16);
        Glm52Sglang {
            embedding: dsl::parameter("embedding.weight", vec![model.vocab_size.clone(), hidden.clone()], DType::Bf16),
            layers,
            final_norm: dsl::parameter("final_norm.weight", vec![hidden], DType::Bf16),
            lm_head,
            mtp: (mtp_mode != Glm52MtpMode::Off).then(|| Mtp {
                ends: MtpEnds::new(mtp_layer, model, DType::Bf16, lm_head),
                layer: decoder_layer(mtp_layer, mtp_mode == Glm52MtpMode::FullIndex, false),
            }),
            group: CommunicationGroup { rank_count: tp_size, fabric: Fabric::Nvlink },
            index_top_k: model.index_top_k,
        }.forward();
    });
    let forward = CompiledProgram::build(&recording, "forward", &name, folding, &backend_defaults(), bridge)?;
    let (max_model_len, drafts) = (parallel.max_model_len, mtp_mode != Glm52MtpMode::Off);
    Ok(UnisonIterwiseModel {
        name,
        forward,
        batch_rule: Box::new(move |input| {
            let normalized = normalize_input(input, max_model_len)?;
            // 空迭代不跑（TP 只有一个组，没有需要跟着跑的空 rank）。
            if normalized.group.batch_tokens == 0 {
                return Err("一次迭代至少一个 token".to_string());
            }
            let batch = iteration_batch(&normalized);
            Ok(if drafts { batch.with_named_batch(MTP_DECODES, iteration_batch(&normalized.decode_only())) } else { batch })
        }),
        kv_cache_layout: kv_cache_layout(parallel.tp_size, mtp_mode),
        weight_layout: None,
        gpus_per_replica: parallel.tp_size,
        attention_dp_groups: 1,
        logs_decode_kv_lens: false,
    })
}
