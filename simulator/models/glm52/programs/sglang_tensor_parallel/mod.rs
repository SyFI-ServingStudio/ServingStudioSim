//! GLM-5.2 NVFP4 on SGLang with TP only: every GPU has all the rows, a share of the heads and a slice of the width of every expert.
//!
//! ```text
//! embedding → all-reduce → input norm of the first layer
//! 78 layers: attention → [all-reduce + residual + norm]
//!            → dense FFN, or router, shared ∥ (routed experts → weighted sum with shared) → [all-reduce + residual + norm]
//! → lm_head; the optional MTP layer runs once, on the decode requests only
//! ```
//! A bracket is one fused launch, split into all-reduce and norm above SGLang's row limit. The norm fused after the FFN is the next
//! layer's input norm, or the final norm after the last layer. All ranks are identical, so only one is recorded.

pub mod rules;
#[cfg(test)]
mod program_tests;
#[cfg(test)]
pub(crate) mod tests;

use crate::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::programs::sglang_tensor_parallel::rules::{Glm52SglangNvfp4TpDsaMoeParallel, NormalizedBatch, SGLANG_MAX_FUSED_TOKENS, kv_cache_layout, normalize_input};
use common::Fabric;
use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::kernels::{
    AllReduceFusionSpec, AllReduceResidualRmsNormSpec, AllReduceSpec, DsaIndexCacheAppendSpec, DsaIndexerQRopeQuantSpec, DsaMqaLogitsPrefillSpec, DsaPagedMqaLogitsDecodeSpec,
    DsaPersistentTopkDecodeSpec, DsaSparseMlaAttentionSpec, DsaSparseMlaPrefillSpec, DsaTopkPrefillSpec, ElementwiseSpec, GemmFp32OutputSpec, MlaCacheAppendSpec,
    MlaRopeQuantizeFp8Spec, MoeFinalizeFuseSharedSpec, Nvfp4FusedMoeSpec, Nvfp4QuantSpec, ResidualRmsNormSpec, RmsNormSpec, SiluAndMulSpec, SingleGemmSpec,
};
use kernel::{BackendDefaults, BuildError, Dim, PerfApiBridge};
use language::batch::{BatchPredicate, IterationBatch, RowCountSource};
use language::compile::{CompiledProgram, LayerFolding};
use language::dsl::{self, program, Extent, Tensor};
use model_shared::iterwise::UnisonIterwiseModel;
use op::{self, AllReduceNormNames, CommunicationGroup, FusedAllReduceLimit, GemmOutput};

use crate::layers::attention::{AttentionKernels, AttentionPath, SelectedTokens, SparseMlaBlock};
use crate::batch::{attention_batch, has_rows, rows, ATTENTION};
use crate::layers::ffn::{routing, ExpertSplit, MoeWeights, SwigluMlp, NVFP4_GROUP, SHARED_EXPERTS_STREAM};
use crate::layers::mtp::MtpEnds;
use crate::layers::decoder::{DecoderLayer, FeedForward, Hidden};

/// The MTP layer's batch: only decode requests, one row each.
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
        // The decode requests' rows. Where SGLang puts them in the batch is unverified.
        let combined = mtp.ends.combine_inputs(dsl::view_with_rows(previous_hidden, RowCountSource::Tokens, "mtp.previous_hidden"));
        // IndexShare: use the indices selected in the request's first MTP pass, which is not in this iteration.
        let mut selected = (!mtp.layer.attention.computes_index()).then(|| SelectedTokens {
            indices: dsl::input_port("mtp.selected_tokens", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::param("index_topk", self.index_top_k))], DType::Fp32, false),
            indexer_query: None,
            missing_rows: None,
        });
        // The MTP layer is priced like a layer in the middle of the body: its input norm belongs to the preceding fused launch and is
        // priced here only when that launch is split. The fused launch at the end of this layer still includes a norm; when split it is
        // only the all-reduce.
        let input_norm = mtp.layer.attention.input_norm;
        let fused = BatchPredicate::row_count_at_most(RowCountSource::Tokens, self.fused_max_rows(combined));
        let normed = dsl::if_else(&fused, "mtp.layer_input", || combined, || op::residual_rms_norm("mtp.input_norm", combined, combined, input_norm));
        let (residual, output) = dsl::call_prefix("mtp", || {
            let (partial, residual) = self.sublayers(&mtp.layer, combined, normed, &mut selected);
            self.all_reduce_and_norm("ffn", partial, residual, input_norm, |summed| summed)
        });
        dsl::output_port("draft_logits", vec![mtp.ends.logits(Hidden { sublayer_output: output, residual })]);
    }

    fn fused_max_rows(&self, hidden: Tensor) -> u32 {
        op::fused_all_reduce_norm_max_rows(&hidden.last_dim(), hidden.dtype(), self.group, FusedAllReduceLimit::Rows(SGLANG_MAX_FUSED_TOKENS))
    }

    /// Sums over the ranks, adds the residual, applies next_norm (separate_norm when split). Returns (new residual, normed activation).
    fn all_reduce_and_norm(&self, sublayer: &str, partial: Tensor, residual: Tensor, next_norm: Tensor, separate_norm: impl Fn(Tensor) -> Tensor) -> (Tensor, Tensor) {
        let (all_reduce, fused) = (format!("{sublayer}.all_reduce"), format!("{sublayer}.all_reduce_residual_norm"));
        let names = AllReduceNormNames { all_reduce: &all_reduce, fused: Some(&fused) };
        op::all_reduce_then_norm(&names, partial, residual, next_norm, self.group, FusedAllReduceLimit::Rows(SGLANG_MAX_FUSED_TOKENS), separate_norm)
    }

    /// Attention (with its sum and norm) and the FFN. Returns the FFN output, not summed over the ranks, and the residual stream.
    fn sublayers(&self, layer: &DecoderLayer, residual: Tensor, normed: Tensor, selected: &mut Option<SelectedTokens>) -> (Tensor, Tensor) {
        let partial = dsl::on_batch(ATTENTION, || layer.attention.forward_normed(normed, selected));
        let partial = dsl::view_with_rows(partial, RowCountSource::Tokens, "attention.sublayer_rows");
        let norm = layer.post_attention_norm;
        let (residual, normed) = self.all_reduce_and_norm("attention", partial, residual, norm, |summed| op::residual_rms_norm("post_attention_norm", summed, residual, norm));
        let partial = match &layer.feed_forward {
            FeedForward::Dense(mlp) => mlp.forward(normed),
            FeedForward::Moe(moe) => {
                let router_logits = op::gemm_fp32_output("moe.router", normed, moe.router);
                // Modeled as overlapping the routed experts and the finalize as a whole, although the finalize reads the shared output.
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
        .kind::<SiluAndMulSpec>(&["sglang_cuda"])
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
    // The fused all-reduce has been measured at a few TP sizes only; the others have no row in profile.db.
    if let Some(reason) = op::fused_all_reduce_refusal(FUSED_ALL_REDUCE_BACKENDS, &parallel.gpu_name, tp_size) {
        return Err(format!("tp_size {tp_size}: {reason}"));
    }
    if model.moe_intermediate_dim.get() % tp_size != 0 || model.num_attention_heads.get() % tp_size != 0 {
        return Err(format!("expert width {} or attention heads {} not divisible by tp_size {tp_size}", model.moe_intermediate_dim.get(), model.num_attention_heads.get()));
    }
    if parallel.max_model_len == 0 || parallel.max_model_len > model.max_context.get() {
        return Err(format!("max_model_len {} is outside the checkpoint's range", parallel.max_model_len));
    }
    Ok(())
}

fn iteration_batch(batch: &NormalizedBatch) -> IterationBatch {
    let group = &batch.group;
    rows(group.batch_tokens, group.request_count).with_named_batch(ATTENTION, attention_batch(&group.attention_input, group.request_count, 1))
}

/// demand is that of the 75 sparse body layers, for a rank with all the experts. Unless mtp_mode is Off, each decode request also runs
/// the MTP layer once; its experts are NVFP4 too and use the same demand.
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
        host_latent: None,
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
        dsl::provide_row_counts(crate::batch::PROVIDED_ROW_COUNTS);
        let (hidden, mtp_layer) = (model.hidden_dim.clone(), model.num_layers as usize);
        let layers = (0..mtp_layer).map(|layer| decoder_layer(layer, model.full_index_layers.contains(&(layer as u32)), model.mlp_layer_types[layer] == "dense")).collect();
        let embedding = dsl::parameter("embedding.weight", vec![model.vocab_size.clone(), hidden.clone()], DType::Bf16);
        let lm_head = dsl::parameter("lm_head.weight", vec![model.vocab_size.clone() / Dim::param("tp", tp_size), hidden.clone()], DType::Bf16);
        Glm52Sglang {
            embedding,
            layers,
            final_norm: dsl::parameter("final_norm.weight", vec![hidden], DType::Bf16),
            lm_head,
            mtp: (mtp_mode != Glm52MtpMode::Off).then(|| Mtp {
                ends: MtpEnds::new(mtp_layer, model, embedding, lm_head),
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
            // An empty iteration does not run (TP has a single group, so no empty rank has to run along).
            if normalized.group.batch_tokens == 0 {
                return Err("an iteration needs at least one token".to_string());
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
