//! GLM-5.3-Flash (FP8 block or NVFP4 checkpoint) on vLLM with DP attention and EP MoE (`--data-parallel-size N --enable-expert-parallel`).
//!
//! - Each DP rank is its own EngineCore with its own batch (`UnifiedArchInput.groups[r]`; `v1/engine/core.py` `DPEngineCoreProc`):
//!   attention, dense FFN, shared expert, embedding and lm_head run at TP 1 on its own tokens, with no TP communication. These sections are
//!   written in `dsl::per_rank_with_local_batch`: each rank is evaluated on its own batch and the wall time is the slowest rank's.
//! - The routed experts are split over dp EP ranks (288 / dp each); [`super::moe`] has the sections of an MoE layer that cross ranks.
//! - Ranks synchronize at every MoE exchange, so each rank section between two exchanges is one Max. Each dense layer's rank section is a
//!   Max too, although no exchange ends it: with uneven load that slightly overestimates the true max of the sums.
//! - CUDA graph: when the busiest rank fits the largest capture size, all ranks pad to its graph size; otherwise all run eager with their
//!   real rows (`v1/worker/gpu/dp_utils.py`). A rank without requests still runs `execute_dummy_batch` (one decode token) so the exchanges
//!   can complete, and is priced that way.
//! - lm_head is inside a `dsl::when` on "this rank has requests": a dummy rank writes zero metrics and its Input has m=0.

use crate::contract::{DsaCpScope, IterwiseUnifiedModel, SpeculativeArchInput, UnifiedArchInput, split_short_appends};
use crate::unison::model::glm53_flash_dp_ep::config::{DSA_COPY_PARTS, Glm53FlashDpAttnEpParallel};
use crate::unison::model::glm53_flash_config::{EAGER_TORCH_BACKENDS, graph_padded_tokens, hybrid_block_tokens, hybrid_kv_cache_layout};
use crate::contract::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision};
use crate::contract::weight_layout::WeightLayout;
use crate::unison::model::glm53_flash_config::{Glm53FlashModelCfg, Glm53FlashQuant, Glm53FlashVllmParallel};
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::{
    DsaMqaLogitsPrefillSpec, DsaPagedMqaLogitsDecodeSpec, DsaPersistentTopkDecodeSpec, DsaPooledIndexCacheUpdateSpec, DsaSparseIndexRemapSpec, DsaSparseMlaAttentionSpec,
    DsaTopkPrefillSpec, ElementwiseSpec, Fp8PerTokenGroupQuantSpec, GdnCausalConvDecodeSpec, GdnCausalConvPrefillSpec, GemmFp32OutputSpec, HadamardFp8QuantSpec,
    KdaChunkPrefillSpec, KdaCpStateExchangeSpec, KdaRecurrentDecodeSpec, MhcFusedPostPreRmsNormSpec, MhcPreRmsNormSpec, MlaCacheAppendSpec, MoeEpAllGatherSpec,
    MoeEpQuantizedAllGatherSpec, MoeEpReduceScatterSpec, Nvfp4FusedMoeSpec, NcclBroadcastSpec, NcclReduceSpec, Nvfp4QuantSpec, P2pIntraSpec, QKvRmsNormSpec, RmsNormSpec, RowAllGatherSpec, RowScatterGatherSpec, SigmoidGatedRmsNormSpec, SingleGemmSpec, StaticFp8QuantSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::{fits_capture, BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::dsl::{self, program, Extent, Tensor};
use crate::unison::op::{self, ExpertRouting, GemmOutput, MhcBoundary, MhcMix};
use crate::unison::model::glm53_flash_tp::dsa::{DsaAttentionBlock, DsaKernelPath};
use crate::unison::model::glm53_flash_tp::ffn::{MlpBlock, WeightPrecision};
use crate::unison::model::glm53_flash_tp::kda::{kda_verify_batch, KdaAttentionBlock, KdaVerify};
use crate::unison::model::glm53_flash_tp::{declare_layer_mhc, with_strided_copy_backends, MHC_STREAM_UPDATE};

use super::context_parallel::{self, ContextParallelExchange, KdaGroup, RankWork};
use super::moe::{ExpertParallelMoeBlock, FeedForwardOutput, MoeKernelPath, MoeRankInputs, SCHEDULED_ROWS};

/// Deployment choices beyond the DP / EP shape: the kernels attention and MoE use, and each kernel's default candidate backends.
pub struct ServingPath {
    /// How KDA runs under speculative verify; None is plain decoding (one row per decode request).
    pub kda_verify: Option<KdaVerify>,
    /// Its `verify_width` must equal that of kda_verify (1 without it).
    pub dsa: DsaKernelPath,
    pub moe: MoeKernelPath,
    /// KDA layers merge the requests of this many adjacent DP ranks into one group that splits the heads; 1 means each rank runs its own.
    pub kda_group_size: u32,
    /// Compiles the shapes for long prefill chunks split over the ranks: DSA only, or whole layers with DSA. None rejects such chunks.
    pub context_parallel: Option<DsaCpScope>,
    pub backends: BackendDefaults,
}

impl ServingPath {
    /// Plain decoding on the aligned vLLM kernels.
    pub fn decode(quant: Glm53FlashQuant) -> Self {
        // The NVFP4 modular experts take routing selected before the dispatch.
        let fused_moe: &[&'static str] = match quant {
            Glm53FlashQuant::Fp8Block => &["flashinfer_trtllm_fp8_block_sm100"],
            Glm53FlashQuant::Nvfp4 => &["flashinfer_trtllm_routed_sm100"],
        };
        let dsa = DsaKernelPath::default();
        let backends = dsa.eager_torch_calls().into_iter().fold(shared_backends(), |backends, call| backends.call(call, EAGER_TORCH_BACKENDS));
        ServingPath {
            kda_verify: None,
            dsa,
            moe: MoeKernelPath::default(),
            kda_group_size: 1,
            context_parallel: None,
            backends: backends
                .call("dsa.q_absorb", Q_ABSORB_BACKENDS)
                .kind::<GdnCausalConvPrefillSpec>(&["vllm_triton"])
                .kind::<KdaChunkPrefillSpec>(&["vllm_triton"])
                .kind::<Nvfp4FusedMoeSpec>(fused_moe)
                .kind::<MhcFusedPostPreRmsNormSpec>(&["vllm_tilelang"])
                .kind::<DsaPersistentTopkDecodeSpec>(&["vllm_cuda"])
                // vLLM's `top_k_per_row_prefill`.
                .kind::<DsaTopkPrefillSpec>(&["vllm_cuda"]),
        }
    }

    pub fn verify_width(&self) -> u32 {
        self.kda_verify.map_or(1, |verify| verify.width)
    }
}

/// For q_absorb launched on its own (without the quantization).
pub(super) const Q_ABSORB_BACKENDS: &[&str] = &["torch_mla_q_absorb_no_rope"];

/// Candidate backends that do not depend on the deployment. No TP communication; EP all-gather / reduce-scatter instead.
pub(super) fn shared_backends() -> BackendDefaults {
    BackendDefaults::new()
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear_vllm"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, &["deepgemm"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Nvfp4E2m1, &["flashinfer_cutedsl"])
        .kind::<Fp8PerTokenGroupQuantSpec>(&["vllm_cuda"])
        .kind::<Nvfp4QuantSpec>(&["vllm_cuda"])
        .kind::<GemmFp32OutputSpec>(&["torch_cublas"])
        .kind::<ElementwiseSpec>(&["triton"])
        .kind::<RmsNormSpec>(&["vllm_cuda"])
        .kind::<GdnCausalConvDecodeSpec>(&["vllm_triton"])
        .kind::<KdaRecurrentDecodeSpec>(&["vllm_triton"])
        .kind::<MhcPreRmsNormSpec>(&["vllm_tilelang"])
        .kind::<MoeEpAllGatherSpec>(&["vllm_pynccl"])
        .kind::<MoeEpQuantizedAllGatherSpec>(&["vllm_pynccl"])
        .kind::<MoeEpReduceScatterSpec>(&["vllm_pynccl"])
        // The DSA sublayer.
        .kind::<QKvRmsNormSpec>(&["vllm_triton"])
        .call("dsa.v_up", &["torch_mla_v_up_unpadded"])
        .kind::<DsaPagedMqaLogitsDecodeSpec>(&["deepgemm_fp8"])
        // `fp8_fp4_mqa_logits` in the vLLM fork is DeepGEMM's `sm100_mqa_logits`.
        .kind::<DsaMqaLogitsPrefillSpec>(&["deepgemm_fp8"])
        .kind::<DsaSparseMlaAttentionSpec>(&["flashinfer_trtllm_fp8"])
        .kind::<MlaCacheAppendSpec>(&["vllm_cuda"])
        .kind::<DsaSparseIndexRemapSpec>(&["vllm_triton"])
        .kind::<HadamardFp8QuantSpec>(&["vllm_triton"])
        .kind::<StaticFp8QuantSpec>(&["vllm_cuda"])
        .kind::<DsaPooledIndexCacheUpdateSpec>(&["vllm_fork_triton"])
        // KDA's output norm (FLA's `rms_norm_gated(activation="sigmoid")`).
        .kind::<SigmoidGatedRmsNormSpec>(&["vllm_fla_triton"])
        // Exchanges of the KDA groups and of context parallelism.
        .kind::<RowAllGatherSpec>(&["mnnvl_lamport", "mnnvl_pull"])
        .kind::<NcclBroadcastSpec>(&["nccl"])
        .kind::<NcclReduceSpec>(&["nccl"])
        .kind::<RowScatterGatherSpec>(&["nccl"])
        .kind::<KdaCpStateExchangeSpec>(&["symm_mem_tree"])
        .kind::<P2pIntraSpec>(&["nccl"])
}

// ───────────────────────── Layers ─────────────────────────

enum Attention {
    Kda(KdaAttentionBlock),
    Dsa(DsaAttentionBlock),
}

enum Ffn {
    Dense(MlpBlock),
    Moe(ExpertParallelMoeBlock),
}

struct DecoderLayerBlock {
    attention_mhc: MhcBoundary,
    attention: Attention,
    ffn_mhc: MhcBoundary,
    ffn: Ffn,
    /// The batch attention runs on; None is the rank's own batch.
    attention_batch: Option<&'static str>,
    /// Set when this KDA layer merges several ranks into a group that splits the heads.
    kda_group: Option<KdaGroup>,
    /// Set when the deployment compiles context parallelism; with whole-layer splits a KDA layer also has weights with unsplit heads.
    context_parallel: Option<LayerContextParallel>,
}

struct LayerContextParallel {
    exchange: ContextParallelExchange,
    whole_head_kda: Option<KdaAttentionBlock>,
}

/// One DP rank's residual stream [PaddedTokens, hc_mult, hidden], and the last mHC pre's mixing coefficients for the next post (None at
/// first).
#[derive(Clone, Copy)]
struct ResidualState {
    stream: Tensor,
    mix: Option<MhcMix>,
}

impl ResidualState {
    fn mix(&self) -> MhcMix {
        self.mix.expect("上一个子层的 mHC pre 给了混合系数")
    }

    /// When a section is written in two ways, takes the result of the one this iteration runs.
    fn select(predicate: &BatchPredicate, when_true: Self, when_false: Self) -> Self {
        ResidualState { stream: dsl::select(predicate, when_true.stream, when_false.stream, "mhc.residual_stream"), mix: Some(MhcMix::select(predicate, when_true.mix(), when_false.mix())) }
    }
}

impl DecoderLayerBlock {
    /// residual_streams: each DP rank's residual stream; previous_outputs: each rank's FFN output from the previous layer (None at layer
    /// 0). Returns (each rank's stream, each rank's FFN output of this layer).
    fn forward(&self, residual_streams: &[ResidualState], previous_outputs: Option<&[FeedForwardOutput]>) -> (Vec<ResidualState>, Vec<FeedForwardOutput>) {
        let per_rank_results = match (&self.kda_group, &self.context_parallel) {
            (Some(group), _) => self.forward_kda_group(group, residual_streams, previous_outputs),
            (None, Some(LayerContextParallel { exchange, whole_head_kda: None })) if matches!(self.attention, Attention::Dsa(_)) => {
                self.forward_dsa_context_parallel(exchange, residual_streams, previous_outputs)
            }
            _ => self.forward_rank_local(residual_streams, previous_outputs),
        };
        let (residual_streams, feed_forward_results): (Vec<ResidualState>, Vec<RankFeedForwardResult>) = per_rank_results.into_iter().unzip();
        let mut dense_outputs = Vec::new();
        let mut moe_inputs = Vec::new();
        for feed_forward_result in feed_forward_results {
            match feed_forward_result {
                RankFeedForwardResult::DenseOutput(output) => dense_outputs.push(FeedForwardOutput::Whole(output)),
                RankFeedForwardResult::MoeInputs(inputs) => moe_inputs.push(inputs),
            }
        }
        let outputs = match &self.ffn {
            Ffn::Dense(_) => dense_outputs,
            Ffn::Moe(moe) => moe.exchange_and_combine(&moe_inputs),
        };
        (residual_streams, outputs)
    }

    /// One rank before attention: adds the last layer's output to the stream, mixes the input. Returns (stream, input [PaddedTokens,
    /// hidden]).
    fn attention_input(&self, residual: ResidualState, previous_output: Option<FeedForwardOutput>) -> (ResidualState, Tensor) {
        let boundary = &self.attention_mhc;
        let (stream, attention_input, mix) = match previous_output {
            None => {
                let (attention_input, mix) = op::mhc_pre_rms_norm("attn_mhc_pre", residual.stream, boundary);
                (residual.stream, attention_input, mix)
            }
            Some(FeedForwardOutput::Whole(output)) => op::mhc_fused_post_pre_rms_norm("attn_mhc_post_pre", output, residual.stream, residual.mix(), boundary),
            Some(FeedForwardOutput::Addends { routed, shared }) => {
                op::mhc_fused_sum_post_pre_rms_norm("attn_mhc_sum_post_pre", &[routed], shared, residual.stream, residual.mix(), boundary)
            }
        };
        (ResidualState { stream, mix: Some(mix) }, attention_input)
    }

    /// Attention itself, on its batch, over the real rows [Tokens, hidden].
    fn attend(&self, hidden: Tensor) -> Tensor {
        match &self.attention {
            // A rank with only whole-layer split segments and no KDA work of its own writes zero here.
            Attention::Kda(attention) if self.context_parallel.is_some() => dsl::when(&context_parallel::has_own_kda_rows(), || attention.forward(hidden)),
            Attention::Kda(attention) => attention.forward(hidden),
            Attention::Dsa(attention) => attention.forward(hidden),
        }
    }

    /// One rank after attention: to the end of the dense FFN, or up to the MoE's aux window.
    fn feed_forward(&self, attended: Tensor, residual: ResidualState) -> (ResidualState, RankFeedForwardResult) {
        let (stream, ffn_input, mix) = op::mhc_fused_post_pre_rms_norm("ffn_mhc_post_pre", attended, residual.stream, residual.mix(), &self.ffn_mhc);
        let ffn = match &self.ffn {
            Ffn::Dense(mlp) => RankFeedForwardResult::DenseOutput(mlp.forward(ffn_input)),
            Ffn::Moe(moe) => RankFeedForwardResult::MoeInputs(moe.before_exchange(ffn_input)),
        };
        (ResidualState { stream, mix: Some(mix) }, ffn)
    }

    /// Each rank runs its own attention: from the attention sublayer through the FFN's rank-local part is one section.
    fn forward_rank_local(&self, residual_streams: &[ResidualState], previous_outputs: Option<&[FeedForwardOutput]>) -> Vec<(ResidualState, RankFeedForwardResult)> {
        let data_parallel_size = residual_streams.len() as u32;
        let (attention_inputs, results): (Vec<Tensor>, Vec<_>) = dsl::per_rank_with_local_batch(data_parallel_size, |rank| {
            let index = rank as usize;
            let (residual_stream, attention_input) = self.attention_input(residual_streams[index], previous_outputs.map(|outputs| outputs[index]));
            // Attention is outside the CUDA graph and reads the rank's real rows (1 decode token on a dummy rank); its output is padded
            // again.
            let unpadded_attention_input = dsl::view_with_rows(attention_input, RowCountSource::Tokens, "attention_input");
            let attended = match self.attention_batch {
                Some(batch) => dsl::on_batch(batch, || self.attend(unpadded_attention_input)),
                None => self.attend(unpadded_attention_input),
            };
            let attended = dsl::view_with_rows(attended, RowCountSource::PaddedTokens, "attention_output");
            (attention_input, self.feed_forward(attended, residual_stream))
        }).into_iter().unzip();
        self.kda_segments(&attention_inputs);
        results
    }

    /// A KDA layer with grouped ranks: each rank mixes its input → each group gathers, splits the heads, scatters back → each rank's FFN.
    fn forward_kda_group(&self, group: &KdaGroup, residual_streams: &[ResidualState], previous_outputs: Option<&[FeedForwardOutput]>) -> Vec<(ResidualState, RankFeedForwardResult)> {
        let data_parallel_size = residual_streams.len() as u32;
        let (residual_streams, attention_inputs): (Vec<ResidualState>, Vec<Tensor>) = dsl::per_rank_with_local_batch(data_parallel_size, |rank| {
            self.attention_input(residual_streams[rank as usize], previous_outputs.map(|outputs| outputs[rank as usize]))
        }).into_iter().unzip();
        let attended = group.forward(&attention_inputs, |hidden| self.attend(hidden));
        self.kda_segments(&attention_inputs);
        dsl::per_rank_with_local_batch(data_parallel_size, |rank| self.feed_forward(attended[rank as usize], residual_streams[rank as usize]))
    }

    /// This KDA layer's part of the whole-layer split chunks.
    fn kda_segments(&self, attention_inputs: &[Tensor]) {
        if let Some(LayerContextParallel { exchange, whole_head_kda: Some(whole_heads) }) = &self.context_parallel {
            exchange.kda_segments(attention_inputs, whole_heads);
        }
    }

    /// A DSA layer's two paths: each rank on its own without split chunks; with them, syncs before and after DSA cut the rank's work into
    /// three.
    fn forward_dsa_context_parallel(&self, exchange: &ContextParallelExchange, residual_streams: &[ResidualState], previous_outputs: Option<&[FeedForwardOutput]>)
        -> Vec<(ResidualState, RankFeedForwardResult)> {
        let split = context_parallel::has_chunks();
        let rank_local = dsl::when(&split.negated(), || self.forward_rank_local(residual_streams, previous_outputs));
        let data_parallel_size = residual_streams.len() as u32;
        let across_ranks = dsl::when(&split, || {
            let (residual_streams, attention_inputs): (Vec<ResidualState>, Vec<Tensor>) = dsl::per_rank_with_local_batch(data_parallel_size, |rank| {
                self.attention_input(residual_streams[rank as usize], previous_outputs.map(|outputs| outputs[rank as usize]))
            }).into_iter().unzip();
            let attended = exchange.dsa(&attention_inputs, |hidden| self.attend(hidden));
            dsl::per_rank_with_local_batch(data_parallel_size, |rank| self.feed_forward(attended[rank as usize], residual_streams[rank as usize]))
        });
        across_ranks.into_iter().zip(rank_local)
            .map(|((split_residual, across_ranks), (local_residual, rank_local))| {
                (ResidualState::select(&split, split_residual, local_residual), RankFeedForwardResult::select(&split, across_ranks, rank_local))
            })
            .collect()
    }
}

/// One rank's FFN state at the end of its rank-local section.
enum RankFeedForwardResult {
    /// The dense FFN is finished.
    DenseOutput(Tensor),
    /// The MoE stops before the aux window (the gate, with the shared expert on the aux stream).
    MoeInputs(MoeRankInputs),
}

impl RankFeedForwardResult {
    fn select(predicate: &BatchPredicate, when_true: Self, when_false: Self) -> Self {
        match (when_true, when_false) {
            (Self::DenseOutput(when_true), Self::DenseOutput(when_false)) => Self::DenseOutput(dsl::select(predicate, when_true, when_false, "dense_ffn.selected")),
            (Self::MoeInputs(when_true), Self::MoeInputs(when_false)) => Self::MoeInputs(MoeRankInputs::select(predicate, when_true, when_false)),
            _ => unreachable!("同一层的 FFN 只有一种"),
        }
    }
}

// ───────────────────────── Model ─────────────────────────

/// Attention's batch inside a rank's batch under speculative verify: one-token appends also get verify_width rows, so it can exceed the
/// scheduled rows.
pub(super) const ATTENTION_BATCH: &str = "attention";
/// Rows that need logits under speculative verify: one per prefill request, all verify rows of each decode request.
pub(super) const LOGITS_ROWS: &str = "logits";

/// The target forward's outputs, one per DP rank.
pub(super) struct TargetOutputs {
    /// [PaddedTokens, hidden], after the final norm.
    pub(super) hidden: Vec<Tensor>,
    pub(super) logits: Vec<Tensor>,
}

pub(super) struct Glm53FlashDpEp {
    dp_size: u32,
    embedding: Tensor,
    layers: Vec<DecoderLayerBlock>,
    final_norm: Tensor,
    lm_head: Tensor,
    hidden: Dim,
    hc_mult: Dim,
    rms_norm_eps: Option<f64>,
    /// Rows of lm_head: one per request in plain decoding.
    logits_rows: RowCountSource,
    /// With context parallelism compiled: the caches broadcast at the start of the forward.
    prefix_broadcast: Option<(ContextParallelExchange, Vec<KvCachePart>)>,
}

impl Glm53FlashDpEp {
    pub(super) fn new(model: &Glm53FlashModelCfg, parallel: &Glm53FlashDpAttnEpParallel, demand: &ExpertDemand, constants: &ConfigConstants, path: &ServingPath) -> Self {
        assert_eq!(path.dsa.verify_width, path.verify_width(), "DSA 和 KDA 的验证宽度不同");
        let dp_size = u32::from(parallel.dp_size);
        assert!(dp_size >= 2 && model.n_routed_experts % dp_size == 0, "DP {dp_size} 至少为 2 且整除 {} 个专家", model.n_routed_experts);
        // The rank-local sublayers are all TP 1, so attention is described by a TP deployment with tp_size 1.
        let rank_local = Glm53FlashVllmParallel {
            tp_size: 1,
            enable_expert_parallel: true,
            max_model_len: parallel.max_model_len,
            gpu_name: parallel.gpu_name.clone(),
            cudagraph_capture_sizes: parallel.cudagraph_capture_sizes.clone(),
            kernel_path: parallel.kernel_path.clone(),
        };
        let tensor_parallel_size = Dim::param("tp", 1);
        let hidden = Dim::param("hidden", model.hidden);
        let hc_mult = Dim::param("hc_mult", model.hc_mult);
        let (dense_precision, shared_precision, routed_precision) = match model.quant {
            Glm53FlashQuant::Fp8Block => (WeightPrecision::Fp8Block, WeightPrecision::Fp8Block, WeightPrecision::Fp8Block),
            Glm53FlashQuant::Nvfp4 => (WeightPrecision::Nvfp4, WeightPrecision::Bf16, WeightPrecision::Nvfp4),
        };
        let moe_intermediate = Dim::param("moe_intermediate", model.moe_intermediate_size);
        let routing = ExpertRouting {
            num_experts: Dim::param("routed_experts", model.n_routed_experts),
            top_k: model.num_experts_per_tok,
            n_group: model.n_group,
            topk_group: model.topk_group,
            scaling_numerator: model.routed_scaling.0,
            scaling_denominator: model.routed_scaling.1,
            method: "deepseek_v3".to_string(),
            demand: demand.clone(),
            gated_activation: None,
            extra_token_points: Vec::new(),
            rule: constants.routing.clone(),
            swiglu_limit: constants.swiglu_limit,
        };
        let context_parallel_exchange = || ContextParallelExchange { rank_count: dp_size, rank_token_budget: path.moe.rank_token_budget };
        let strided_qkv = !parallel.kernel_path.kda_qkv_copies;
        let kda_group_size = Dim::param("kda_group", path.kda_group_size);
        let layers = (0..model.num_layers)
            .map(|layer| {
                let index = layer as usize;
                let attention = if model.is_kda(layer) {
                    Attention::Kda(if path.kda_group_size > 1 {
                        KdaAttentionBlock::sharing_requests(index, model, &kda_group_size, path.kda_verify, strided_qkv, constants)
                    } else {
                        KdaAttentionBlock::with_verify(index, model, &tensor_parallel_size, path.kda_verify, strided_qkv, constants)
                    })
                } else {
                    Attention::Dsa(DsaAttentionBlock::with_kernel_path(index, model, &rank_local, path.dsa))
                };
                let ffn = if model.is_dense(layer) {
                    Ffn::Dense(MlpBlock::new(index, "dense_ffn", &hidden, Dim::param("intermediate", model.intermediate_size), dense_precision, constants.swiglu_limit))
                } else {
                    Ffn::Moe(ExpertParallelMoeBlock::new(index, &hidden, dp_size, routing.clone(), &moe_intermediate,
                        model.n_shared_experts, routed_precision, shared_precision, path.moe))
                };
                let whole_head_kda = match &attention {
                    Attention::Kda(attention) if path.context_parallel == Some(DsaCpScope::Layer) => Some(attention.whole_heads(index, model, constants)),
                    _ => None,
                };
                let [attention_mhc, ffn_mhc] = declare_layer_mhc(index, &hc_mult, &hidden, constants);
                DecoderLayerBlock {
                    attention_mhc,
                    ffn_mhc,
                    kda_group: (model.is_kda(layer) && path.kda_group_size > 1).then(|| KdaGroup::new(path.kda_group_size, path.moe.rank_token_budget)),
                    attention,
                    ffn,
                    attention_batch: path.kda_verify.map(|_| ATTENTION_BATCH),
                    context_parallel: path.context_parallel.map(|_| LayerContextParallel { exchange: context_parallel_exchange(), whole_head_kda }),
                }
            })
            .collect();
        let mut network = Glm53FlashDpEp {
            dp_size,
            embedding: dsl::parameter("embedding.weight", vec![Dim::param("vocab", model.vocab_size), hidden.clone()], DType::Bf16),
            layers,
            final_norm: dsl::parameter("final_norm.weight", vec![hidden.clone()], DType::Bf16),
            lm_head: dsl::parameter("lm_head.weight", vec![Dim::param("vocab", model.vocab_size), hidden.clone()], DType::Bf16),
            hidden,
            hc_mult,
            rms_norm_eps: constants.rms_norm_eps,
            logits_rows: if path.kda_verify.is_some() { RowCountSource::Named(LOGITS_ROWS) } else { RowCountSource::Requests },
            prefix_broadcast: None,
        };
        if path.context_parallel.is_some() {
            let parts = network.dsa_copy_layout(&network.kv_cache_layout(model)).parts;
            network.prefix_broadcast = Some((context_parallel_exchange(), parts));
        }
        network
    }

    /// The cache a rank needs to run another rank's segments: the DSA parts.
    pub(super) fn dsa_copy_layout(&self, layout: &KvCacheLayout) -> KvCacheLayout {
        layout.parts.iter().filter(|part| DSA_COPY_PARTS.contains(&part.name))
            .fold(KvCacheLayout::new().with_engine(layout.engine), |copy, part| copy.with_part(part.clone()))
    }

    pub(super) fn dp_size(&self) -> u32 {
        self.dp_size
    }

    /// The KDA layers, in layer order.
    pub(super) fn kda_layers(&self) -> Vec<&KdaAttentionBlock> {
        self.layers.iter().filter_map(|layer| match &layer.attention {
            Attention::Kda(attention) => Some(attention),
            Attention::Dsa(_) => None,
        }).collect()
    }

    /// A single DSA sublayer (all layers are the same): its time is used to balance the ranks' load when a chunk is split.
    #[program("dsa_layer")]
    pub(super) fn dsa_layer(&self) {
        let hidden = dsl::input_port("hidden", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(self.hidden.clone())], DType::Bf16, false);
        let attention = self.layers.iter().find_map(|layer| match &layer.attention {
            Attention::Dsa(attention) => Some(attention),
            Attention::Kda(_) => None,
        }).expect("模型有 DSA 层");
        dsl::output_port("attended", vec![attention.forward(hidden)]);
    }

    /// A request's cache is only on its own rank: the TP 1 layout (all 64 heads).
    pub(super) fn kv_cache_layout(&self, model: &Glm53FlashModelCfg) -> KvCacheLayout {
        let (state_bytes, state_precision, states_per_request) = self.kda_layers().first()
            .map_or((0, KvPrecision::FP32, 1), |layer| (layer.state_bytes_per_request(), layer.state_precision(), layer.states_per_request()));
        let dsa_layers = model.num_dsa_layers();
        let kda_layers = model.kda_layers.len() as u32;
        hybrid_kv_cache_layout(model, state_bytes, state_precision, dsa_layers, kda_layers, kda_layers.div_ceil(dsa_layers.max(1)), states_per_request,
            hybrid_block_tokens(state_bytes, u64::from(model.kv_lora_rank)), 1)
    }

    #[program("forward")]
    fn forward(&self) {
        dsl::output_port("logits", self.forward_ranks().logits);
    }

    /// The whole forward; a speculative deployment's program appends the commit and the draft.
    pub(super) fn forward_ranks(&self) -> TargetOutputs {
        // Each rank looks up the full vocab (TP 1, no all-reduce) and expands to the mHC streams.
        let mut residual_streams = dsl::per_rank_with_local_batch(self.dp_size, |rank| {
            // Sim's DType has no 32-bit integer; token ids are not priced, so Fp32 stands for their 4 bytes each.
            let token_ids = dsl::input_port(&format!("token_ids.dp_rank{rank}"), vec![Extent::BatchRows(RowCountSource::PaddedTokens)], DType::Fp32, false);
            let embedded = op::embedding("embedding", token_ids, self.embedding);
            ResidualState { stream: op::copy_streams("hc_expand", embedded, self.hc_mult.clone()), mix: None }
        });
        if let Some((exchange, parts)) = &self.prefix_broadcast {
            exchange.broadcast_prefixes(parts);
        }
        let mut previous_outputs: Option<Vec<FeedForwardOutput>> = None;
        for (index, layer) in self.layers.iter().enumerate() {
            let (next_residual_streams, outputs) = dsl::in_layer(index, || layer.forward(&residual_streams, previous_outputs.as_deref()));
            residual_streams = next_residual_streams;
            previous_outputs = Some(outputs);
        }
        let previous_outputs = previous_outputs.expect("至少一层");
        // A dummy rank has no requests: lm_head writes zero (its Input has m=0).
        let has_requests = BatchPredicate::row_count_at_most(self.logits_rows, 0).negated();
        let (hidden, logits) = dsl::per_rank_with_local_batch(self.dp_size, |rank| {
            let index = rank as usize;
            let residual = residual_streams[index];
            let residual_stream = match previous_outputs[index] {
                FeedForwardOutput::Whole(output) => op::mhc_terminal_post("final_mhc_post", output, residual.stream, residual.mix(), MHC_STREAM_UPDATE),
                FeedForwardOutput::Addends { routed, shared } => op::mhc_terminal_sum_post("final_mhc_post", &[routed], shared, residual.stream, residual.mix(), MHC_STREAM_UPDATE),
            };
            let contracted = op::mean_of_streams("hc_contract_mean", residual_stream);
            let normed = op::rms_norm("final_norm", contracted, self.final_norm, self.rms_norm_eps);
            let last_tokens = dsl::view_with_rows(normed, self.logits_rows, "last_tokens");
            let logits = dsl::when(&has_requests, || op::gemm("lm_head", last_tokens, self.lm_head.transposed(), GemmOutput::New));
            (normed, logits)
        }).into_iter().unzip();
        TargetOutputs { hidden, logits }
    }
}

// ───────────────────────── Sim interface ─────────────────────────

pub struct UnisonGlm53FlashDpEpModel {
    pub name: String,
    pub dp_size: u16,
    max_model_len: u32,
    cudagraph_capture_sizes: Vec<u32>,
    kv_cache_layout: KvCacheLayout,
    /// The deployment's weight layout (set by `unison::deployment`); only for reports, not for timing.
    pub weight_layout: Option<WeightLayout>,
    forward: CompiledProgram,
}

pub fn build(model_name: String, model: &Glm53FlashModelCfg, parallel: &Glm53FlashDpAttnEpParallel, demand: &ExpertDemand, constants: &ConfigConstants, folding: LayerFolding,
    bridge: &PerfApiBridge) -> Result<UnisonGlm53FlashDpEpModel, BuildError> {
    check_deployment(&model_name, model, parallel)?;
    let path = ServingPath::decode(model.quant);
    let mut kv_cache_layout = None;
    let recording = dsl::record(&parallel.gpu_name, || {
        let network = Glm53FlashDpEp::new(model, parallel, demand, constants, &path);
        kv_cache_layout = Some(network.kv_cache_layout(model));
        network.forward();
    });
    let forward = CompiledProgram::build(&recording, "forward", &model_name, folding, &with_strided_copy_backends(path.backends.clone(), &recording), bridge)?;
    Ok(UnisonGlm53FlashDpEpModel {
        name: model_name,
        dp_size: parallel.dp_size,
        max_model_len: parallel.max_model_len,
        cudagraph_capture_sizes: sorted_capture_sizes(parallel),
        kv_cache_layout: kv_cache_layout.expect("录制时算好"),
        weight_layout: None,
        forward,
    })
}

pub(super) fn check_deployment(model_name: &str, model: &Glm53FlashModelCfg, parallel: &Glm53FlashDpAttnEpParallel) -> Result<(), BuildError> {
    // ServingPath sets these; a value given in `parallel` is a wiring error and must not be ignored silently.
    let layout = Glm53FlashDpAttnEpParallel::new(parallel.dp_size, parallel.max_model_len, String::new(), Vec::new(), Default::default());
    let chosen = |parallel: &Glm53FlashDpAttnEpParallel| (parallel.expert_exchange, parallel.kda_tp_gpus, parallel.rank_token_budget, parallel.kda_gate_b_merged,
        parallel.router_gate_once, parallel.moe_input_copy, parallel.moe_combine_add_in_mhc_post, (parallel.dsa_context_parallel, parallel.layer_context_parallel),
        parallel.mhc_fused_saving_us, parallel.moe_shared_overlap);
    if chosen(parallel) != chosen(&layout) {
        return Err(BuildError::InvalidProgram { program: model_name.to_string(), reason: format!("kernel and layout choices are set on the serving path, not on the parallel layout: {parallel:?}") });
    }
    let dp_size = u32::from(parallel.dp_size);
    if dp_size >= 2 && model.n_routed_experts % dp_size == 0 {
        return Ok(());
    }
    Err(BuildError::InvalidProgram {
        program: model_name.to_string(),
        reason: format!("DP {dp_size} must be at least 2 and divide {} routed experts", model.n_routed_experts),
    })
}

pub(super) fn sorted_capture_sizes(parallel: &Glm53FlashDpAttnEpParallel) -> Vec<u32> {
    let mut sizes = parallel.cudagraph_capture_sizes.clone();
    sizes.sort_unstable();
    sizes.dedup();
    sizes
}

/// Checks one iteration's input.
pub(super) fn check(input: &UnifiedArchInput, dp_size: u16, max_model_len: u32, verify_width: u32) -> Result<(), String> {
    let data_parallel_size = usize::from(dp_size);
    if input.groups.len() != data_parallel_size {
        return Err(format!("expected {data_parallel_size} attention-DP groups, got {}", input.groups.len()));
    }
    if input.tokens_per_source_rank.len() != data_parallel_size {
        return Err(format!("expected {data_parallel_size} EP source-rank token counts, got {}", input.tokens_per_source_rank.len()));
    }
    for (rank, group) in input.groups.iter().enumerate() {
        let mut prefill_tokens = 0_u32;
        for (request, &(prefix_tokens, appended_tokens)) in group.prefill_chunk_pairs.iter().enumerate() {
            if appended_tokens == 0 {
                return Err(format!("rank {rank} prefill request {request} append must be nonzero"));
            }
            let context = prefix_tokens.checked_add(appended_tokens).ok_or_else(|| format!("rank {rank} prefill request {request} overflows u32"))?;
            if context > max_model_len {
                return Err(format!("rank {rank} prefill request {request} context {context} exceeds max_model_len {max_model_len}"));
            }
            prefill_tokens = prefill_tokens.checked_add(appended_tokens).ok_or("prefill token sum overflows u32")?;
        }
        if group.prefill_tokens != prefill_tokens {
            return Err(format!("rank {rank} prefill_tokens {} must equal append sum {prefill_tokens}", group.prefill_tokens));
        }
        for (request, &context) in group.decode_kv_lens.iter().enumerate() {
            if !(verify_width..=max_model_len).contains(&context) {
                return Err(format!("rank {rank} decode request {request} context {context} must be in {verify_width}..={max_model_len}"));
            }
        }
        let decode_tokens = group.decode_kv_lens.len() as u32 * verify_width;
        if group.decode_tokens != decode_tokens {
            return Err(format!("rank {rank} decode_tokens {} must equal decode_kv_lens length x verify width {verify_width}", group.decode_tokens));
        }
        let total = prefill_tokens + decode_tokens;
        if group.batch_tokens != total || input.tokens_per_source_rank[rank] != total {
            return Err(format!("rank {rank} batch_tokens {} and source-rank tokens {} must equal prefill+decode {total}",
                group.batch_tokens, input.tokens_per_source_rank[rank]));
        }
    }
    if input.groups.iter().all(|group| group.request_count() == 0) {
        return Err("an iteration must carry at least one token".into());
    }
    Ok(())
}

impl UnisonGlm53FlashDpEpModel {
    pub fn forward_program(&self) -> &CompiledProgram {
        &self.forward
    }

    /// The ranks' batches. A rank without requests gets a dummy batch (one decode token at KV length 1, no request to sample); when the
    /// busiest rank fits the largest capture size all ranks pad to the same graph size, otherwise they run eager with their real rows.
    pub(super) fn iteration_batch(&self, input: &UnifiedArchInput) -> IterationBatch {
        check(input, self.dp_size, self.max_model_len, 1).unwrap_or_else(|reason| panic!("invalid GLM-5.3 DP input: {reason}"));
        let rank_batches = input.groups.iter()
            .map(|group| match group.batch_tokens {
                0 => IterationBatch { token_count: 1, padded_token_count: 1, request_count: 0, decode_requests: vec![DecodeRequest::single(1)], ..IterationBatch::default() },
                _ => IterationBatch::from_group(group).with_short_appends_as_decodes(),
            })
            .collect();
        IterationBatch::from_rank_batches(coordinate_graphs(rank_batches, &self.cudagraph_capture_sizes))
    }
}

/// One CUDA graph for all ranks: if the busiest rank fits the largest capture size, all pad to the same graph size, otherwise all run eager
/// with their real rows. If it fits and every rank is pure decode, the full graph is replayed.
fn coordinate_graphs(mut rank_batches: Vec<IterationBatch>, capture_sizes: &[u32]) -> Vec<IterationBatch> {
    let busiest = rank_batches.iter().map(|rank_batch| rank_batch.padded_token_count).max().unwrap_or(1);
    let fits = fits_capture(capture_sizes, busiest);
    let replays_full_graph = fits && rank_batches.iter().all(IterationBatch::is_pure_decode);
    for rank_batch in &mut rank_batches {
        rank_batch.replays_full_graph = replays_full_graph;
        if fits {
            rank_batch.padded_token_count = graph_padded_tokens(capture_sizes, busiest);
        }
    }
    rank_batches
}

/// The ranks' batches for speculative verify, verify_width rows per decode request. A rank's rows are the scheduled ones (an empty rank
/// runs a dummy request); attention's rows are separate, in [`ATTENTION_BATCH`]. context_parallel: split chunks are compiled.
pub(super) fn verify_rank_batches(input: &SpeculativeArchInput, verify_width: u32, capture_sizes: &[u32], context_parallel: bool) -> Vec<IterationBatch> {
    let work: Vec<RankWork> = (0..input.groups.len()).map(|rank| RankWork::new(input, rank)).collect();
    let rank_batches = input.groups.iter().zip(&work)
        .map(|(group, work)| {
            let mut rank_batch = own_attention_batch(work, group.decode_requests.iter().map(|request| request.kv_len), verify_width);
            let scheduled = work.prefill_chunk_pairs.iter().map(|&(_, appended)| appended).chain(work.segment_tokens.iter().copied()).sum::<u32>() + group.decode_tokens;
            rank_batch.token_count = scheduled.max(verify_width);
            rank_batch.padded_token_count = rank_batch.token_count;
            rank_batch.request_count = group.request_count();
            rank_batch.with_row_count(SCHEDULED_ROWS, scheduled)
        })
        .collect();
    coordinate_graphs(rank_batches, capture_sizes).into_iter().zip(&input.groups).zip(&work).enumerate()
        .map(|(rank, ((mut rank_batch, group), work))| {
            // With a split chunk some rank runs prefill rows, so the full graph cannot be replayed.
            rank_batch.replays_full_graph &= input.dsa_cp.is_empty();
            let attention = own_attention_batch(work, group.decode_requests.iter().map(|request| request.kv_len), verify_width);
            let mut attention = kda_verify_batch(IterationBatch { replays_full_graph: rank_batch.replays_full_graph, ..attention });
            if context_parallel {
                rank_batch = context_parallel::with_context_parallel(rank_batch, &attention, input, rank, work, verify_width);
                attention = context_parallel::mark_own_kda_rows(attention, work, group.decode_requests.len());
            }
            rank_batch
                .with_named_batch(ATTENTION_BATCH, attention)
                .with_row_count(LOGITS_ROWS, group.prefill_chunk_pairs.len() as u32 + group.decode_requests.len() as u32 * verify_width)
        })
        .collect()
}

/// A rank's own attention requests: one-token appends to a prefix join the decodes; without any request, one dummy decode.
fn own_attention_batch(work: &RankWork, decode_kv_lens: impl Iterator<Item = u32>, verify_width: u32) -> IterationBatch {
    let (prefill_chunk_pairs, appended_contexts) = split_short_appends(&work.prefill_chunk_pairs);
    let mut contexts: Vec<u32> = decode_kv_lens.chain(appended_contexts).collect();
    if prefill_chunk_pairs.is_empty() && contexts.is_empty() {
        contexts.push(verify_width);
    }
    verify_attention_batch(prefill_chunk_pairs, contexts.into_iter(), verify_width)
}

/// verify_width rows per decode request; a context shorter than verify_width counts as verify_width.
pub(super) fn verify_attention_batch(prefill_chunk_pairs: Vec<(u32, u32)>, decode_kv_lens: impl Iterator<Item = u32>, verify_width: u32) -> IterationBatch {
    let decode_requests: Vec<DecodeRequest> = decode_kv_lens
        .map(|context| DecodeRequest { kv_len: context.max(verify_width), query_len: verify_width, committed_rows: 1 })
        .collect();
    let mut batch = IterationBatch { request_count: (prefill_chunk_pairs.len() + decode_requests.len()) as u32, prefill_chunk_pairs, decode_requests, ..IterationBatch::default() };
    batch.token_count = batch.prefill_token_count() + batch.decode_row_count();
    batch.padded_token_count = batch.token_count;
    batch
}

impl IterwiseUnifiedModel for UnisonGlm53FlashDpEpModel {
    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        check(batch, self.dp_size, self.max_model_len, 1)
    }

    /// One request's cache on its DP rank: the KV of the DSA layers and the state of the KDA layers' 64 heads.
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn weight_layout(&self) -> Option<WeightLayout> {
        self.weight_layout.clone()
    }

    /// The kpool DSA's top-k cap makes the necessary work vary with each request's context.
    fn logs_decode_kv_lens(&self) -> bool {
        true
    }

    fn gpus_per_replica(&self) -> u16 {
        self.dp_size
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.dp_size
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }

    fn eval_iter(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.iteration_batch(batch), slots, scratch)
    }

    fn eval_iter_with_inputs(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.forward.eval_with_inputs(&self.iteration_batch(batch), slots, scratch, inputs)
    }
}

/// Checks against the golden files. Folding and slot names may differ, so comparison is by (L1 kind, config values): each group's slot
/// count (times its outer Scales) and time/flops/bytes totals, and the iteration's total.
#[cfg(test)]
pub(super) mod tests {
    use std::path::Path;

    use super::*;
    use crate::contract::ArchGroupInput;
    use crate::arch::glm53_flash_vllm_fp8_dp_attn_ep_moe as original;
    use crate::timing::routing::RoutingDistribution;
    use crate::timing::{CostNode, CostTree};
    use crate::unison::model::arch_comparison::{hub_file, iterwise_answers, Evaluated};
    use crate::unison::model::golden::Golden;

    pub(in super::super) fn model_cfg(name: &str) -> Glm53FlashModelCfg {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("model/config/{name}.json"));
        Glm53FlashModelCfg::from_json(&path).unwrap()
    }

    /// The CUDA graph capture sizes of the public preset.
    pub(in super::super) fn capture_sizes() -> Vec<u32> {
        let mut sizes = vec![1, 2, 4];
        sizes.extend((8..=256).step_by(8));
        sizes.extend((272..=2048).step_by(16));
        sizes
    }

    fn parallel(dp_size: u16) -> Glm53FlashDpAttnEpParallel {
        Glm53FlashDpAttnEpParallel::new(dp_size, 131072, "NVIDIA B200".into(), capture_sizes(), Default::default())
    }

    /// The balanced_c32 routing corpus of the public preset.
    pub(in super::super) fn corpus_path() -> String {
        hub_file("c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/glm53_flash_fp8/vllm/balanced_c32/capture/20260924/manifest.json")
    }

    /// Metric tests use the corpus (profile.db's rows were sampled from it), structure tests a uniform distribution.
    pub(in super::super) fn demand(model: &Glm53FlashModelCfg, verify_tokens: u32, uses_corpus: bool) -> ExpertDemand {
        if !uses_corpus {
            return ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
        }
        ExpertDemand::corpus(&corpus_path(), verify_tokens, 0..model.num_moe_layers() as usize).unwrap()
    }

    /// (checkpoint, dp).
    const DEPLOYMENTS: [(&str, u16); 3] = [("glm53_flash", 4), ("glm53_flash", 8), ("glm53_flash_nvfp4", 4)];

    const FOLDINGS: [LayerFolding; 2] = [LayerFolding::AdjacentIdentical, LayerFolding::AllIdentical];

    fn build_both(checkpoint: &str, dp_size: u16, folding: LayerFolding, uses_corpus: bool, bridge: &PerfApiBridge)
        -> (original::Glm53FlashDpAttnEpModel, UnisonGlm53FlashDpEpModel) {
        let model = model_cfg(checkpoint);
        let parallel = parallel(dp_size);
        let demand = demand(&model, 1, uses_corpus);
        let configs = original::build_configs(&model, &parallel, &demand).unwrap();
        let before = original::build("glm".to_string(), original::resolve_configs(&configs), bridge).unwrap();
        let after = build("glm".to_string(), &model, &parallel, &demand, &ConfigConstants::default(), folding, bridge).unwrap();
        (before, after)
    }

    /// Slots of the main-stream section (gate → quantize → dispatch → experts → combine), compiled twice per MoE layer group.
    struct MainStreamCopies {
        /// The copy inside the window, beside the aux stream's shared expert.
        beside_shared: Vec<usize>,
        /// The shared expert on the aux stream of the same window.
        aux_stream_shared: Vec<usize>,
        /// The copy outside the window, priced when no rank uses the aux stream.
        alone: Vec<usize>,
    }

    /// Finds the two copies by structure: the next sibling of `Parallel[main stream, shared expert]` is the copy alone. Their tree shapes
    /// and each slot's (name, kind, config) must be identical, otherwise this fails.
    fn main_stream_copies(tree: &CostTree) -> Vec<MainStreamCopies> {
        fn unlabeled(node: &CostNode) -> &CostNode {
            match node {
                CostNode::Labeled { child, .. } => unlabeled(child),
                other => other,
            }
        }
        fn leaves(node: &CostNode, slots: &mut Vec<usize>) {
            match node {
                CostNode::Leaf(slot) => slots.push(*slot),
                CostNode::Sum(children) | CostNode::Max { children, .. } | CostNode::Parallel { children, .. } => children.iter().for_each(|child| leaves(child, slots)),
                CostNode::Scale { child, .. } | CostNode::Labeled { child, .. } => leaves(child, slots),
            }
        }
        /// The tree shape without labels, each leaf written as (name, kind, config).
        fn shape(tree: &CostTree, node: &CostNode) -> String {
            let list = |children: &[CostNode]| children.iter().map(|child| shape(tree, child)).collect::<Vec<_>>().join(", ");
            match node {
                CostNode::Leaf(slot) => format!("{:?}", tree.slots[*slot]),
                CostNode::Sum(children) => format!("Sum[{}]", list(children)),
                CostNode::Max { overlap, children } => format!("Max{overlap}[{}]", list(children)),
                CostNode::Parallel { overlap, children } => format!("Parallel{overlap}[{}]", list(children)),
                CostNode::Scale { n, child } => format!("Scale{n}[{}]", shape(tree, child)),
                CostNode::Labeled { child, .. } => shape(tree, child),
            }
        }
        fn slots_of(node: &CostNode) -> Vec<usize> {
            let mut slots = Vec::new();
            leaves(node, &mut slots);
            slots
        }
        fn walk(tree: &CostTree, node: &CostNode, found: &mut Vec<MainStreamCopies>) {
            match node {
                CostNode::Leaf(_) => {}
                CostNode::Scale { child, .. } | CostNode::Labeled { child, .. } => walk(tree, child, found),
                CostNode::Max { children, .. } | CostNode::Parallel { children, .. } => children.iter().for_each(|child| walk(tree, child, found)),
                CostNode::Sum(children) => {
                    for (index, child) in children.iter().enumerate() {
                        if let CostNode::Parallel { children: streams, .. } = unlabeled(child) {
                            let [beside_shared, aux_stream_shared] = streams.as_slice() else { panic!("窗口应有两路，实际 {}", streams.len()) };
                            let alone = children.get(index + 1).expect("窗口后面应有单独的那份");
                            assert_eq!(shape(tree, beside_shared), shape(tree, alone), "两份主 stream 不同");
                            found.push(MainStreamCopies { beside_shared: slots_of(beside_shared), aux_stream_shared: slots_of(aux_stream_shared), alone: slots_of(alone) });
                        }
                        walk(tree, child, found);
                    }
                }
            }
        }
        let mut found = Vec::new();
        walk(tree, &tree.root, &mut found);
        found
    }

    /// `original`'s tree with the MoE main stream's lone copy counted 0 times: the copies are identical slot by slot
    /// ([`main_stream_copies`] checks) and exactly one is priced per iteration ([`compare_batch`] checks), while the DSL records one. Other
    /// differences still fail.
    fn with_one_main_stream(tree: &CostTree) -> CostTree {
        fn walk(node: &CostNode, alone: &std::collections::BTreeSet<usize>) -> CostNode {
            let list = |children: &[CostNode]| children.iter().map(|child| walk(child, alone)).collect::<Vec<_>>();
            match node {
                CostNode::Leaf(slot) if alone.contains(slot) => CostNode::Scale { n: 0, child: Box::new(CostNode::Leaf(*slot)) },
                CostNode::Leaf(slot) => CostNode::Leaf(*slot),
                CostNode::Sum(children) => CostNode::Sum(list(children)),
                CostNode::Max { overlap, children } => CostNode::Max { overlap: *overlap, children: list(children) },
                CostNode::Parallel { overlap, children } => CostNode::Parallel { overlap: *overlap, children: list(children) },
                CostNode::Scale { n, child } => CostNode::Scale { n: *n, child: Box::new(walk(child, alone)) },
                CostNode::Labeled { child, .. } => walk(child, alone),
            }
        }
        let copies = main_stream_copies(tree);
        assert!(!copies.is_empty(), "原 arch 应有编了两份的主 stream");
        CostTree { root: walk(&tree.root, &copies.into_iter().flat_map(|copies| copies.alone).collect()), slots: tree.slots.clone() }
    }

    #[test]
    fn kernel_counts_match_original_arch() {
        let mut golden = Golden::open("glm53_flash_dp_ep/kernel_counts_match_original_arch");
        let bridge = PerfApiBridge::structure_only();
        for (checkpoint, dp_size) in DEPLOYMENTS {
            for folding in FOLDINGS {
                let (before, after) = build_both(checkpoint, dp_size, folding, false, &bridge);
                let context = format!("{checkpoint} dp={dp_size}");
                golden.original_kernels(&context, &with_one_main_stream(&before.cost_tree()));
                golden.check_kernels(&context, after.forward_program().tree());
                golden.original_answer(&context, iterwise_answers(&before));
                golden.check_answer(&context, iterwise_answers(&after));
            }
        }
        golden.finish();
    }

    fn rank(prefill_chunk_pairs: Vec<(u32, u32)>, decode_kv_lens: Vec<u32>) -> ArchGroupInput {
        let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|(_, appended_tokens)| appended_tokens).sum();
        let decode_tokens = decode_kv_lens.len() as u32;
        let total_kv_len = prefill_chunk_pairs.iter().map(|(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens).sum::<u32>() + decode_kv_lens.iter().sum::<u32>();
        ArchGroupInput { batch_tokens: prefill_tokens + decode_tokens, prefill_tokens, decode_tokens, prefill_chunk_pairs, decode_kv_lens, total_kv_len }
    }

    fn decodes(count: u32, first: u32) -> Vec<u32> {
        (0..count).map(|request| first + 97 * request).collect()
    }

    /// One iteration: the given ranks fill the dp ranks in order, repeated as needed.
    fn iteration(dp_size: u16, pattern: &[ArchGroupInput]) -> UnifiedArchInput {
        let groups: Vec<ArchGroupInput> = (0..usize::from(dp_size)).map(|index| pattern[index % pattern.len()].clone()).collect();
        UnifiedArchInput { redistributed_prefix_tokens: Vec::new(), back_pass: None, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups }
    }

    /// Balanced decode; unbalanced decode with an empty rank, padded to one graph size; a prefill-sized rank that forces eager.
    fn batches(dp_size: u16) -> Vec<(&'static str, UnifiedArchInput)> {
        vec![
            ("decode_balanced_37", iteration(dp_size, &[rank(vec![], decodes(37, 900))])),
            ("decode_unbalanced_idle", iteration(dp_size, &[rank(vec![], decodes(40, 900)), rank(vec![], decodes(3, 5000)),
                rank(vec![], vec![]), rank(vec![], decodes(300, 2000))])),
            ("decode_small_idle", iteration(dp_size, &[rank(vec![], decodes(5, 1200)), rank(vec![], vec![])])),
            ("eager_prefill_idle_mixed", iteration(dp_size, &[rank(vec![(0, 8192)], vec![]), rank(vec![], decodes(100, 3000)),
                rank(vec![], vec![]), rank(vec![(20000, 200)], decodes(60, 4000))])),
            ("prefill_fits_graph", iteration(dp_size, &[rank(vec![(0, 1000)], vec![]), rank(vec![(512, 300)], decodes(8, 700))])),
        ]
    }

    /// The path an iteration takes: whether the decode indexer (logits, top-k) runs, and whether KDA uses chunk prefill or the recurrence.
    struct ExpectedPath {
        decode_indexer: bool,
        chunk_prefill: bool,
        recurrent_decode: bool,
    }

    /// Checks that the batch really takes the path under test, so the comparison does not pass on another one.
    fn assert_path(context: &str, evaluated: &Evaluated, expected: &ExpectedPath) {
        for (kind, runs) in [("dsa_paged_mqa_logits_decode", expected.decode_indexer), ("dsa_persistent_topk_decode", expected.decode_indexer),
            ("kda_chunk_prefill", expected.chunk_prefill), ("kda_recurrent_decode", expected.recurrent_decode)] {
            assert_eq!(evaluated.kind_ran(kind), runs, "{context}: {kind} 应{}", if runs { "发射" } else { "写零" });
        }
    }

    /// Evaluates one batch on both sides; returns the DSL side.
    fn compare_batch(golden: &mut Golden, context: &str, before: &original::Glm53FlashDpAttnEpModel, after: &UnisonGlm53FlashDpEpModel, batch: &UnifiedArchInput) -> Evaluated {
        let expected = Evaluated::iterwise(before, before.cost_tree(), batch);
        // Why the counts take one copy only: each time exactly one main-stream copy is priced, the window's if any rank uses the aux
        // stream.
        let runs = |slots: &[usize]| slots.iter().any(|&slot| {
            let metrics = &expected.slots[slot].m;
            metrics.time_ms != 0.0 || metrics.flops != 0.0 || metrics.bytes != 0.0
        });
        for copies in main_stream_copies(&expected.tree) {
            let aux_stream_runs = runs(&copies.aux_stream_shared);
            assert_eq!((runs(&copies.beside_shared), runs(&copies.alone)), (aux_stream_runs, !aux_stream_runs), "{context}: 原 arch 的两份主 stream");
        }
        golden.original(context, &expected);
        let actual = Evaluated::iterwise(after, after.forward_program().tree().clone(), batch);
        golden.check(context, &actual);
        // The cost tree is a reduction of the per-stream schedule: on the same slots both agree (f32 and f64 sums within 1e-5).
        let scheduled_ms = after.forward_program().schedule_from_slots(&actual.slots).total_ms;
        let tree_ms = f64::from(actual.total.m.time_ms);
        assert!((scheduled_ms - tree_ms).abs() <= 1e-5 * tree_ms, "{context} schedule {scheduled_ms} vs cost tree {tree_ms}");
        actual
    }

    #[test]
    #[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib unison -- --ignored"]
    fn metrics_match_original_arch() {
        let mut golden = Golden::open("glm53_flash_dp_ep/metrics_match_original_arch").ignoring_idle_slots();
        let bridge = PerfApiBridge::new().unwrap();
        for (checkpoint, dp_size) in DEPLOYMENTS {
            for folding in FOLDINGS {
                let (before, after) = build_both(checkpoint, dp_size, folding, true, &bridge);
                for (batch_name, batch) in batches(dp_size) {
                    compare_batch(&mut golden, &format!("{checkpoint} dp={dp_size} {batch_name}"), &before, &after, &batch);
                }
            }
        }
        golden.finish();
    }

    /// One-token appends to a prefix, which run as decodes, and decodes whose contexts are all within index_topk (2048). A rank skips the
    /// indexer if it has no longer request; replaying the full graph needs every rank to be pure decode and fit the graph.
    fn short_batches(dp_size: u16) -> Vec<(&'static str, UnifiedArchInput, ExpectedPath)> {
        let short_contexts = |count: u32| (0..count).map(|request| 300 + request * 7 % 1700).collect::<Vec<u32>>();
        vec![
            ("append_1_pure_decode", iteration(dp_size, &[rank(vec![(6000, 1), (900, 1)], decodes(20, 4000)), rank(vec![(3000, 1)], vec![])]), ExpectedPath { decode_indexer: true, chunk_prefill: false, recurrent_decode: true }),
            ("append_1_with_prefill", iteration(dp_size, &[rank(vec![(6000, 1), (0, 1500)], decodes(20, 4000)), rank(vec![(3000, 1)], vec![])]), ExpectedPath { decode_indexer: true, chunk_prefill: true, recurrent_decode: true }),
            ("short_decode_replay_idle", iteration(dp_size, &[rank(vec![], short_contexts(40)), rank(vec![], vec![])]), ExpectedPath { decode_indexer: true, chunk_prefill: false, recurrent_decode: true }),
            ("short_decode_eager_idle", iteration(dp_size, &[rank(vec![], short_contexts(2050)), rank(vec![], short_contexts(30)), rank(vec![], vec![])]), ExpectedPath { decode_indexer: false, chunk_prefill: false, recurrent_decode: true }),
            ("short_decode_other_rank_prefill", iteration(dp_size, &[rank(vec![(0, 3000)], vec![]), rank(vec![(1200, 1)], short_contexts(30))]), ExpectedPath { decode_indexer: false, chunk_prefill: true, recurrent_decode: true }),
            ("short_decode_short_prefill", iteration(dp_size, &[rank(vec![(0, 700)], short_contexts(40)), rank(vec![], short_contexts(300))]), ExpectedPath { decode_indexer: false, chunk_prefill: true, recurrent_decode: true }),
            ("short_decode_long_prefill", iteration(dp_size, &[rank(vec![(0, 3000)], short_contexts(40)), rank(vec![], short_contexts(30))]), ExpectedPath { decode_indexer: true, chunk_prefill: true, recurrent_decode: true }),
        ]
    }

    #[test]
    #[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib unison -- --ignored"]
    fn short_decode_metrics_match_original_arch() {
        let mut golden = Golden::open("glm53_flash_dp_ep/short_decode_metrics_match_original_arch").ignoring_idle_slots();
        let bridge = PerfApiBridge::new().unwrap();
        for (checkpoint, dp_size) in DEPLOYMENTS {
            let (before, after) = build_both(checkpoint, dp_size, LayerFolding::AllIdentical, true, &bridge);
            for (batch_name, batch, expected_path) in short_batches(dp_size) {
                let context = format!("{checkpoint} dp={dp_size} {batch_name}");
                assert_path(&context, &compare_batch(&mut golden, &context, &before, &after, &batch), &expected_path);
            }
        }
        golden.finish();
    }
}
