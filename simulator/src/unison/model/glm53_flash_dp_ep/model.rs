//! GLM-5.3-Flash（FP8 block 或 NVFP4 checkpoint）在 vLLM 上的 DP attention + EP MoE：
//! `arch/glm53_flash_vllm_fp8_dp_attn_ep_moe.rs` 的 DSL 版本，建模逐项照搬（vLLM 源码出处见原 arch 的文档）。
//!
//! - 每个 DP rank 是独立的 EngineCore，有自己的批次（`UnifiedArchInput.groups[r]`）：attention、dense FFN、共享专家、
//!   embedding 和 lm_head 都在 TP 1 下在自己的 token 上跑，没有 TP 通信。这些段写在 `dsl::per_rank_with_local_batch` 里：
//!   每个 rank 在自己的批次上求值，墙钟取最慢的 rank。
//! - routed experts 分到 dp 个 EP rank（288 / dp 个专家），MoE 层的跨 rank 段见 [`super::moe`]。
//! - rank 在每个 MoE 通信处同步，所以两次通信之间的 rank 段各是一个 Max；dense 层的 rank 段并进同一个子层的 Max
//!   （各 rank 负载不均时略高估真实的“各段之和取最大”，同原 arch）。
//! - CUDA graph：最忙的 rank 放得进最大捕获尺寸时，所有 rank 补齐到它的图尺寸；否则全部 eager、用真实行。
//!   没有请求的 rank 仍跑 `execute_dummy_batch`（一个 decode token），通信才能完成；按这样计价。
//!
//! 与原 arch 的结构差别（计价相同）：
//! - 原 arch 把 MoE 主 stream 的一段编两份（见 [`super::moe`]），这里一份；
//! - 层折叠由 [`LayerFolding`] 决定（原 arch 把不相邻的同构层也归成一组，相当于 `AllIdentical`）；
//! - 原 arch 的 Max/Parallel 只有一个孩子时直接放 leaf，DSL 多一层 Sum（求值相同）；
//! - lm_head 在“这个 rank 有请求”的 `dsl::when` 里：dummy rank 写零指标，Input 记 m=0，同原 arch。

use crate::arch::contract::{split_short_appends, DsaCpScope, IterwiseUnifiedModel, SpeculativeArchInput, UnifiedArchInput};
use crate::arch::glm53_flash_vllm_fp8_dp_attn_ep_moe::{Glm53FlashDpAttnEpParallel, DSA_COPY_PARTS};
use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::{graph_padded_tokens, EAGER_TORCH_BACKENDS, hybrid_block_tokens, hybrid_kv_cache_layout};
use crate::arch::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision};
use crate::arch::weight_layout::WeightLayout;
use crate::arch::{Glm53FlashModelCfg, Glm53FlashQuant, Glm53FlashVllmParallel};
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

/// 部署在 DP / EP 形状之外的选择：attention 和 MoE 走哪些 kernel，每个 kernel 的默认候选 backend。
pub struct ServingPath {
    /// 投机验证时 KDA 怎么跑；None 是普通解码（每个 decode 请求一行）。
    pub kda_verify: Option<KdaVerify>,
    /// `verify_width` 必须与 kda_verify 的相同（没有时为 1）。
    pub dsa: DsaKernelPath,
    pub moe: MoeKernelPath,
    /// KDA 层把相邻几个 DP rank 的请求合成一组切头算；1 是各 rank 自己算。
    pub kda_group_size: u32,
    /// 编译长 prefill chunk 拆到各 rank 的形状：只拆 DSA，或整层（含 DSA）。None 不接受拆开的 chunk。
    pub context_parallel: Option<DsaCpScope>,
    pub backends: BackendDefaults,
}

impl ServingPath {
    /// 普通解码，对齐过的 vLLM kernel（与原 arch 的常量相同）。
    pub fn decode(quant: Glm53FlashQuant) -> Self {
        // NVFP4 的 modular experts 吃 dispatch 前选好的路由。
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
                // vLLM 的 `top_k_per_row_prefill`。
                .kind::<DsaTopkPrefillSpec>(&["vllm_cuda"]),
        }
    }

    pub fn verify_width(&self) -> u32 {
        self.kda_verify.map_or(1, |verify| verify.width)
    }
}

/// q_absorb 单独发射（不带量化）时用的。
pub(super) const Q_ABSORB_BACKENDS: &[&str] = &["torch_mla_q_absorb_no_rope"];

/// 不随部署变的候选 backend。没有 TP 通信，多了 EP 的 all-gather / reduce-scatter。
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
        // DSA 子层（值照 `arch/glm53_flash_vllm_fp8_kda_dsa_moe.rs` 的常量）。
        .kind::<QKvRmsNormSpec>(&["vllm_triton"])
        .call("dsa.v_up", &["torch_mla_v_up_unpadded"])
        .kind::<DsaPagedMqaLogitsDecodeSpec>(&["deepgemm_fp8"])
        // vLLM fork 的 `fp8_fp4_mqa_logits` 就是 DeepGEMM 的 `sm100_mqa_logits`。
        .kind::<DsaMqaLogitsPrefillSpec>(&["deepgemm_fp8"])
        .kind::<DsaSparseMlaAttentionSpec>(&["flashinfer_trtllm_fp8"])
        .kind::<MlaCacheAppendSpec>(&["vllm_cuda"])
        .kind::<DsaSparseIndexRemapSpec>(&["vllm_triton"])
        .kind::<HadamardFp8QuantSpec>(&["vllm_triton"])
        .kind::<StaticFp8QuantSpec>(&["vllm_cuda"])
        .kind::<DsaPooledIndexCacheUpdateSpec>(&["vllm_fork_triton"])
        // KDA 的输出 norm（FLA 的 `rms_norm_gated(activation="sigmoid")`）。
        .kind::<SigmoidGatedRmsNormSpec>(&["vllm_fla_triton"])
        // KDA 组和 context parallel 的收发。
        .kind::<RowAllGatherSpec>(&["mnnvl_lamport", "mnnvl_pull"])
        .kind::<NcclBroadcastSpec>(&["nccl"])
        .kind::<NcclReduceSpec>(&["nccl"])
        .kind::<RowScatterGatherSpec>(&["nccl"])
        .kind::<KdaCpStateExchangeSpec>(&["symm_mem_tree"])
        .kind::<P2pIntraSpec>(&["nccl"])
}

// ───────────────────────── 层 ─────────────────────────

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
    /// attention 用的批次；None 是 rank 自己的批次。
    attention_batch: Option<&'static str>,
    /// KDA 层几个 rank 合成一组切头算。
    kda_group: Option<KdaGroup>,
    /// 部署编译了 context parallel 时才有；整层拆开时 KDA 层另有不切头的权重。
    context_parallel: Option<LayerContextParallel>,
}

struct LayerContextParallel {
    exchange: ContextParallelExchange,
    whole_head_kda: Option<KdaAttentionBlock>,
}

/// 一个 DP rank 的残差流 [PaddedTokens, hc_mult, hidden]，和上一个 mHC pre 算出、下一个 post 要用的混合系数（第 0 层之前没有）。
#[derive(Clone, Copy)]
struct ResidualState {
    stream: Tensor,
    mix: Option<MhcMix>,
}

impl ResidualState {
    fn mix(&self) -> MhcMix {
        self.mix.expect("上一个子层的 mHC pre 给了混合系数")
    }

    /// 同一段写了两种走法时，取这一迭代走的那种的结果。
    fn select(predicate: &BatchPredicate, when_true: Self, when_false: Self) -> Self {
        ResidualState { stream: dsl::select(predicate, when_true.stream, when_false.stream, "mhc.residual_stream"), mix: Some(MhcMix::select(predicate, when_true.mix(), when_false.mix())) }
    }
}

impl DecoderLayerBlock {
    /// residual_streams: 每个 DP rank 的残差流；previous_outputs: 每个 rank 上一层 FFN 的输出
    /// （第 0 层没有）。返回 (每个 rank 的流, 每个 rank 这一层 FFN 的输出)。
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

    /// 一个 rank 的 attention 之前：上一层的输出写回流，混出 attention 的输入。返回 (流, 输入 [PaddedTokens, hidden])。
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

    /// attention 本身，在它的批次上读真实行 [Tokens, hidden]。
    fn attend(&self, hidden: Tensor) -> Tensor {
        match &self.attention {
            // 只有整层拆开的段、没有自己的 KDA 工作的 rank 这里写零。
            Attention::Kda(attention) if self.context_parallel.is_some() => dsl::when(&context_parallel::has_own_kda_rows(), || attention.forward(hidden)),
            Attention::Kda(attention) => attention.forward(hidden),
            Attention::Dsa(attention) => attention.forward(hidden),
        }
    }

    /// 一个 rank 的 attention 之后：到 dense FFN 的末尾，或 MoE 的 aux 窗口之前。
    fn feed_forward(&self, attended: Tensor, residual: ResidualState) -> (ResidualState, RankFeedForwardResult) {
        let (stream, ffn_input, mix) = op::mhc_fused_post_pre_rms_norm("ffn_mhc_post_pre", attended, residual.stream, residual.mix(), &self.ffn_mhc);
        let ffn = match &self.ffn {
            Ffn::Dense(mlp) => RankFeedForwardResult::DenseOutput(mlp.forward(ffn_input)),
            Ffn::Moe(moe) => RankFeedForwardResult::MoeInputs(moe.before_exchange(ffn_input)),
        };
        (ResidualState { stream, mix: Some(mix) }, ffn)
    }

    /// 每个 rank 自己算 attention：attention 子层到 FFN 的 rank 内部分是一段。
    fn forward_rank_local(&self, residual_streams: &[ResidualState], previous_outputs: Option<&[FeedForwardOutput]>) -> Vec<(ResidualState, RankFeedForwardResult)> {
        let data_parallel_size = residual_streams.len() as u32;
        let (attention_inputs, results): (Vec<Tensor>, Vec<_>) = dsl::per_rank_with_local_batch(data_parallel_size, |rank| {
            let index = rank as usize;
            let (residual_stream, attention_input) = self.attention_input(residual_streams[index], previous_outputs.map(|outputs| outputs[index]));
            // attention 在 CUDA graph 外，读这个 rank 的真实行（dummy rank 是 1 个 decode token）；出来以后回到补齐的行。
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

    /// KDA 层几个 rank 合成一组：各 rank 混出输入 → 每组收齐、切头算、分回 → 各 rank 的 FFN。
    fn forward_kda_group(&self, group: &KdaGroup, residual_streams: &[ResidualState], previous_outputs: Option<&[FeedForwardOutput]>) -> Vec<(ResidualState, RankFeedForwardResult)> {
        let data_parallel_size = residual_streams.len() as u32;
        let (residual_streams, attention_inputs): (Vec<ResidualState>, Vec<Tensor>) = dsl::per_rank_with_local_batch(data_parallel_size, |rank| {
            self.attention_input(residual_streams[rank as usize], previous_outputs.map(|outputs| outputs[rank as usize]))
        }).into_iter().unzip();
        let attended = group.forward(&attention_inputs, |hidden| self.attend(hidden));
        self.kda_segments(&attention_inputs);
        dsl::per_rank_with_local_batch(data_parallel_size, |rank| self.feed_forward(attended[rank as usize], residual_streams[rank as usize]))
    }

    /// 整层拆开的 chunk 在这一 KDA 层的部分。
    fn kda_segments(&self, attention_inputs: &[Tensor]) {
        if let Some(LayerContextParallel { exchange, whole_head_kda: Some(whole_heads) }) = &self.context_parallel {
            exchange.kda_segments(attention_inputs, whole_heads);
        }
    }

    /// DSA 层的两种走法：没有拆开的 chunk 时各 rank 自己算；有时 DSA 前后都要同步，rank 内的部分断成三段。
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

/// 一个 rank 的 FFN 在 rank 内的段结束时的状态。
enum RankFeedForwardResult {
    /// dense FFN 已经算完。
    DenseOutput(Tensor),
    /// MoE 停在 aux 窗口（gate 和共享专家的 aux stream）之前。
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

// ───────────────────────── 模型 ─────────────────────────

/// 投机验证时 rank 批次里 attention 用的那份：短 append 的请求也补成 verify_width 行，所以行数可能比 rank 调度的多。
pub(super) const ATTENTION_BATCH: &str = "attention";
/// 投机验证时要算 logits 的行：每个 prefill 请求一行，每个 decode 请求全部验证行。
pub(super) const LOGITS_ROWS: &str = "logits";

/// target 前向的输出，各 DP rank 一份。
pub(super) struct TargetOutputs {
    /// [PaddedTokens, hidden]，最后一层 norm 之后。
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
    /// lm_head 的行数：普通解码每个请求一行。
    logits_rows: RowCountSource,
    /// 编译了 context parallel 时，前向开头广播的那几份 cache。
    prefix_broadcast: Option<(ContextParallelExchange, Vec<KvCachePart>)>,
}

impl Glm53FlashDpEp {
    pub(super) fn new(model: &Glm53FlashModelCfg, parallel: &Glm53FlashDpAttnEpParallel, demand: &ExpertDemand, constants: &ConfigConstants, path: &ServingPath) -> Self {
        assert_eq!(path.dsa.verify_width, path.verify_width(), "DSA 和 KDA 的验证宽度不同");
        let dp_size = u32::from(parallel.dp_size);
        assert!(dp_size >= 2 && model.n_routed_experts % dp_size == 0, "DP {dp_size} 至少为 2 且整除 {} 个专家", model.n_routed_experts);
        // rank 内的子层都是 TP 1：照原 arch 用 tp_size 1 的 TP 部署描述 attention。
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

    /// 算别的 rank 的段要有的那份 cache：DSA 的几部分。
    pub(super) fn dsa_copy_layout(&self, layout: &KvCacheLayout) -> KvCacheLayout {
        layout.parts.iter().filter(|part| DSA_COPY_PARTS.contains(&part.name))
            .fold(KvCacheLayout::new().with_engine(layout.engine), |copy, part| copy.with_part(part.clone()))
    }

    pub(super) fn dp_size(&self) -> u32 {
        self.dp_size
    }

    /// KDA 层，按层号升序。
    pub(super) fn kda_layers(&self) -> Vec<&KdaAttentionBlock> {
        self.layers.iter().filter_map(|layer| match &layer.attention {
            Attention::Kda(attention) => Some(attention),
            Attention::Dsa(_) => None,
        }).collect()
    }

    /// 单独一个 DSA 子层（各层相同）：拆 chunk 时用它的时间把各 rank 的负载摊平。
    #[program("dsa_layer")]
    pub(super) fn dsa_layer(&self) {
        let hidden = dsl::input_port("hidden", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(self.hidden.clone())], DType::Bf16, false);
        let attention = self.layers.iter().find_map(|layer| match &layer.attention {
            Attention::Dsa(attention) => Some(attention),
            Attention::Kda(_) => None,
        }).expect("模型有 DSA 层");
        dsl::output_port("attended", vec![attention.forward(hidden)]);
    }

    /// 一个请求的 cache 只在它所在的 rank 上：TP 1 的布局（全部 64 个头）。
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

    /// 整个前向；投机部署的程序在它后面接提交和 draft。
    pub(super) fn forward_ranks(&self) -> TargetOutputs {
        // 每个 rank 查完整的 vocab（TP 1，没有 all-reduce），展开成 mHC 流。
        let mut residual_streams = dsl::per_rank_with_local_batch(self.dp_size, |rank| {
            // Sim 的 DType 没有整数 32 位；token id 不计价，借 Fp32 表示每个 4 字节。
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
        // dummy rank 没有请求：lm_head 写零（Input 记 m=0）。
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

// ───────────────────────── 接到 Sim ─────────────────────────

pub struct UnisonGlm53FlashDpEpModel {
    pub name: String,
    pub dp_size: u16,
    max_model_len: u32,
    cudagraph_capture_sizes: Vec<u32>,
    kv_cache_layout: KvCacheLayout,
    /// 部署给的权重布局（`unison::deployment` 填）；只用于报告，不参与计时。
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
    // 这几项由 ServingPath 定；parallel 里另给了值就是接线错误，不能悄悄忽略。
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

/// 检查一次迭代的输入（与原 arch 的 `normalize_input` 相同的规则）。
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

    /// 各 rank 的批次：没有请求的 rank 是 dummy 批次（一个 KV 长 1 的 decode token，没有要采样的请求）；
    /// 最忙的 rank 放得进最大捕获尺寸时所有 rank 补齐到同一个图尺寸，否则 eager、用真实行。
    fn iteration_batch(&self, input: &UnifiedArchInput) -> IterationBatch {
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

/// 各 rank 统一 CUDA graph：最忙的 rank 放得进最大捕获尺寸时全部补齐到同一个图尺寸，否则 eager、用真实行；
/// 放得进且各 rank 都是纯 decode 时重放整图。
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

/// 投机验证的各 rank 批次：每个 decode 请求 verify_width 行。rank 的行按调度算（空 rank 跑一个 dummy 请求），attention 的行
/// 另给一份 [`ATTENTION_BATCH`]。context_parallel：部署编译了拆 chunk 的形状。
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
            // 有拆开的 chunk 就有 rank 在算 prefill 行，不能重放整图。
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

/// 一个 rank 自己的 attention 请求：已有前缀、只追加一个 token 的 prefill 请求并进 decode；没有请求时是一个 dummy decode 请求。
fn own_attention_batch(work: &RankWork, decode_kv_lens: impl Iterator<Item = u32>, verify_width: u32) -> IterationBatch {
    let (prefill_chunk_pairs, appended_contexts) = split_short_appends(&work.prefill_chunk_pairs);
    let mut contexts: Vec<u32> = decode_kv_lens.chain(appended_contexts).collect();
    if prefill_chunk_pairs.is_empty() && contexts.is_empty() {
        contexts.push(verify_width);
    }
    verify_attention_batch(prefill_chunk_pairs, contexts.into_iter(), verify_width)
}

/// 每个 decode 请求 verify_width 行，上下文不足 verify_width 的按 verify_width 算。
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

    /// 一个 DP rank 上一个请求的 cache（请求所在的 rank）：DSA 层的 KV 和 KDA 层全部 64 个头的状态。
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn weight_layout(&self) -> Option<WeightLayout> {
        self.weight_layout.clone()
    }

    /// kpool DSA 的 top-k 上限让必要工作量随每个请求的上下文变化。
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

/// 对照原 arch。两边的层折叠和 slot 名不同，所以按 (L1 kind, config 的值) 分组比较：每组的 slot 次数
/// （乘上外层 Scale）、每组的 time/flops/bytes 总量，以及迭代总和。
#[cfg(test)]
pub(super) mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use super::*;
    use crate::arch::contract::ArchGroupInput;
    use crate::arch::glm53_flash_vllm_fp8_dp_attn_ep_moe as original;
    use crate::timing::routing::RoutingDistribution;
    use crate::timing::{CostNode, CostTree};

    pub(in super::super) fn model_cfg(name: &str) -> Glm53FlashModelCfg {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("model/config/{name}.json"));
        Glm53FlashModelCfg::from_json(&path).unwrap()
    }

    /// 与 public preset 相同的 CUDA graph 捕获尺寸。
    pub(in super::super) fn capture_sizes() -> Vec<u32> {
        let mut sizes = vec![1, 2, 4];
        sizes.extend((8..=256).step_by(8));
        sizes.extend((272..=2048).step_by(16));
        sizes
    }

    fn parallel(dp_size: u16) -> Glm53FlashDpAttnEpParallel {
        Glm53FlashDpAttnEpParallel::new(dp_size, 131072, "NVIDIA B200".into(), capture_sizes(), Default::default())
    }

    /// public preset 的 balanced_c32 路由 corpus 在本地 HF 缓存里的路径（`hf://` 由 launcher 解析，这里直接读缓存）。
    pub(in super::super) fn corpus_path() -> String {
        format!("{}/.cache/huggingface/hub/datasets--UW-SyFI--servingstudio-workload/snapshots/c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/glm53_flash_fp8/vllm/balanced_c32/capture/20260924/manifest.json",
            std::env::var("HOME").unwrap())
    }

    /// 没有缓存时退回 uniform 分布（只够结构测试，数值测试会缺行）。
    fn demand(model: &Glm53FlashModelCfg) -> ExpertDemand {
        ExpertDemand::corpus(&corpus_path(), 1, 0..model.num_moe_layers() as usize)
            .unwrap_or_else(|_| ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42))
    }

    /// (checkpoint, dp)。
    const DEPLOYMENTS: [(&str, u16); 3] = [("glm53_flash", 4), ("glm53_flash", 8), ("glm53_flash_nvfp4", 4)];

    const FOLDINGS: [LayerFolding; 2] = [LayerFolding::AdjacentIdentical, LayerFolding::AllIdentical];

    fn build_both(checkpoint: &str, dp_size: u16, folding: LayerFolding, bridge: &PerfApiBridge)
        -> (original::Glm53FlashDpAttnEpModel, UnisonGlm53FlashDpEpModel) {
        let model = model_cfg(checkpoint);
        let parallel = parallel(dp_size);
        let demand = demand(&model);
        let configs = original::build_configs(&model, &parallel, &demand).unwrap();
        let before = original::build("glm".to_string(), original::resolve_configs(&configs), bridge).unwrap();
        let after = build("glm".to_string(), &model, &parallel, &demand, &ConfigConstants::default(), folding, bridge).unwrap();
        (before, after)
    }

    /// 每个 slot 在一次迭代里算几次：外层所有 Scale 的乘积（Scale{0} 记 0）。
    pub(in super::super) fn slot_multipliers(tree: &CostTree) -> Vec<u32> {
        fn walk(node: &CostNode, factor: u32, multipliers: &mut Vec<u32>) {
            match node {
                CostNode::Leaf(slot) => multipliers[*slot] = factor,
                CostNode::Sum(children) | CostNode::Max { children, .. } | CostNode::Parallel { children, .. } => {
                    children.iter().for_each(|child| walk(child, factor, multipliers))
                }
                CostNode::Scale { n, child } => walk(child, factor * n, multipliers),
                CostNode::Labeled { child, .. } => walk(child, factor, multipliers),
            }
        }
        let mut multipliers = vec![0; tree.n_slots()];
        walk(&tree.root, 1, &mut multipliers);
        multipliers
    }

    /// manifest 里的 Dim 是 {value, expression, bindings}：只留值。
    fn values(config: &serde_json::Value) -> serde_json::Value {
        use serde_json::Value;
        match config {
            Value::Object(fields) if fields.contains_key("value") && fields.contains_key("bindings") => fields["value"].clone(),
            Value::Object(fields) => Value::Object(fields.iter().map(|(key, field)| (key.clone(), values(field))).collect()),
            Value::Array(items) => Value::Array(items.iter().map(values).collect()),
            other => other.clone(),
        }
    }

    /// slot 的 (kind, config 的值)。
    pub(in super::super) fn slot_keys(tree: &CostTree) -> Vec<String> {
        tree.slots.iter().map(|slot| format!("{} {}", slot.kind, values(&slot.kernel_config))).collect()
    }

    fn counts(tree: &CostTree, multipliers: Vec<u32>) -> BTreeMap<String, u32> {
        let mut counts = BTreeMap::new();
        for (key, multiplier) in slot_keys(tree).into_iter().zip(multipliers) {
            *counts.entry(key).or_insert(0) += multiplier;
        }
        counts
    }

    /// 原 arch 一个 MoE 层组里编了两份的主 stream 段（gate → 量化 → dispatch → experts → combine）的 slot。
    struct MainStreamCopies {
        /// 窗口里、和 aux stream 共享专家并排的那份。
        beside_shared: Vec<usize>,
        /// 同一个窗口里 aux stream 上的共享专家。
        aux_stream_shared: Vec<usize>,
        /// 窗口外单独的那份：没有 rank 用 aux stream 时计价。
        alone: Vec<usize>,
    }

    /// 按结构找原 arch 的两份：`Parallel[主 stream, 共享专家]` 的下一个兄弟就是单独那份。两份的树形和逐 slot 的
    /// (名字, kind, config) 必须完全相同，否则报错。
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
        /// 去掉标签的树形，叶子写成 (名字, kind, config)。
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

    /// 原 arch 每个 slot 的次数，MoE 主 stream 只算窗口里那份：两份逐 slot 相同（[`main_stream_copies`] 检查），
    /// 每次迭代恰有一份计价（[`compare_batch`] 检查），DSL 录一份。只去掉这一段，别处的次数差别照样报错。
    fn original_multipliers(tree: &CostTree) -> Vec<u32> {
        let mut multipliers = slot_multipliers(tree);
        let copies = main_stream_copies(tree);
        assert!(!copies.is_empty(), "原 arch 应有编了两份的主 stream");
        copies.iter().flat_map(|copies| &copies.alone).for_each(|&slot| multipliers[slot] = 0);
        multipliers
    }

    #[test]
    fn kernel_counts_match_original_arch() {
        let bridge = PerfApiBridge::structure_only();
        for (checkpoint, dp_size) in DEPLOYMENTS {
            for folding in FOLDINGS {
                let (before, after) = build_both(checkpoint, dp_size, folding, &bridge);
                let (before_tree, after_tree) = (before.cost_tree(), after.forward_program().tree());
                let (expected, actual) = (counts(&before_tree, original_multipliers(&before_tree)), counts(after_tree, slot_multipliers(after_tree)));
                let keys: std::collections::BTreeSet<&String> = expected.keys().chain(actual.keys()).collect();
                let differences: Vec<String> = keys.into_iter()
                    .filter(|key| expected.get(*key) != actual.get(*key))
                    .map(|key| format!("  {:?} → {:?}  {key}", expected.get(key), actual.get(key)))
                    .collect();
                assert!(differences.is_empty(), "{checkpoint} dp={dp_size} {folding:?} 次数不同（原 → DSL）：\n{}", differences.join("\n"));
                println!("{checkpoint} dp={dp_size} {folding:?}: slots {} → {}", before.cost_tree().n_slots(), after.forward_program().n_slots());
            }
        }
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

    /// 一个迭代：给的 rank 依次铺满 dp 个 rank（不够时循环）。
    fn iteration(dp_size: u16, pattern: &[ArchGroupInput]) -> UnifiedArchInput {
        let groups: Vec<ArchGroupInput> = (0..usize::from(dp_size)).map(|index| pattern[index % pattern.len()].clone()).collect();
        UnifiedArchInput { redistributed_prefix_tokens: Vec::new(), back_pass: None, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups }
    }

    /// 均衡 decode、不均衡 decode（含空 rank，补齐到同一个图尺寸）、prefill 级的 rank 迫使 eager（含空 rank 和混合批次）。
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

    /// 每组 (kind, config) 的 time/flops/bytes 总量（乘上 Scale）。
    fn totals(tree: &CostTree, slots: &[LeafMetrics]) -> BTreeMap<String, [f64; 3]> {
        let mut totals = BTreeMap::new();
        for ((key, multiplier), metrics) in slot_keys(tree).into_iter().zip(slot_multipliers(tree)).zip(slots) {
            let entry = totals.entry(key).or_insert([0.0; 3]);
            let factor = f64::from(multiplier);
            entry[0] += factor * f64::from(metrics.m.time_ms);
            entry[1] += factor * f64::from(metrics.m.flops);
            entry[2] += factor * f64::from(metrics.m.bytes);
        }
        totals
    }

    pub(in super::super) fn close(expected: f64, actual: f64) -> bool {
        (expected - actual).abs() <= 1e-6 * expected.abs().max(1e-12)
    }

    /// 某个 L1 kind 在这次迭代里的时间（乘上 Scale）。
    fn kind_time(totals: &BTreeMap<String, [f64; 3]>, kind: &str) -> f64 {
        totals.iter().filter(|(key, _)| key.split(' ').next() == Some(kind)).map(|(_, total)| total[0]).sum()
    }

    /// 这次迭代走哪条路径：decode 的 indexer（logits 和 top-k）跑不跑、KDA 走 chunk prefill 还是逐步递推。
    struct ExpectedPath {
        decode_indexer: bool,
        chunk_prefill: bool,
        recurrent_decode: bool,
    }

    /// 确认批次真的走到了要测的路径，免得对照在别的路径上空过。
    fn assert_path(context: &str, totals: &BTreeMap<String, [f64; 3]>, expected: &ExpectedPath) {
        for (kind, runs) in [("dsa_paged_mqa_logits_decode", expected.decode_indexer), ("dsa_persistent_topk_decode", expected.decode_indexer),
            ("kda_chunk_prefill", expected.chunk_prefill), ("kda_recurrent_decode", expected.recurrent_decode)] {
            assert_eq!(kind_time(totals, kind) > 0.0, runs, "{context}: {kind} 应{}", if runs { "发射" } else { "写零" });
        }
    }

    /// 同一批次在两边各算一次，逐项比较；返回 DSL 一侧每组 (kind, config) 的总量。
    fn compare_batch(context: &str, before: &original::Glm53FlashDpAttnEpModel, after: &UnisonGlm53FlashDpEpModel, batch: &UnifiedArchInput) -> BTreeMap<String, [f64; 3]> {
        let (before_tree, after_tree) = (before.cost_tree(), after.forward_program().tree());
        let (mut before_slots, mut after_slots, mut scratch) = (Vec::new(), Vec::new(), Vec::new());
        let before_total = before.eval_iter(batch, &mut before_slots, &mut scratch);
        let after_total = after.eval_iter(batch, &mut after_slots, &mut scratch);
        // 次数对照里只算一份的依据：主 stream 的两份每次恰有一份计价，且有 rank 用 aux stream 时是窗口里那份。
        let runs = |slots: &[usize]| slots.iter().any(|&slot| {
            let metrics = &before_slots[slot].m;
            metrics.time_ms != 0.0 || metrics.flops != 0.0 || metrics.bytes != 0.0
        });
        for copies in main_stream_copies(&before_tree) {
            let aux_stream_runs = runs(&copies.aux_stream_shared);
            assert_eq!((runs(&copies.beside_shared), runs(&copies.alone)), (aux_stream_runs, !aux_stream_runs), "{context}: 原 arch 的两份主 stream");
        }
        let (expected, actual) = (totals(&before_tree, &before_slots), totals(after_tree, &after_slots));
        for (key, expected_metrics) in &expected {
            let actual_metrics = actual.get(key).unwrap_or_else(|| panic!("{context}: DSL 没有 {key}"));
            assert_eq!(expected_metrics, actual_metrics, "{context} [time, flops, bytes]  {key}");
        }
        assert_eq!(expected.len(), actual.len(), "{context}: kernel 组数不同");
        // cost tree 是按 stream 排时间的化简：同一组 slot 两种算法应相等（f32 与 f64 累加的差在 1e-5 以内）。
        let scheduled_ms = after.forward_program().schedule_from_slots(&after_slots).total_ms;
        let tree_ms = f64::from(after_total.m.time_ms);
        assert!((scheduled_ms - tree_ms).abs() <= 1e-5 * tree_ms, "{context} schedule {scheduled_ms} vs cost tree {tree_ms}");
        // 迭代总和在 f32 里按各自的树形累加，只差舍入。
        assert!(close(f64::from(before_total.m.time_ms), f64::from(after_total.m.time_ms)), "{context} 总时间 {} vs {}", before_total.m.time_ms, after_total.m.time_ms);
        assert!(close(f64::from(before_total.m.flops), f64::from(after_total.m.flops)), "{context} 总 flops");
        assert!(close(f64::from(before_total.m.bytes), f64::from(after_total.m.bytes)), "{context} 总 bytes");
        println!("{context:58} slots {} → {}  time {:.4} ms  flops {:.3e}  bytes {:.3e}",
            before_tree.n_slots(), after_tree.n_slots(), after_total.m.time_ms, after_total.m.flops, after_total.m.bytes);
        actual
    }

    #[test]
    #[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib unison -- --ignored"]
    fn metrics_match_original_arch() {
        let bridge = PerfApiBridge::new().unwrap();
        for (checkpoint, dp_size) in DEPLOYMENTS {
            for folding in FOLDINGS {
                let (before, after) = build_both(checkpoint, dp_size, folding, &bridge);
                for (batch_name, batch) in batches(dp_size) {
                    compare_batch(&format!("{checkpoint} dp={dp_size} {folding:?} {batch_name}"), &before, &after, &batch);
                }
            }
        }
    }

    /// 短 append（前缀后只追加 1 个 token）按 decode 跑，以及上下文都不超过 index_topk（2048）的 decode。跳不跳 indexer
    /// 按 rank 判断（这个 rank 有没有更长的请求），重放整图要所有 rank 都是纯 decode 且放得进图。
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
        let bridge = PerfApiBridge::new().unwrap();
        for (checkpoint, dp_size) in DEPLOYMENTS {
            let (before, after) = build_both(checkpoint, dp_size, LayerFolding::AllIdentical, &bridge);
            for (batch_name, batch, expected_path) in short_batches(dp_size) {
                let context = format!("{checkpoint} dp={dp_size} {batch_name}");
                assert_path(&context, &compare_batch(&context, &before, &after, &batch), &expected_path);
            }
        }
    }
}
