//! GLM-5.3-Flash（FP8 block 或 NVFP4 checkpoint）在 vLLM 上的一个 TP 组：`arch/glm53_flash_vllm_fp8_kda_dsa_moe.rs`
//! 的 DSL 版本，建模逐项照搬（vLLM 源码出处见原 arch 的文档）。
//!
//! - attention、dense FFN 和共享专家按 TP 切；routed experts 在 EP 开时每 rank 拿 experts/tp 个完整专家，
//!   关时每 rank 拿全部专家、intermediate/tp 宽（MoE TP）。
//! - 每个子层以 TP all-reduce 结束（FlashInfer workspace 放得下时 fused，否则 NCCL）。
//! - 残差流是 4 路 mHC：第 0 层的 attention 前是 mhc_pre，之后每个子层边界是一个 fused post+pre，
//!   最后一个 post 单独跑，再做 hc_contract mean 和 final RMSNorm。
//! - CUDA graph 之内的 kernel 按补齐后的行数（`RowCountSource::PaddedTokens`）发射；attention 在 graph 外，读真实行。
//! - lm_head 只算每个请求的最后一个 token，vocab 按 TP 切；切了就再 all-gather 成完整的 logits。引擎每步开头给 attention 建元数据的几个小 kernel 不计。
//!
//! 与原 arch 的结构差别：只有相邻的同构层折叠成 `Scale`（原 arch 把不相邻的同构层也归成一组），
//! 所以 slot 数和名字不同，总和与每个 kernel 的计价相同。

use std::ops::Range;

use crate::arch::contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::{hybrid_block_tokens, EAGER_TORCH_BACKENDS, hybrid_kv_cache_layout, normalize_input};
use crate::arch::kv_layout::{KvCacheLayout, KvPrecision};
use crate::arch::weight_layout::WeightLayout;
use crate::arch::{Glm53FlashModelCfg, Glm53FlashQuant, Glm53FlashVllmParallel};
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::{AttentionStateMergeSpec, ContiguousVarlenAttentionSpec, MlaCacheGatherDequantSpec};
use crate::timing::kernels::all_reduce_fusion::fused_all_reduce_refusal;
use crate::timing::kernels::{
    AllReduceFusionSpec, AllReduceSpec, DsaMqaLogitsPrefillSpec, DsaPagedMqaLogitsDecodeSpec, DsaPersistentTopkDecodeSpec, DsaPooledIndexCacheUpdateSpec, DsaSparseIndexRemapSpec,
    DsaSparseMlaAttentionSpec, DsaTopkPrefillSpec, ElementwiseSpec, Fp8PerTokenGroupQuantSpec, GdnCausalConvDecodeSpec, GdnCausalConvPrefillSpec,
    GemmFp32OutputSpec, HadamardFp8QuantSpec, KdaChunkPrefillSpec, KdaRecurrentDecodeSpec, MhcFusedPostPreRmsNormSpec, MhcPreRmsNormSpec, MlaCacheAppendSpec,
    Nvfp4FusedMoeSpec, Nvfp4QuantSpec, QKvRmsNormSpec, RmsNormSpec, SigmoidGatedRmsNormSpec, SingleGemmSpec, SparseMlaShardQSpec, StaticFp8QuantSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::{fits_capture, BatchPredicate, IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::model::query_shard::{self, QueryShardRule};
use crate::unison::dsl::{self, program, Extent, NewOutput, Recording, Tensor};
use crate::unison::op::dsa::{launch, RowwiseOpCost, RowwiseOpRowCount};
use crate::unison::op::math::OpMath;
use crate::unison::op::{self, CommunicationGroup, ExpertRouting, GemmOutput, MhcBoundary, MhcMix, OperandNames, StreamUpdate};

use super::dsa::{DsaAttentionBlock, DsaKernelPath, PrefillQuerySharding, ShortPrefillAttention, COPY_PRICED_ROW_BYTES};
use super::ffn::{MlpBlock, MoeBlock, MoeKernelPath, MoePartition, WeightPrecision, SCALE_TRANSPOSE_CALL};
use super::kda::KdaAttentionBlock;

/// 部署：每个 kernel 的默认候选 backend（与原 arch 的常量相同）。
#[cfg(test)]
fn backend_defaults(quant: Glm53FlashQuant) -> BackendDefaults {
    backend_defaults_for(quant, Some(&DsaKernelPath::default()))
}

/// dsa：这个程序里的 DSA 层怎么跑，没有 DSA 层时是 None。
pub(super) fn backend_defaults_for(quant: Glm53FlashQuant, dsa: Option<&DsaKernelPath>) -> BackendDefaults {
    let defaults = backend_defaults_by_kind(quant);
    match dsa {
        Some(dsa) => with_dsa_call_backends(defaults, dsa),
        None => defaults,
    }
}

/// 只属于 DSA 层的按调用名条目：没有 DSA 层的程序（单独一层 KDA）不能带，编译会拒绝录制里没有的调用名。
fn with_dsa_call_backends(defaults: BackendDefaults, dsa: &DsaKernelPath) -> BackendDefaults {
    let defaults = defaults.call("dsa.q_absorb", &["torch_mla_q_absorb_no_rope"]).call("dsa.v_up", &["torch_mla_v_up_unpadded"]);
    let defaults = dsa.eager_torch_calls().into_iter().fold(defaults, |defaults, call| defaults.call(call, EAGER_TORCH_BACKENDS));
    let defaults = match dsa.prefill_query_sharding {
        PrefillQuerySharding::ByHeads => defaults,
        PrefillQuerySharding::ByTokens => defaults.kind::<SparseMlaShardQSpec>(&["vllm_symm_mem"]),
    };
    if dsa.short_prefill_attention == ShortPrefillAttention::SparseSelected {
        return defaults;
    }
    // 普通 attention 那条路的 kernel：名字照 vLLM 用的实现取，profile.db 还没有它们的行。
    defaults.kind::<ContiguousVarlenAttentionSpec>(&["vllm_fa4"]).kind::<MlaCacheGatherDequantSpec>(&["vllm_cuda"]).kind::<AttentionStateMergeSpec>(&["vllm_triton"])
}

/// 一层里各段走哪种实现。`Default` 是手写 arch 的那一套。
#[derive(Clone, Copy, Debug, Default)]
pub struct KernelPaths {
    pub moe: MoeKernelPath,
    pub dsa: DsaKernelPath,
}

/// all-gather 之后把 logits 拷成每行连续的那次调用。
const LOGITS_LAYOUT_COPY_CALL: &str = "logits_layout_copy";

/// 几次 torch 的跨步拷贝。scale 的转置只有 FP8 专家、量化没有直接写成转置布局的程序才录；logits 的拷贝只有切了词表、含 lm_head 的程序才录。
pub(crate) fn with_strided_copy_backends(defaults: BackendDefaults, recording: &Recording) -> BackendDefaults {
    [SCALE_TRANSPOSE_CALL, LOGITS_LAYOUT_COPY_CALL].into_iter()
        .filter(|copy| recording.calls.iter().any(|call| call.name == *copy))
        .fold(defaults, |defaults, copy| defaults.call(copy, &["torch_strided_copy"]))
}

fn backend_defaults_by_kind(quant: Glm53FlashQuant) -> BackendDefaults {
    let fused_moe: &[&'static str] = match quant {
        Glm53FlashQuant::Fp8Block => &["flashinfer_trtllm_fp8_block_sm100"],
        Glm53FlashQuant::Nvfp4 => &["flashinfer_trtllm_sm100"],
    };
    BackendDefaults::new()
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear_vllm"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, &["deepgemm"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Nvfp4E2m1, &["flashinfer_cutedsl"])
        .kind::<Fp8PerTokenGroupQuantSpec>(&["vllm_cuda"])
        .kind::<Nvfp4QuantSpec>(&["vllm_cuda"])
        .kind::<GemmFp32OutputSpec>(&["torch_cublas"])
        .kind::<ElementwiseSpec>(&["triton"])
        .kind::<RmsNormSpec>(&["vllm_cuda"])
        .kind::<GdnCausalConvPrefillSpec>(&["vllm_triton"])
        .kind::<GdnCausalConvDecodeSpec>(&["vllm_triton"])
        .kind::<KdaChunkPrefillSpec>(&["vllm_triton"])
        .kind::<KdaRecurrentDecodeSpec>(&["vllm_triton"])
        .kind::<Nvfp4FusedMoeSpec>(fused_moe)
        .kind::<MhcPreRmsNormSpec>(&["vllm_tilelang"])
        .kind::<MhcFusedPostPreRmsNormSpec>(&["vllm_tilelang"])
        .kind::<AllReduceFusionSpec>(&["flashinfer_mnnvl"])
        .kind::<AllReduceSpec>(&["nccl"])
        // DSA 子层（值照 `arch/glm53_flash_vllm_fp8_kda_dsa_moe.rs` 的常量）。
        .kind::<QKvRmsNormSpec>(&["vllm_triton"])
        .kind::<DsaPagedMqaLogitsDecodeSpec>(&["deepgemm_fp8"])
        .kind::<DsaPersistentTopkDecodeSpec>(&["vllm_cuda"])
        // vLLM fork 的 `fp8_fp4_mqa_logits` 就是 DeepGEMM 的 `sm100_mqa_logits`。
        .kind::<DsaMqaLogitsPrefillSpec>(&["deepgemm_fp8"])
        // vLLM 的 `top_k_per_row_prefill`。
        .kind::<DsaTopkPrefillSpec>(&["vllm_cuda"])
        .kind::<DsaSparseMlaAttentionSpec>(&["flashinfer_trtllm_fp8"])
        .kind::<MlaCacheAppendSpec>(&["vllm_cuda"])
        .kind::<DsaSparseIndexRemapSpec>(&["vllm_triton"])
        .kind::<HadamardFp8QuantSpec>(&["vllm_triton"])
        .kind::<StaticFp8QuantSpec>(&["vllm_cuda"])
        .kind::<DsaPooledIndexCacheUpdateSpec>(&["vllm_fork_triton"])
        // KDA 的输出 norm（FLA 的 `rms_norm_gated(activation="sigmoid")`）。
        .kind::<SigmoidGatedRmsNormSpec>(&["vllm_fla_triton"])
}

/// vLLM 的 `mhc_fused_post_pre_tilelang` 没有传 `reuse_residual`，`mhc_post_tilelang` 总是新开输出。
pub(crate) const MHC_STREAM_UPDATE: StreamUpdate = StreamUpdate::NewTensor;

const TENSOR_PARALLEL_FABRIC: Fabric = Fabric::Nvlink;

// ───────────────────────── 层 ─────────────────────────

enum Attention {
    Kda(KdaAttentionBlock),
    Dsa(DsaAttentionBlock),
}

enum Ffn {
    Dense(MlpBlock),
    Moe(MoeBlock),
}

struct DecoderLayerBlock {
    attention_mhc: MhcBoundary,
    attention: Attention,
    ffn_mhc: MhcBoundary,
    ffn: Ffn,
}

/// 上一个子层留给下一个 mHC 边界的东西。
#[derive(Clone, Copy)]
struct PendingPost {
    /// 上一个子层的输出 [PaddedTokens, hidden]，还没写回流。
    output: Tensor,
    /// 上一个 pre 算出的混合系数，写回时用。
    mix: MhcMix,
}

/// 一层里两个子层边界的 mHC 权重：checkpoint 里 fn 是 bf16，引擎转成 fp32。
pub(crate) fn declare_layer_mhc(layer: usize, hc_mult: &Dim, hidden: &Dim, constants: &ConfigConstants) -> [MhcBoundary; 2] {
    let prefix = format!("layers.{layer}");
    [("attn", "input_layernorm"), ("ffn", "post_attention_layernorm")]
        .map(|(sublayer, norm)| MhcBoundary::declare(&prefix, sublayer, norm, hc_mult, hidden, Some(DType::Bf16), constants, MHC_STREAM_UPDATE))
}

/// 子层末尾的 TP all-reduce；一个 rank 时没有集合通信。
fn sublayer_all_reduce(name: &str, partial_sum: Tensor, tensor_parallel: CommunicationGroup) -> Tensor {
    if tensor_parallel.rank_count == 1 {
        return partial_sum;
    }
    op::fusion_or_nccl_all_reduce(name, partial_sum, tensor_parallel)
}

impl DecoderLayerBlock {
    /// residual_stream: 残差流 [PaddedTokens, hc_mult, hidden]；previous: 上一个子层留下的（第 0 层没有）。
    /// 返回 (流, 这一层 FFN 留下的)。
    fn forward(&self, residual_stream: Tensor, previous: Option<PendingPost>, tensor_parallel: CommunicationGroup) -> (Tensor, PendingPost) {
        let (residual_stream, attention_input, mix) = match previous {
            None => {
                let (attention_input, mix) = op::mhc_pre_rms_norm("attn_mhc_pre", residual_stream, &self.attention_mhc);
                (residual_stream, attention_input, mix)
            }
            Some(PendingPost { output, mix }) => op::mhc_fused_post_pre_rms_norm("attn_mhc_post_pre", output, residual_stream, mix, &self.attention_mhc),
        };
        // attention 在 CUDA graph 外，读真实行；出来以后回到补齐的行。
        let unpadded_attention_input = dsl::view_with_rows(attention_input, RowCountSource::Tokens, "attention_input");
        let attended = match &self.attention {
            Attention::Kda(attention) => attention.forward(unpadded_attention_input),
            Attention::Dsa(attention) => attention.forward(unpadded_attention_input),
        };
        let attended = dsl::view_with_rows(attended, RowCountSource::PaddedTokens, "attention_output");
        let attended = sublayer_all_reduce("attn_all_reduce", attended, tensor_parallel);
        let (residual_stream, ffn_input, mix) = op::mhc_fused_post_pre_rms_norm("ffn_mhc_post_pre", attended, residual_stream, mix, &self.ffn_mhc);
        let ffn_output = match &self.ffn {
            Ffn::Dense(mlp) => mlp.forward(ffn_input),
            Ffn::Moe(moe) => moe.forward(ffn_input),
        };
        (residual_stream, PendingPost { output: sublayer_all_reduce("ffn_all_reduce", ffn_output, tensor_parallel), mix })
    }
}

// ───────────────────────── 模型 ─────────────────────────

pub(super) struct Glm53Flash {
    embedding: Tensor,
    layers: Vec<DecoderLayerBlock>,
    final_norm: Tensor,
    lm_head: Tensor,
    hidden: Dim,
    hc_mult: Dim,
    rms_norm_eps: Option<f64>,
    tensor_parallel: CommunicationGroup,
}

impl Glm53Flash {
    pub(super) fn new(model: &Glm53FlashModelCfg, parallel: &Glm53FlashVllmParallel, demand: &ExpertDemand, constants: &ConfigConstants, paths: KernelPaths) -> Self {
        let tp_size = u32::from(parallel.tp_size);
        let tensor_parallel_size = Dim::param("tp", tp_size);
        let hidden = Dim::param("hidden", model.hidden);
        let hc_mult = Dim::param("hc_mult", model.hc_mult);
        let (dense_precision, shared_precision, routed_precision) = match model.quant {
            Glm53FlashQuant::Fp8Block => (WeightPrecision::Fp8Block, WeightPrecision::Fp8Block, WeightPrecision::Fp8Block),
            Glm53FlashQuant::Nvfp4 => (WeightPrecision::Nvfp4, WeightPrecision::Bf16, WeightPrecision::Nvfp4),
        };
        let num_experts = Dim::param("routed_experts", model.n_routed_experts);
        let moe_intermediate = Dim::param("moe_intermediate", model.moe_intermediate_size);
        let moe_partition = if parallel.enable_expert_parallel {
            assert!(model.n_routed_experts % tp_size == 0, "专家数 {} 不能被 EP {tp_size} 整除", model.n_routed_experts);
            MoePartition { ep_size: tp_size, local_expert_count: num_experts.clone() / tensor_parallel_size.clone(), routed_intermediate_width: moe_intermediate.clone(),
                shared_intermediate_width: moe_intermediate.clone() * model.n_shared_experts / tensor_parallel_size.clone() }
        } else {
            assert!(model.moe_intermediate_size % tp_size == 0, "moe intermediate {} 不能被 TP {tp_size} 整除", model.moe_intermediate_size);
            MoePartition { ep_size: 1, local_expert_count: num_experts.clone(), routed_intermediate_width: moe_intermediate.clone() / tensor_parallel_size.clone(),
                shared_intermediate_width: moe_intermediate.clone() * model.n_shared_experts / tensor_parallel_size.clone() }
        };
        let routing = ExpertRouting {
            num_experts,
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
        let dense_intermediate = Dim::param("intermediate", model.intermediate_size) / tensor_parallel_size.clone();
        let layers = (0..model.num_layers)
            .map(|layer| {
                let index = layer as usize;
                let attention = if model.is_kda(layer) {
                    Attention::Kda(KdaAttentionBlock::new(index, model, &tensor_parallel_size, !parallel.kernel_path.kda_qkv_copies, constants))
                } else {
                    Attention::Dsa(DsaAttentionBlock::with_kernel_path(index, model, parallel, paths.dsa))
                };
                let ffn = if model.is_dense(layer) {
                    Ffn::Dense(MlpBlock::new(index, "dense_ffn", &hidden, dense_intermediate.clone(), dense_precision, constants.swiglu_limit))
                } else {
                    Ffn::Moe(MoeBlock::new(index, &hidden, &moe_partition, routing.clone(), routed_precision, shared_precision, paths.moe))
                };
                let [attention_mhc, ffn_mhc] = declare_layer_mhc(index, &hc_mult, &hidden, constants);
                DecoderLayerBlock { attention_mhc, attention, ffn_mhc, ffn }
            })
            .collect();
        assert!(model.vocab_size % tp_size == 0, "vocab {} 不能被 TP {tp_size} 整除", model.vocab_size);
        Glm53Flash {
            embedding: dsl::parameter("embedding.weight", vec![Dim::param("vocab", model.vocab_size) / tensor_parallel_size.clone(), hidden.clone()], DType::Bf16),
            layers,
            final_norm: dsl::parameter("final_norm.weight", vec![hidden.clone()], DType::Bf16),
            lm_head: dsl::parameter("lm_head.weight", vec![Dim::param("vocab", model.vocab_size) / tensor_parallel_size, hidden.clone()], DType::Bf16),
            hidden,
            hc_mult,
            rms_norm_eps: constants.rms_norm_eps,
            tensor_parallel: CommunicationGroup { rank_count: tp_size, fabric: TENSOR_PARALLEL_FABRIC },
        }
    }

    #[program("forward")]
    fn forward(&self) {
        self.forward_calls();
    }

    /// 一层 KDA 每个请求的状态字节数和精度；没有 KDA 层时是 0。
    pub(super) fn kda_state(&self) -> (u64, KvPrecision) {
        self.layers.iter().find_map(|layer| match &layer.attention {
            Attention::Kda(attention) => Some((attention.state_bytes_per_request(), attention.state_precision())),
            Attention::Dsa(_) => None,
        }).unwrap_or((0, KvPrecision::FP32))
    }

    /// 流水线的一段（[`super::pipeline`]）。中间的 stage 从端口收残差流和上一个子层的输出。
    #[program("stage")]
    pub(super) fn stage(&self, layers: Range<usize>) {
        let (residual_stream, previous) = if layers.start == 0 { (self.embed(), None) } else { self.boundary_ports() };
        let last = layers.end == self.layers.len();
        let (residual_stream, last_output) = self.forward_layers(layers, residual_stream, previous);
        if last {
            self.output_head(residual_stream, last_output);
        } else {
            Self::boundary_outputs(residual_stream, last_output);
        }
    }

    /// 层与层之间传的东西：残差流、上一个子层的输出 `previous_output` 和混合系数 `post_mix`、`comb_mix`。
    fn boundary_ports(&self) -> (Tensor, Option<PendingPost>) {
        let residual_stream = self.residual_stream_port();
        let output = dsl::input_port("previous_output", vec![Extent::BatchRows(RowCountSource::PaddedTokens), Extent::Fixed(self.hidden.clone())], DType::Bf16, false);
        (residual_stream, Some(PendingPost { output, mix: MhcMix::input_ports(RowCountSource::PaddedTokens, &self.hc_mult) }))
    }

    /// [`Self::boundary_ports`] 的另一头。
    fn boundary_outputs(residual_stream: Tensor, last_output: PendingPost) {
        dsl::output_port("residual_stream", vec![residual_stream]);
        dsl::output_port("output", vec![last_output.output]);
        last_output.mix.output_ports();
    }

    fn residual_stream_port(&self) -> Tensor {
        dsl::input_port("residual_stream", op::residual_stream_shape(RowCountSource::PaddedTokens, self.hc_mult.clone(), self.hidden.clone()), DType::Bf16, false)
    }

    /// 只有 `layers` 这一段连续层的程序：层与层之间传的东西（[`Self::boundary_ports`]）是输入、输出端口，中间按 forward 的方式逐层传。
    #[program("layers")]
    fn layer_range(&self, layers: Range<usize>) {
        let (residual_stream, previous) = if layers.start == 0 { (self.residual_stream_port(), None) } else { self.boundary_ports() };
        let (residual_stream, last_output) = self.forward_layers(layers, residual_stream, previous);
        Self::boundary_outputs(residual_stream, last_output);
    }

    /// forward 程序里的全部调用（不开程序）。测试把它整段放进 `dsl::when`。
    fn forward_calls(&self) {
        let residual_stream = self.embed();
        let (residual_stream, last_output) = self.forward_layers(0..self.layers.len(), residual_stream, None);
        self.output_head(residual_stream, last_output);
    }

    /// 词向量展开成 hc_mult 路残差流。
    fn embed(&self) -> Tensor {
        // Sim 的 DType 没有整数 32 位；token id 不计价，借 Fp32 表示每个 4 字节。
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::PaddedTokens)], DType::Fp32, false);
        // vocab 并行的 embedding：每个 rank 查自己那段，all-reduce 合成完整的行。
        let embedded = op::embedding("embedding", token_ids, self.embedding);
        let embedded = sublayer_all_reduce("embedding_all_reduce", embedded, self.tensor_parallel);
        op::copy_streams("hc_expand", embedded, self.hc_mult.clone())
    }

    /// 返回 (残差流, 最后一层 FFN 留下的)。
    fn forward_layers(&self, layers: Range<usize>, mut residual_stream: Tensor, mut previous: Option<PendingPost>) -> (Tensor, PendingPost) {
        for index in layers {
            let (next_residual_stream, output) = dsl::in_layer(index, || self.layers[index].forward(residual_stream, previous, self.tensor_parallel));
            residual_stream = next_residual_stream;
            previous = Some(output);
        }
        (residual_stream, previous.expect("至少一层"))
    }

    fn output_head(&self, residual_stream: Tensor, PendingPost { output, mix }: PendingPost) {
        let residual_stream = op::mhc_terminal_post("final_mhc_post", output, residual_stream, mix, MHC_STREAM_UPDATE);
        let contracted = op::mean_of_streams("hc_contract_mean", residual_stream);
        let normed = op::rms_norm("final_norm", contracted, self.final_norm, self.rms_norm_eps);
        let last_tokens = dsl::view_with_rows(normed, RowCountSource::Requests, "last_tokens");
        let logits = op::gemm("lm_head", last_tokens, self.lm_head.transposed(), GemmOutput::New);
        dsl::output_port("logits", vec![self.gather_logits(logits)]);
    }

    /// 各 rank 的一段词表收成完整的 logits，每个 rank 都有一份。
    ///
    /// 出处（vLLM 5629b2614）：`model_executor/layers/logits_processor.py` 的 `_gather_logits`、`distributed/device_communicators/cuda_communicator.py` 的 `all_gather`。
    fn gather_logits(&self, shard: Tensor) -> Tensor {
        if self.tensor_parallel.rank_count == 1 {
            return shard;
        }
        let gathered = op::all_gather_as_all_reduce("logits_all_gather", shard, self.tensor_parallel);
        let several_rows = BatchPredicate::row_count_at_most(RowCountSource::Requests, 1).negated();
        let copied = dsl::when(&several_rows, || {
            let row_bytes = gathered.last_dim().get() * gathered.dtype().size_bytes();
            let cost = RowwiseOpCost {
                input_bytes_per_row: COPY_PRICED_ROW_BYTES, output_bytes_per_row: COPY_PRICED_ROW_BYTES, launch_count: 1, kernel_runs: true,
                rows: RowwiseOpRowCount::Repacked { rows: RowCountSource::Requests, row_bytes, priced_row_bytes: COPY_PRICED_ROW_BYTES },
            };
            let output = NewOutput { name: format!("{LOGITS_LAYOUT_COPY_CALL}.output"), shape: gathered.shape(), dtype: gathered.dtype() };
            let math = OpMath::GatheredRanksToRows { rank_count: self.tensor_parallel.rank_count };
            launch(LOGITS_LAYOUT_COPY_CALL, math, OperandNames { reads: &["input"], writes: &["output"] }, &[gathered], vec![output], &[], cost)[0]
        });
        dsl::select(&several_rows, copied, gathered, "logits")
    }
}

// ───────────────────────── 接到 Sim ─────────────────────────

pub struct UnisonGlm53FlashTpModel {
    pub name: String,
    pub tp_size: u16,
    max_model_len: u32,
    cudagraph_capture_sizes: Vec<u32>,
    query_shard_rule: Option<QueryShardRule>,
    kv_cache_layout: KvCacheLayout,
    /// 部署给的权重布局（`unison::deployment` 填）；只用于报告，不参与计时。
    pub weight_layout: Option<WeightLayout>,
    forward: CompiledProgram,
}

pub fn build(model_name: String, model: &Glm53FlashModelCfg, parallel: &Glm53FlashVllmParallel, demand: &ExpertDemand, constants: &ConfigConstants, folding: LayerFolding, bridge: &PerfApiBridge)
    -> Result<UnisonGlm53FlashTpModel, BuildError> {
    build_with_paths(model_name, model, parallel, demand, constants, KernelPaths::default(), folding, bridge)
}

#[allow(clippy::too_many_arguments)]
pub fn build_with_paths(model_name: String, model: &Glm53FlashModelCfg, parallel: &Glm53FlashVllmParallel, demand: &ExpertDemand, constants: &ConfigConstants, paths: KernelPaths,
    folding: LayerFolding, bridge: &PerfApiBridge)
    -> Result<UnisonGlm53FlashTpModel, BuildError> {
    let tensor_parallel_size = u32::from(parallel.tp_size);
    if let Some(reason) = fused_all_reduce_refusal(&["flashinfer_mnnvl"], &parallel.gpu_name, tensor_parallel_size) {
        return Err(BuildError::InvalidProgram { program: model_name, reason: format!("tp_size {tensor_parallel_size}: {reason}") });
    }
    let (mut kda_state_bytes, mut kda_state_precision) = (0, KvPrecision::FP32);
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(query_shard::PROVIDED_ROW_COUNTS);
        let network = Glm53Flash::new(model, parallel, demand, constants, paths);
        (kda_state_bytes, kda_state_precision) = network.kda_state();
        network.forward();
    });
    let forward = CompiledProgram::build(&recording, "forward", &model_name, folding, &with_strided_copy_backends(backend_defaults_for(model.quant, Some(&paths.dsa)), &recording), bridge)?;
    // KV cache 还没进 DSL 的张量里：布局沿用原 arch 的函数，KDA 每请求状态字节取自 DSL 的状态张量。
    let dsa_layers = model.num_dsa_layers();
    let kda_layers = model.kda_layers.len() as u32;
    let kv_cache_layout = hybrid_kv_cache_layout(model, kda_state_bytes, kda_state_precision, dsa_layers, kda_layers, kda_layers.div_ceil(dsa_layers.max(1)), 1,
        hybrid_block_tokens(kda_state_bytes, u64::from(model.kv_lora_rank)), parallel.tp_size);
    let mut cudagraph_capture_sizes = parallel.cudagraph_capture_sizes.clone();
    cudagraph_capture_sizes.sort_unstable();
    cudagraph_capture_sizes.dedup();
    Ok(UnisonGlm53FlashTpModel { name: model_name, tp_size: parallel.tp_size, max_model_len: parallel.max_model_len, cudagraph_capture_sizes,
        query_shard_rule: paths.dsa.query_shard_rule(model, tensor_parallel_size), kv_cache_layout, weight_layout: None, forward })
}

/// 一段连续层的程序的名字（[`Glm53Flash::layer_range`]）。
pub const LAYER_RANGE_PROGRAM: &str = "layers";

/// 录制并编译只含 `layers` 这一段连续层的程序，给执行 IR 导出用（[`crate::unison::export`]）。TP1 没有 all-reduce。
/// call_backends：换掉几个调用的默认 backend（调用名, backend）。
#[allow(clippy::too_many_arguments)]
pub fn build_layer_range(model: &Glm53FlashModelCfg, parallel: &Glm53FlashVllmParallel, demand: &ExpertDemand, constants: &ConfigConstants, paths: KernelPaths, layers: Range<u32>,
    call_backends: &[(&str, &'static str)], bridge: &PerfApiBridge)
    -> Result<(Recording, CompiledProgram), BuildError> {
    if layers.is_empty() || layers.end > model.num_layers {
        return Err(BuildError::InvalidProgram { program: LAYER_RANGE_PROGRAM.to_string(), reason: format!("模型有 {} 层，不能取第 {layers:?} 层", model.num_layers) });
    }
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(query_shard::PROVIDED_ROW_COUNTS);
        Glm53Flash::new(model, parallel, demand, constants, paths).layer_range(layers.start as usize..layers.end as usize)
    });
    let mut backends = with_strided_copy_backends(backend_defaults_for(model.quant, layers.clone().any(|layer| !model.is_kda(layer)).then_some(&paths.dsa)), &recording);
    for &(call, backend) in call_backends {
        backends = backends.call(call, &[backend]);
    }
    let compiled = CompiledProgram::build(&recording, LAYER_RANGE_PROGRAM, "layers", LayerFolding::AdjacentIdentical, &backends, bridge)?;
    Ok((recording, compiled))
}

impl UnisonGlm53FlashTpModel {
    pub fn forward_program(&self) -> &CompiledProgram {
        &self.forward
    }

    fn iteration_batch(&self, batch: &UnifiedArchInput) -> IterationBatch {
        normalize_input(batch, self.max_model_len, &self.cudagraph_capture_sizes).unwrap_or_else(|reason| panic!("invalid GLM-5.3 input: {reason}"));
        let iteration = graph_batch(batch, &self.cudagraph_capture_sizes);
        match &self.query_shard_rule {
            Some(rule) => rule.attach_share_and_rows(iteration),
            None => iteration,
        }
    }
}

/// 一个 rank 的批次（输入已经查过）：短 append 归到 decode，补齐到捕获尺寸；纯 decode 且放得进时整张图重放。
pub(super) fn graph_batch(batch: &UnifiedArchInput, cudagraph_capture_sizes: &[u32]) -> IterationBatch {
    let mut iteration = IterationBatch::from_group(&batch.groups[0]).with_short_appends_as_decodes().with_graph_padding(cudagraph_capture_sizes);
    iteration.replays_full_graph = iteration.is_pure_decode() && fits_capture(cudagraph_capture_sizes, iteration.token_count);
    iteration
}

impl IterwiseUnifiedModel for UnisonGlm53FlashTpModel {
    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        normalize_input(batch, self.max_model_len, &self.cudagraph_capture_sizes).map(|_| ())
    }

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
        self.tp_size
    }

    fn num_attn_shards(&self) -> u16 {
        self.tp_size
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

/// 对照原 arch。两边的层折叠不同（原 arch 把不相邻的同构层归成一组），slot 数和名字不同，所以按
/// (L1 kind, config 的值) 分组比较：每组的 slot 次数（乘上外层 Scale）、每组的 time/flops/bytes 总量，以及迭代总和。
#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use super::*;
    use crate::arch::contract::ArchGroupInput;
    use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe as original;
    use crate::timing::routing::RoutingDistribution;
    use crate::timing::{CostNode, CostTree};
    use crate::unison::report;

    fn model_cfg() -> Glm53FlashModelCfg {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash.json");
        Glm53FlashModelCfg::from_json(&path).unwrap()
    }

    /// 与 public preset 相同的 CUDA graph 捕获尺寸。
    fn capture_sizes() -> Vec<u32> {
        let mut sizes = vec![1, 2, 4];
        sizes.extend((8..=256).step_by(8));
        sizes.extend((272..=2048).step_by(16));
        sizes
    }

    fn parallel(tp_size: u16, enable_expert_parallel: bool) -> Glm53FlashVllmParallel {
        Glm53FlashVllmParallel {
            tp_size,
            enable_expert_parallel,
            max_model_len: 65536,
            gpu_name: "NVIDIA B200".into(),
            cudagraph_capture_sizes: capture_sizes(),
            kernel_path: Default::default(),
        }
    }

    /// public preset 的 balanced_c32 路由 corpus 在本地 HF 缓存里的路径（`hf://` 由 launcher 解析，这里直接读缓存）。
    fn corpus_path() -> String {
        format!("{}/.cache/huggingface/hub/datasets--UW-SyFI--servingstudio-workload/snapshots/c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/glm53_flash_fp8/vllm/balanced_c32/capture/20260924/manifest.json",
            std::env::var("HOME").unwrap())
    }

    /// 与 public preset 的 balanced_c32 相同的路由 corpus（profile.db 的 fused MoE 行按它采样）；
    /// 没有缓存时退回 uniform 分布（只够结构测试，数值测试会缺行）。
    fn demand() -> ExpertDemand {
        let corpus = &corpus_path();
        ExpertDemand::corpus(corpus, 1, 0..model_cfg().num_moe_layers() as usize)
            .unwrap_or_else(|_| ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42))
    }

    const DEPLOYMENTS: [(u16, bool); 3] = [(4, true), (4, false), (8, true)];

    const FOLDINGS: [LayerFolding; 2] = [LayerFolding::AdjacentIdentical, LayerFolding::AllIdentical];

    fn build_both(tp_size: u16, expert_parallel: bool, folding: LayerFolding, bridge: &PerfApiBridge) -> (original::Glm53FlashVllmModel, UnisonGlm53FlashTpModel) {
        let model = model_cfg();
        let parallel = parallel(tp_size, expert_parallel);
        let configs = original::build_configs(&model, &parallel, &demand()).unwrap();
        let before = original::build("glm".to_string(), original::resolve_configs(&configs), bridge).unwrap();
        let after = build("glm".to_string(), &model, &parallel, &demand(), &ConfigConstants::default(), folding, bridge).unwrap();
        (before, after)
    }

    /// 每个 slot 在一次迭代里算几次：外层所有 Scale 的乘积（Scale{0} 记 0）。
    fn slot_multipliers(tree: &CostTree) -> Vec<u32> {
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
    fn slot_keys(tree: &CostTree) -> Vec<String> {
        tree.slots.iter().map(|slot| format!("{} {}", slot.kind, values(&slot.kernel_config))).collect()
    }

    fn counts(tree: &CostTree) -> BTreeMap<String, u32> {
        let mut counts = BTreeMap::new();
        for (key, multiplier) in slot_keys(tree).into_iter().zip(slot_multipliers(tree)) {
            *counts.entry(key).or_insert(0) += multiplier;
        }
        counts
    }

    #[test]
    fn kernel_counts_match_original_arch() {
        let bridge = PerfApiBridge::structure_only();
        for (tp_size, expert_parallel) in DEPLOYMENTS {
          for folding in FOLDINGS {
            let (before, after) = build_both(tp_size, expert_parallel, folding, &bridge);
            let (expected, actual) = (counts(&before.cost_tree()), counts(after.forward_program().tree()));
            let keys: std::collections::BTreeSet<&String> = expected.keys().chain(actual.keys()).collect();
            let differences: Vec<String> = keys.into_iter()
                .filter(|key| expected.get(*key) != actual.get(*key))
                .map(|key| format!("  {:?} → {:?}  {key}", expected.get(key), actual.get(key)))
                .collect();
            assert!(differences.is_empty(), "tp={tp_size} ep={expert_parallel} {folding:?} 次数不同（原 → DSL）：\n{}", differences.join("\n"));
          }
        }
    }

    fn group(prefill_chunk_pairs: Vec<(u32, u32)>, decode_kv_lens: Vec<u32>) -> UnifiedArchInput {
        let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|(_, appended_tokens)| appended_tokens).sum();
        let decode_tokens = decode_kv_lens.len() as u32;
        let total_kv_len = prefill_chunk_pairs.iter().map(|(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens).sum::<u32>() + decode_kv_lens.iter().sum::<u32>();
        UnifiedArchInput {
            groups: vec![ArchGroupInput { batch_tokens: prefill_tokens + decode_tokens, prefill_tokens, decode_tokens, prefill_chunk_pairs, decode_kv_lens, total_kv_len }],
            redistributed_prefix_tokens: Vec::new(),
            back_pass: None,
            tokens_per_source_rank: vec![prefill_tokens + decode_tokens],
        }
    }

    fn batches() -> Vec<(&'static str, UnifiedArchInput)> {
        vec![
            ("decode_37", group(vec![], (0..37).map(|request| 900 + 211 * request).collect())),
            ("decode_300", group(vec![], (0..300).map(|request| 2000 + 97 * request).collect())),
            ("prefill", group(vec![(0, 3000), (0, 1000)], vec![])),
            ("mixed", group(vec![(20000, 1024), (0, 200)], (0..60).map(|request| 4000 + 301 * request).collect())),
            ("long_prefill", group(vec![(0, 16384)], vec![])),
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

    fn close(expected: f64, actual: f64) -> bool {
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
    fn compare_batch(context: &str, before: &original::Glm53FlashVllmModel, after: &UnisonGlm53FlashTpModel, batch: &UnifiedArchInput) -> BTreeMap<String, [f64; 3]> {
        let (before_tree, after_tree) = (before.cost_tree(), after.forward_program().tree());
        let (mut before_slots, mut after_slots, mut scratch) = (Vec::new(), Vec::new(), Vec::new());
        let before_total = before.eval_iter(batch, &mut before_slots, &mut scratch);
        let after_total = after.eval_iter(batch, &mut after_slots, &mut scratch);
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
        for (tp_size, expert_parallel) in DEPLOYMENTS {
          for folding in FOLDINGS {
            let (before, after) = build_both(tp_size, expert_parallel, folding, &bridge);
            for (batch_name, batch) in batches() {
                compare_batch(&format!("tp={tp_size} ep={expert_parallel} {folding:?} {batch_name}"), &before, &after, &batch);
            }
          }
        }
    }

    /// 短 append（前缀后只追加 1 个 token）按 decode 跑，以及上下文都不超过 index_topk（2048）的 decode：
    /// 不重放整图时跳过 indexer；重放整图，或同批有更长的请求（decode 或 prefill）时照跑。
    fn short_batches() -> Vec<(&'static str, UnifiedArchInput, ExpectedPath)> {
        let short_contexts = |count: u32| (0..count).map(|request| 300 + request * 7 % 1700).collect::<Vec<u32>>();
        let long_contexts = |count: u32| (0..count).map(|request| 4000 + 301 * request).collect::<Vec<u32>>();
        vec![
            ("append_1_pure_decode", group(vec![(6000, 1), (900, 1)], long_contexts(20)), ExpectedPath { decode_indexer: true, chunk_prefill: false, recurrent_decode: true }),
            ("append_1_with_prefill", group(vec![(6000, 1), (0, 1500), (900, 1)], long_contexts(20)), ExpectedPath { decode_indexer: true, chunk_prefill: true, recurrent_decode: false }),
            ("append_1_only", group(vec![(3000, 1)], vec![]), ExpectedPath { decode_indexer: true, chunk_prefill: false, recurrent_decode: true }),
            ("append_1_longest", group(vec![(3000, 1), (0, 500)], short_contexts(20)), ExpectedPath { decode_indexer: true, chunk_prefill: true, recurrent_decode: false }),
            ("one_token_prompt", group(vec![(0, 1)], short_contexts(20)), ExpectedPath { decode_indexer: false, chunk_prefill: true, recurrent_decode: false }),
            ("short_decode_replay", group(vec![], short_contexts(40)), ExpectedPath { decode_indexer: true, chunk_prefill: false, recurrent_decode: true }),
            ("short_decode_eager", group(vec![], short_contexts(2050)), ExpectedPath { decode_indexer: false, chunk_prefill: false, recurrent_decode: true }),
            ("short_decode_short_prefill", group(vec![(0, 700)], short_contexts(40)), ExpectedPath { decode_indexer: false, chunk_prefill: true, recurrent_decode: false }),
            ("short_decode_at_topk", group(vec![(1, 2047)], vec![2048, 5]), ExpectedPath { decode_indexer: false, chunk_prefill: true, recurrent_decode: false }),
            ("short_decode_long_prefill", group(vec![(0, 3000)], short_contexts(40)), ExpectedPath { decode_indexer: true, chunk_prefill: true, recurrent_decode: false }),
            ("short_append_1_short_prefill", group(vec![(1200, 1), (0, 700)], short_contexts(8)), ExpectedPath { decode_indexer: false, chunk_prefill: true, recurrent_decode: false }),
        ]
    }

    #[test]
    #[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib unison -- --ignored"]
    fn short_decode_metrics_match_original_arch() {
        let bridge = PerfApiBridge::new().unwrap();
        for (tp_size, expert_parallel) in DEPLOYMENTS {
            let (before, after) = build_both(tp_size, expert_parallel, LayerFolding::AllIdentical, &bridge);
            for (batch_name, batch, expected_path) in short_batches() {
                let context = format!("tp={tp_size} ep={expert_parallel} {batch_name}");
                assert_path(&context, &compare_batch(&context, &before, &after, &batch), &expected_path);
            }
        }
    }

    /// 按 token 分 prefill query：条件成立的迭代多出两次交换、稀疏 attention 按全部头算；不成立的迭代和 ByHeads 逐项相同。
    #[test]
    #[ignore = "需要 profile.db（含 TP4、每 rank 16 头的 sparse_mla_shard_q 行）和 Python perf_api"]
    fn sharding_the_prefill_query_shortens_long_prefills() {
        let bridge = PerfApiBridge::new().unwrap();
        let (model, mut parallel) = (model_cfg(), parallel(4, true));
        parallel.kernel_path.mla_layout_copies = false;
        let built = |prefill_query_sharding| {
            let paths = KernelPaths { dsa: DsaKernelPath { prefill_query_sharding, ..Default::default() }, ..Default::default() };
            build_with_paths("glm".into(), &model, &parallel, &demand(), &ConfigConstants::default(), paths, LayerFolding::AllIdentical, &bridge).unwrap()
        };
        let (by_heads, by_tokens) = (built(PrefillQuerySharding::ByHeads), built(PrefillQuerySharding::ByTokens));
        let long_contexts = |count: usize| vec![3000; count];
        for (name, batch, sharded) in [
            ("prefill", group(vec![(2048, 2048)], vec![]), true),
            ("mixed", group(vec![(2112, 1984)], long_contexts(64)), true),
            ("short_prefill", group(vec![(0, 1024), (0, 1024)], vec![]), false),
            ("decode", group(vec![], long_contexts(64)), false),
        ] {
            let (mut slots, mut scratch) = (Vec::new(), Vec::new());
            let before = by_heads.eval_iter(&batch, &mut slots, &mut scratch).m.time_ms;
            let after = by_tokens.eval_iter(&batch, &mut slots, &mut scratch).m.time_ms;
            println!("{name:14} by_heads {before:.4} ms  by_tokens {after:.4} ms");
            if sharded { assert!(after < before, "{name}") } else { assert!(close(f64::from(before), f64::from(after)), "{name}: {before} vs {after}") }
        }
    }

    fn record_network(predicate: Option<&BatchPredicate>) -> Recording {
        let model = model_cfg();
        let parallel = parallel(4, true);
        dsl::record(&parallel.gpu_name, || {
            let network = Glm53Flash::new(&model, &parallel, &demand(), &ConfigConstants::default(), KernelPaths::default());
            match predicate {
                Some(predicate) => forward_under(&network, predicate),
                None => network.forward(),
            }
        })
    }

    /// 整个 forward（含复合 op kpool 稀疏 MLA、prefill indexer、mHC terminal post）放进 `dsl::when`。
    #[program("forward")]
    fn forward_under(network: &Glm53Flash, predicate: &BatchPredicate) {
        dsl::when(predicate, || network.forward_calls());
    }

    /// 谓词不成立：每个 slot 都在、指标为零，记录的 Input 与执行时相同、个数等于 slot 数，不记录 Input 时也写零；
    /// 谓词成立：与不包 when 时逐 slot 相同。
    #[test]
    #[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib unison -- --ignored"]
    fn compound_ops_under_when() {
        let bridge = PerfApiBridge::new().unwrap();
        let backend_defaults = backend_defaults(model_cfg().quant);
        let compile = |recording: &Recording| CompiledProgram::build(recording, "forward", "glm", LayerFolding::AdjacentIdentical, &backend_defaults, &bridge).unwrap();
        // 非空批次里 token 数总大于 0：这个谓词总不成立，它的否定总成立。
        let never = BatchPredicate::row_count_at_most(RowCountSource::Tokens, 0);
        let plain = compile(&record_network(None));
        let skipped = compile(&record_network(Some(&never)));
        let taken = compile(&record_network(Some(&never.negated())));
        let manifest = plain.manifest();
        assert_eq!(skipped.manifest().slots, manifest.slots, "包进 when 不改变 slot");
        for compound_slot in ["dsa.sparse_mla.prefill", "dsa.indexer.topk_prefill", "final_mhc_post"] {
            assert!(manifest.slots.iter().any(|slot| slot.name.ends_with(compound_slot)), "程序里应有 {compound_slot}");
        }
        for (batch_name, batch) in batches() {
            let batch = IterationBatch::from_group(&batch.groups[0]).with_graph_padding(&capture_sizes());
            let (mut plain_slots, mut plain_inputs, mut scratch) = (Vec::new(), Vec::new(), Vec::new());
            let plain_total = plain.eval_with_inputs(&batch, &mut plain_slots, &mut scratch, &mut plain_inputs);

            let (mut skipped_slots, mut skipped_inputs) = (Vec::new(), Vec::new());
            let skipped_total = skipped.eval_with_inputs(&batch, &mut skipped_slots, &mut scratch, &mut skipped_inputs);
            assert_eq!(skipped_inputs.len(), skipped.n_slots(), "{batch_name}: 记录模式下每个 slot 一个 Input");
            for (index, metrics) in skipped_slots.iter().enumerate() {
                assert!(metrics.m.time_ms == 0.0 && metrics.m.flops == 0.0 && metrics.m.bytes == 0.0, "{batch_name} slot {index} {} 应为零", manifest.slots[index].name);
            }
            assert_eq!(skipped_total.m.time_ms, 0.0, "{batch_name} 总时间");
            for (index, (expected, actual)) in plain_inputs.iter().zip(&skipped_inputs).enumerate() {
                assert_eq!(serde_json::to_string(expected).unwrap(), serde_json::to_string(actual).unwrap(),
                    "{batch_name} slot {index} {}: 不成立时记录的 Input 应与执行时相同", manifest.slots[index].name);
            }
            let mut unrecorded_slots = Vec::new();
            skipped.eval(&batch, &mut unrecorded_slots, &mut scratch);
            assert!(unrecorded_slots.iter().all(|metrics| metrics.m.time_ms == 0.0 && metrics.m.flops == 0.0 && metrics.m.bytes == 0.0), "{batch_name}: 不记录 Input 时也写零");

            let (mut taken_slots, mut taken_inputs) = (Vec::new(), Vec::new());
            let taken_total = taken.eval_with_inputs(&batch, &mut taken_slots, &mut scratch, &mut taken_inputs);
            for (index, (expected, actual)) in plain_slots.iter().zip(&taken_slots).enumerate() {
                let context = format!("{batch_name} slot {index} {}", manifest.slots[index].name);
                assert_eq!((expected.m.time_ms, expected.m.flops, expected.m.bytes, expected.backend_index),
                    (actual.m.time_ms, actual.m.flops, actual.m.bytes, actual.backend_index), "{context}");
            }
            assert_eq!(serde_json::to_string(&taken_inputs).unwrap(), serde_json::to_string(&plain_inputs).unwrap(), "{batch_name}: 成立时 Input 与不包 when 相同");
            assert_eq!(plain_total.m.time_ms, taken_total.m.time_ms, "{batch_name} 总时间");
            println!("{batch_name:12} {} slots  when 成立 {:.4} ms  不成立 {:.4} ms", skipped.n_slots(), taken_total.m.time_ms, skipped_total.m.time_ms);
        }
    }

    /// 含 when / select / start_async / per_rank 的推理程序：内存时间线标为近似，列出每种结构。
    #[test]
    fn memory_timeline_is_marked_approximate() {
        let recording = record_network(None);
        let batch = IterationBatch::from_group(&batches()[0].1.groups[0]).with_graph_padding(&capture_sizes());
        let memory = report::program_memory(&recording, recording.program_index("forward"), &batch);
        let report::MemoryAccuracy::Approximate { reasons } = &memory.accuracy else { panic!("GLM TP 的内存时间线应标为近似") };
        for structure in ["dsl::when", "dsl::select", "dsl::start_async", "dsl::per_rank"] {
            assert!(reasons.iter().any(|reason| reason.contains(structure)), "原因里应有 {structure}：{reasons:?}");
        }
        println!("GLM TP forward 峰值 {:.0} MiB，{}", report::mib(memory.peak), memory.accuracy);
    }

}
