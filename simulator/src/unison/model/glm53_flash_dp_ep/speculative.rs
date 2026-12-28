//! GLM-5.3-Flash NVFP4 DP attention + EP MoE 用 DFlash2 块 draft 做投机解码：`arch/glm53_flash_vllm_nvfp4_dflash2.rs` 的 DSL 版本。
//!
//! 一次迭代：target 对每个 decode 请求验证 draft_tokens + 1 行（与普通解码同一个 [`Glm53FlashDpEp`]，宽度是部署参数）→
//! RecoverSSM 验证时把接受的行提交进 KDA 状态 → 每个 DP rank 各自 draft 下一块。后两段都是各 rank 并发，墙钟取最慢的。
//!
//! 引擎规则在 [`UnisonGlm53FlashDflash2Model::iteration_batch`] 里算好：attention 的行、提交用的请求、draft 三段的行各是一个
//! named batch。

use crate::contract::{DsaCpFacts, DsaCpScope, SpeculativeArchInput, SpeculativeUnifiedModel};
use crate::unison::model::glm53_flash_dp_ep::config::design_kernels;
use crate::unison::model::glm53_flash_dp_ep::config::Glm53FlashDpAttnEpParallel;
use crate::unison::model::glm53_flash_config::kda_cache_group_layers;
use crate::unison::model::glm53_flash_dp_ep::config::{Glm53FlashDflash2Kernels, VLLM_FORK_KERNELS, verify_batch};
use crate::contract::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision, ModelRole};
use crate::contract::weight_layout::WeightLayout;
use crate::unison::model::glm53_flash_config::Glm53FlashModelCfg;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::{
    BatchedGemmStaticFp8QuantSpec, DsaFp32SplitStateUpdateSpec, DsaPersistentTopkDecodeSpec, DsaPooledTopkPageTableSpec, DsaTopkPrefillSpec,
    Fp32RowSplitLayerNormSpec, GdnCausalConvPrefillSpec, HadamardFp8QuantWeightScaleSpec, KdaChunkPrefillSpec, KdaRecoverSSMCommitSpec,
    KdaRecoverSSMConvVerifySpec, KdaRecoverSSMVerifySpec, MegaMoeSpec, MhcFusedPostPreRmsNormSpec, MhcFusedSumPostPreRmsNormSpec, Nvfp4FusedMoeSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostManifest, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::dsl::{self, program};
use crate::common::Fabric;
use crate::unison::op::CommunicationGroup;
use crate::unison::model::dflash2_draft::{draft_batches, Dflash2Draft, Dflash2DraftChain, DraftAttention, DraftTopk};
use crate::unison::model::query_shard::DEFAULT_MIN_PREFILL_TOKENS;
use crate::unison::model::glm53_flash_tp::dsa::{DsaKernelPath, PrefillQuerySharding, ShortPrefillAttention};
use crate::unison::model::glm53_flash_tp::kda::{KdaAttentionBlock, KdaVerify, KdaVerifyMethod};
use crate::unison::op::dsa::DecodeIndexerPricing;
use crate::unison::model::dflash2_draft::checkpoint::GLM53_FLASH_DFLASH2;
use crate::unison::model::glm53_flash_config::cute_recoverssm_serves;
use crate::unison::model::glm53_flash_config::Glm53DsaFront;
use crate::unison::model::glm53_flash_config::KdaSpecVerify;

use super::context_parallel::{self, check_chunks};
use super::model::{check, check_deployment, shared_backends, sorted_capture_sizes, verify_rank_batches, Glm53FlashDpEp, ServingPath, LOGITS_ROWS, Q_ABSORB_BACKENDS};
use super::moe::{MoeExchange, MoeKernelPath, SCHEDULED_ROWS};

/// 这一迭代调度的 decode 请求和它们接受的行数，RecoverSSM 的提交按它计价（attention 批次还含并进来的短 append）。
const COMMIT_BATCH: &str = "commit";
/// vLLM fork 对不超过 64 行的 decode indexer 批次用的 top-k。
const COOPERATIVE_TOPK: &[&str] = &["vllm_cuda_cooperative"];

/// 投机部署在 DP / EP 形状之外的选择。
#[derive(Clone)]
pub struct Dflash2Deployment {
    pub draft_tokens: u32,
    pub kda_verify: KdaSpecVerify,
    /// KDA 状态池的 dtype。
    pub kda_state_dtype: DType,
    pub kda_gate_up_merged: bool,
    /// DSA 前段哪几次发射合成一次，各自的 backend。
    pub dsa_front: Glm53DsaFront,
    /// router、共享专家的走法；overlap 取 kernels 的。
    pub moe: MoeKernelPath,
    /// EP 的收发走固定模式的 MNNVL 交换，而不是 vLLM 的 pynccl 集合通信（MegaMoe 时没有这两次收发）。
    pub fixed_expert_exchange: bool,
    /// 见 [`ServingPath::kda_group_size`]。
    pub kda_group_size: u32,
    /// 见 [`ServingPath::context_parallel`]。
    pub context_parallel: Option<DsaCpScope>,
    pub draft_chain: Dflash2DraftChain,
    pub kernels: Glm53FlashDflash2Kernels,
}

impl Dflash2Deployment {
    /// vLLM fork 实际跑的部署（selector 的默认值）：KDA 逐位置验证、fp32 状态池、DSA 逐个发射。
    pub fn vllm_fork(draft_tokens: u32) -> Self {
        Dflash2Deployment {
            draft_tokens,
            kda_verify: KdaSpecVerify::RecurrentPerPosition,
            kda_state_dtype: DType::Fp32,
            kda_gate_up_merged: false,
            dsa_front: Glm53DsaFront::default(),
            moe: MoeKernelPath { router_gate_once: true, input_copy: false, ..MoeKernelPath::default() },
            fixed_expert_exchange: false,
            kda_group_size: 1,
            context_parallel: None,
            draft_chain: Dflash2DraftChain {
                attention: DraftAttention::Fa4Fp8Split32,
                topk: DraftTopk::Flashinfer,
                context_kv_store: false,
                qk_norm_rope_kv_write: false,
                conv_residual_norm: false,
            },
            kernels: VLLM_FORK_KERNELS,
        }
    }

    /// 设计部署（`arch/glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2.rs` 的 `target_selector`）：KDA 用 RecoverSSM 在 bf16
    /// 状态池上验证、每 kda_group_size 个 rank 一组切头，DSA 前段、draft 链和 MoE 之后的相加都用融合的 kernel。exchange 是固定
    /// 模式的收发，或 MegaMoe。
    pub fn fused_design(draft_tokens: u32, kda_group_size: u32, exchange: MoeExchange) -> Self {
        Dflash2Deployment {
            kda_verify: KdaSpecVerify::Recoverssm,
            kda_state_dtype: DType::Bf16,
            kda_gate_up_merged: true,
            dsa_front: Glm53DsaFront {
                hidden_split_state_writer: Some("triton"),
                q_lora_hadamard_epilogue: Some("triton"),
                q_absorb_fp8: Some("cuda_tcgen05"),
                topk_page_table: Some("cuda_row_scan_compact"),
            },
            moe: MoeKernelPath { router_gate_once: true, input_copy: false, exchange, sum_in_next_post: exchange == MoeExchange::GatherScatter, ..MoeKernelPath::default() },
            fixed_expert_exchange: exchange == MoeExchange::GatherScatter,
            kda_group_size,
            draft_chain: Dflash2DraftChain {
                attention: DraftAttention::Fa4Fp8NosplitFrom16,
                topk: DraftTopk::ThresholdSmallRows,
                context_kv_store: true,
                qk_norm_rope_kv_write: true,
                conv_residual_norm: true,
            },
            kernels: design_kernels(draft_tokens),
            ..Self::vllm_fork(draft_tokens)
        }
    }

    fn verify_width(&self) -> u32 {
        self.draft_tokens + 1
    }

    /// fork 的 `can_use_cute_recoverssm`：不满足时短卷积和验证分两次发射。
    fn conv_verify_is_fused(&self, model: &Glm53FlashModelCfg, gpu_name: &str) -> bool {
        cute_recoverssm_serves(gpu_name, model.kda_head_dim, model.short_conv_kernel_size, self.verify_width(), self.kda_state_dtype)
    }

    fn dsa_path(&self) -> DsaKernelPath {
        let front = &self.dsa_front;
        DsaKernelPath {
            verify_width: self.verify_width(),
            decode_pricing: DecodeIndexerPricing::PerRequest { cooperative: Some(COOPERATIVE_TOPK) },
            fused_hidden_projection: front.hidden_split_state_writer.is_some(),
            fused_query_projection: front.q_lora_hadamard_epilogue.is_some(),
            absorb_quantizes: front.q_absorb_fp8.is_some(),
            fused_page_table: front.topk_page_table.is_some(),
            short_prefill_attention: ShortPrefillAttention::SparseSelected,
            prefill_query_sharding: PrefillQuerySharding::ByHeads,
            shard_q_min_tokens: DEFAULT_MIN_PREFILL_TOKENS,
        }
    }

    fn serving_path(&self, model: &Glm53FlashModelCfg, gpu_name: &str) -> ServingPath {
        let fused_conv = self.conv_verify_is_fused(model, gpu_name);
        ServingPath {
            kda_verify: Some(KdaVerify {
                width: self.verify_width(),
                method: match self.kda_verify {
                    KdaSpecVerify::RecurrentPerPosition => KdaVerifyMethod::RecurrentPerPosition,
                    KdaSpecVerify::Recoverssm => KdaVerifyMethod::RecoverSsm { fused_conv },
                },
                state_dtype: self.kda_state_dtype,
                merged_gate_up: self.kda_gate_up_merged,
            }),
            dsa: self.dsa_path(),
            moe: MoeKernelPath { shared_experts_overlap: self.kernels.moe_shared_overlap, ..self.moe },
            kda_group_size: self.kda_group_size,
            context_parallel: self.context_parallel,
            backends: self.backends(fused_conv),
        }
    }

    fn backends(&self, fused_conv: bool) -> BackendDefaults {
        let kernels = &self.kernels;
        let front = &self.dsa_front;
        let mut backends = shared_backends()
            .kind::<GdnCausalConvPrefillSpec>(kernels.kda_conv_prefill)
            .kind::<KdaChunkPrefillSpec>(kernels.kda_chunk_prefill)
            .kind::<KdaRecoverSSMVerifySpec>(&["vllm_triton"])
            .kind::<KdaRecoverSSMConvVerifySpec>(kernels.kda_conv_verify)
            .kind::<KdaRecoverSSMCommitSpec>(if fused_conv { kernels.kda_commit } else { &["vllm_triton"] })
            .kind::<Nvfp4FusedMoeSpec>(kernels.routed_moe)
            .kind::<MegaMoeSpec>(&["deepgemm_nvfp4_sm100"])
            .kind::<MhcFusedPostPreRmsNormSpec>(kernels.mhc_post_pre)
            .kind::<MhcFusedSumPostPreRmsNormSpec>(kernels.mhc_sum_post_pre)
            .kind::<DsaPersistentTopkDecodeSpec>(kernels.dsa_topk_decode)
            .kind::<DsaTopkPrefillSpec>(kernels.dsa_topk_prefill)
            .call("moe.router.gate", kernels.router_gate)
            .call("kda.in_proj", kernels.kda_in_out_proj)
            .call("kda.o_proj", kernels.kda_in_out_proj);
        if !self.moe.router_gate_once {
            // Both calls are the same `GateLinear`, so both take its backend.
            backends = backends.call("moe.router.gate_recompute", kernels.router_gate);
        }
        if self.kda_gate_up_merged {
            backends = backends.call("kda.gate_b_proj", &["torch_bmm_packed_lhs"]);
        }
        if self.fixed_expert_exchange {
            backends = backends.call("moe.dispatch_all_gather", &["mnnvl_lamport"]).call("moe.combine_reduce_scatter", &["mnnvl_lamport"]);
        }
        if !self.moe.sum_in_next_post {
            // 末层之后单独的 post 按 fused − pre 计价，两边都用 pre 的 backend（同原 arch），不跟 mhc_post_pre 的候选走。
            backends = backends.call("final_mhc_post", &["vllm_tilelang"]);
        }
        if let Some(writer) = front.hidden_split_state_writer {
            backends = backends.kind::<Fp32RowSplitLayerNormSpec>(&[writer]).kind::<DsaFp32SplitStateUpdateSpec>(&[writer]);
        }
        if let Some(page_table) = front.topk_page_table {
            backends = backends.kind::<DsaPooledTopkPageTableSpec>(&[page_table]);
        }
        if let Some(epilogue) = front.q_lora_hadamard_epilogue {
            backends = backends.kind::<HadamardFp8QuantWeightScaleSpec>(&[epilogue]);
        }
        backends = match front.q_absorb_fp8 {
            Some(absorb) => backends.kind::<BatchedGemmStaticFp8QuantSpec>(&[absorb]),
            None => backends.call("dsa.q_absorb", Q_ABSORB_BACKENDS),
        };
        let backends = Dflash2Draft::add_backends(&self.draft_chain, backends);
        self.dsa_path().eager_torch_calls().into_iter().fold(backends, |backends, call| backends.call(call, kernels.dsa_fork_glue))
    }
}

struct Glm53FlashDflash2 {
    target: Glm53FlashDpEp,
    draft: Dflash2Draft,
    /// RecoverSSM 提交时每个 KV cache 组各有几层 KDA；逐位置验证没有提交，为空。
    commit_groups: Vec<u32>,
}

impl Glm53FlashDflash2 {
    #[program("forward")]
    fn forward(&self) {
        let outputs = self.target.forward_ranks();
        dsl::output_port("logits", outputs.logits);
        let dp_size = self.target.dp_size();
        if !self.commit_groups.is_empty() {
            dsl::per_rank_with_local_batch(dp_size, |_| dsl::on_batch(COMMIT_BATCH, || self.commit_accepted_rows()));
        }
        // 每个 rank 在 TP 1 下 draft 自己的请求。
        let scores = dsl::per_rank_with_local_batch(dp_size, |rank| self.draft.forward(outputs.hidden[rank as usize]));
        dsl::output_port("draft_scores", scores);
    }

    /// 每个 KDA cache 组一次发射。vLLM 分组时第 i 组取从第 i 层起每隔“组数”的一层。
    fn commit_accepted_rows(&self) {
        let layers = self.target.kda_layers();
        let group_count = self.commit_groups.len();
        for (index, &group_layers) in self.commit_groups.iter().enumerate() {
            let members: Vec<&KdaAttentionBlock> = layers.iter().copied().skip(index).step_by(group_count).collect();
            assert_eq!(members.len() as u32, group_layers, "KDA cache 组 {index} 的层数");
            KdaAttentionBlock::commit(&format!("kda_recoverssm_commit_group{index}"), &members);
        }
    }
}

// ───────────────────────── 接到 Sim ─────────────────────────

pub struct UnisonGlm53FlashDflash2Model {
    pub name: String,
    dp_size: u16,
    max_model_len: u32,
    draft_tokens: u32,
    cudagraph_capture_sizes: Vec<u32>,
    kda_group_size: u32,
    kv_cache_layout: KvCacheLayout,
    /// target 和 draft 的权重；不看权重的调用者留 None。
    pub weight_layout: Option<WeightLayout>,
    context_parallel: Option<ContextParallelModel>,
    forward: CompiledProgram,
}

/// 部署编译了拆 chunk 的形状时，worker 决定怎么拆要用的东西。
struct ContextParallelModel {
    scope: DsaCpScope,
    /// 其余 rank 为一个拆开的请求保留的 cache。
    copy_layout: KvCacheLayout,
    /// 单独一个 DSA 子层。
    dsa_layer: CompiledProgram,
}

pub fn build(model_name: String, model: &Glm53FlashModelCfg, parallel: &Glm53FlashDpAttnEpParallel, deployment: &Dflash2Deployment, demand: &ExpertDemand,
    constants: &ConfigConstants, folding: LayerFolding, bridge: &PerfApiBridge) -> Result<UnisonGlm53FlashDflash2Model, BuildError> {
    check_deployment(&model_name, model, parallel)?;
    let checkpoint = &GLM53_FLASH_DFLASH2;
    let draft_tokens = deployment.draft_tokens;
    if !(1..=checkpoint.draft_tokens()).contains(&draft_tokens) {
        return Err(BuildError::InvalidProgram { program: model_name, reason: format!("{} drafts 1..={} tokens, not {draft_tokens}", checkpoint.name, checkpoint.draft_tokens()) });
    }
    if let Err(reason) = deployment.draft_chain.validate() {
        return Err(BuildError::InvalidProgram { program: model_name, reason: reason.to_string() });
    }
    if deployment.kda_group_size == 0 || u32::from(parallel.dp_size) % deployment.kda_group_size != 0 {
        return Err(BuildError::InvalidProgram { program: model_name, reason: format!("KDA group {} must divide the {} DP ranks", deployment.kda_group_size, parallel.dp_size) });
    }
    let path = deployment.serving_path(model, &parallel.gpu_name);
    let mut kv_cache_layout = None;
    let mut copy_layout = None;
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(&[RowCountSource::Named(SCHEDULED_ROWS), RowCountSource::Named(LOGITS_ROWS)]);
        if path.context_parallel.is_some() {
            dsl::provide_row_counts(context_parallel::PROVIDED_ROW_COUNTS);
        }
        let network = Glm53FlashDflash2 {
            target: Glm53FlashDpEp::new(model, parallel, demand, constants, &path),
            draft: Dflash2Draft::new(checkpoint, CommunicationGroup { rank_count: 1, fabric: Fabric::Nvlink }, draft_tokens, checkpoint.sliding_window, &deployment.draft_chain),
            commit_groups: match deployment.kda_verify {
                KdaSpecVerify::Recoverssm => kda_cache_group_layers(model.kda_layers.len() as u32, model.num_dsa_layers()),
                KdaSpecVerify::RecurrentPerPosition => Vec::new(),
            },
        };
        // draft 每层只看 sliding_window，vLLM 按请求给它留这么多。
        let window_bytes = network.draft.kv_bytes_per_token() * u64::from(checkpoint.sliding_window);
        let target_layout = network.target.kv_cache_layout(model);
        copy_layout = Some(network.target.dsa_copy_layout(&target_layout));
        kv_cache_layout = Some(target_layout.with_part(
            KvCachePart::per_request("dflash2_draft", window_bytes, KvPrecision::of(network.draft.kv_dtype())).held_by(ModelRole::Draft)));
        network.forward();
        if path.context_parallel.is_some() {
            network.target.dsa_layer();
        }
    });
    let forward = CompiledProgram::build(&recording, "forward", &model_name, folding, &path.backends, bridge)?;
    let context_parallel = path.context_parallel.map(|scope| Ok::<_, BuildError>(ContextParallelModel {
        scope,
        copy_layout: copy_layout.expect("录制时算好"),
        dsa_layer: CompiledProgram::build(&recording, "dsa_layer", &format!("{model_name}.dsa_layer"), folding, &path.backends, bridge)?,
    })).transpose()?;
    Ok(UnisonGlm53FlashDflash2Model {
        name: model_name,
        dp_size: parallel.dp_size,
        max_model_len: parallel.max_model_len,
        draft_tokens,
        cudagraph_capture_sizes: sorted_capture_sizes(parallel),
        kda_group_size: deployment.kda_group_size,
        kv_cache_layout: kv_cache_layout.expect("录制时算好"),
        weight_layout: None,
        context_parallel,
        forward,
    })
}

impl UnisonGlm53FlashDflash2Model {
    pub fn forward_program(&self) -> &CompiledProgram {
        &self.forward
    }

    fn context_parallel_scope(&self) -> Option<DsaCpScope> {
        self.context_parallel.as_ref().map(|model| model.scope)
    }

    pub(super) fn iteration_batch(&self, input: &SpeculativeArchInput) -> IterationBatch {
        self.check_input(input).unwrap_or_else(|reason| panic!("invalid GLM-5.3-Flash DFlash2 input: {reason}"));
        let rank_batches = verify_rank_batches(input, self.draft_tokens + 1, &self.cudagraph_capture_sizes, self.context_parallel.is_some()).into_iter().zip(&input.groups)
            .map(|(rank_batch, group)| {
                let commit = IterationBatch { prefill_chunk_pairs: Vec::new(), ..IterationBatch::from_speculative_group(group) };
                draft_batches(rank_batch.with_named_batch(COMMIT_BATCH, commit), group, self.draft_tokens)
            })
            .collect();
        context_parallel::iteration_batch(rank_batches, input, self.kda_group_size, self.context_parallel_scope())
    }
}

impl SpeculativeUnifiedModel for UnisonGlm53FlashDflash2Model {
    fn weight_layout(&self) -> Option<WeightLayout> {
        self.weight_layout.clone()
    }

    /// 每个 decode 请求必须正好 draft_tokens + 1 行：验证 kernel 按这个宽度编译，被裁短的请求不接受（同原 arch）。
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        let width = self.draft_tokens + 1;
        if batch.draft_tokens != self.draft_tokens {
            return Err(format!("draft_tokens {} must equal the compiled {}", batch.draft_tokens, self.draft_tokens));
        }
        for (rank, group) in batch.groups.iter().enumerate() {
            for request in &group.decode_requests {
                if request.query_len != width || request.kv_len < width || !(1..=width).contains(&request.committed_rows) {
                    return Err(format!("rank {rank} decode request (kv_len {}, query_len {}, committed_rows {}) needs query_len {width}, kv_len >= it and 1..={width} committed rows",
                        request.kv_len, request.query_len, request.committed_rows));
                }
            }
        }
        check(&verify_batch(batch), self.dp_size, self.max_model_len, width)?;
        check_chunks(batch, self.context_parallel_scope())
    }

    fn dsa_context_parallel(&self) -> Option<DsaCpFacts> {
        self.context_parallel.as_ref().map(|model| DsaCpFacts { copy_layout: model.copy_layout.clone(), ranks: self.dp_size, layer_scope: model.scope == DsaCpScope::Layer })
    }

    fn dsa_rank_time_ms(&self, prefill_chunk_pairs: &[(u32, u32)], segments: &[(u32, u32)], decode_kv_lens: &[u32]) -> f64 {
        let model = self.context_parallel.as_ref().expect("dsa_rank_time_ms 只在编译了 context parallel 时用");
        if prefill_chunk_pairs.is_empty() && segments.is_empty() && decode_kv_lens.is_empty() {
            return 0.0;
        }
        let batch = context_parallel::dsa_batch(prefill_chunk_pairs, segments.iter().copied(), decode_kv_lens.iter().copied(), self.draft_tokens + 1);
        f64::from(model.dsa_layer.eval(&batch, &mut Vec::new(), &mut Vec::new()).m.time_ms)
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn max_model_len(&self) -> u32 {
        self.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        self.dp_size
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.dp_size
    }

    /// 每个被调度的请求另有 draft_tokens 个 mask query，vLLM 在调度预算里给它们留位置。
    fn drafting_slots_per_request(&self) -> u32 {
        self.draft_tokens
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }

    fn eval_speculative_iter(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.iteration_batch(batch), slots, scratch)
    }

    fn eval_speculative_iter_with_inputs(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.forward.eval_with_inputs(&self.iteration_batch(batch), slots, scratch, inputs)
    }
}
