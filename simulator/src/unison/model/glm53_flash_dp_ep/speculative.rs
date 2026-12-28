//! GLM-5.3-Flash NVFP4 with DP attention and EP MoE, decoding speculatively with a DFlash2 block draft (`incoai/GLM-5.3-Flash-DFlash2`).
//! Not aligned against a speculative capture.
//!
//! One iteration: the target verifies draft_tokens + 1 rows per decode request (the [`Glm53FlashDpEp`] of plain decoding; the width is a
//! deployment parameter) → RecoverSSM verify commits the accepted rows into the KDA state → each DP rank drafts its next block. In the last
//! two steps the ranks run concurrently and the wall time is the slowest rank's.
//!
//! [`UnisonGlm53FlashDflash2Model::iteration_batch`] applies the engine's rules: attention's rows, the requests to commit and the rows of
//! the draft's three sections are each a named batch.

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

/// The scheduled decode requests and their accepted rows, which price the RecoverSSM commit (attention's batch adds the one-token appends).
const COMMIT_BATCH: &str = "commit";
/// The vLLM fork's top-k for decode indexer batches of at most 64 rows.
const COOPERATIVE_TOPK: &[&str] = &["vllm_cuda_cooperative"];

/// A speculative deployment's choices beyond the DP / EP shape.
#[derive(Clone)]
pub struct Dflash2Deployment {
    pub draft_tokens: u32,
    pub kda_verify: KdaSpecVerify,
    /// Dtype of the KDA state pool.
    pub kda_state_dtype: DType,
    pub kda_gate_up_merged: bool,
    /// Which launches at the front of DSA are fused, and the backend of each.
    pub dsa_front: Glm53DsaFront,
    /// How the router and shared expert run; the contention comes from `kernels`.
    pub moe: MoeKernelPath,
    /// EP exchanges use the fixed-pattern MNNVL exchange instead of vLLM's pynccl collectives (MegaMoe has neither exchange).
    pub fixed_expert_exchange: bool,
    /// See [`ServingPath::kda_group_size`].
    pub kda_group_size: u32,
    /// See [`ServingPath::context_parallel`].
    pub context_parallel: Option<DsaCpScope>,
    pub draft_chain: Dflash2DraftChain,
    pub kernels: Glm53FlashDflash2Kernels,
}

impl Dflash2Deployment {
    /// What the vLLM fork really runs (the selector's defaults): per-position KDA verify, an fp32 state pool, DSA launched one by one.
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

    /// The design deployment (`glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2`), not a vLLM layout: KDA verifies with RecoverSSM on
    /// a bf16 state pool and splits its heads over groups of kda_group_size ranks; the front of DSA, the draft chain and the add after the
    /// MoE use fused kernels. `exchange` is the fixed-pattern exchange or MegaMoe.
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

    /// The fork's `can_use_cute_recoverssm`; when it is false, the short convolution and the verify are two launches.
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
            moe: MoeKernelPath { shared_experts_contention: self.kernels.shared_experts_contention, ..self.moe },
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
            // The lone post after the last layer is priced as fused − pre, both on pre's backend, not mhc_post_pre's candidates.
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
    /// KDA layers in each KV cache group for the RecoverSSM commit; empty for per-position verify, which commits nothing.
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
        // Each rank drafts its own requests at TP 1.
        let scores = dsl::per_rank_with_local_batch(dp_size, |rank| self.draft.forward(outputs.hidden[rank as usize]));
        dsl::output_port("draft_scores", scores);
    }

    /// One launch per KDA cache group. vLLM's group i takes every (group count)-th layer, starting from layer i.
    fn commit_accepted_rows(&self) {
        let layers = self.target.kda_layers();
        let group_count = self.commit_groups.len();
        for (index, &group_layers) in self.commit_groups.iter().enumerate() {
            let members: Vec<&KdaAttentionBlock> = layers.iter().copied().skip(index).step_by(group_count).collect();
            assert_eq!(members.len() as u32, group_layers, "layers in KDA cache group {index}");
            KdaAttentionBlock::commit(&format!("kda_recoverssm_commit_group{index}"), &members);
        }
    }
}

// ───────────────────────── Sim interface ─────────────────────────

pub struct UnisonGlm53FlashDflash2Model {
    pub name: String,
    dp_size: u16,
    max_model_len: u32,
    draft_tokens: u32,
    cudagraph_capture_sizes: Vec<u32>,
    kda_group_size: u32,
    kv_cache_layout: KvCacheLayout,
    /// Weights of the target and the draft; callers that do not need them leave None.
    pub weight_layout: Option<WeightLayout>,
    context_parallel: Option<ContextParallelModel>,
    forward: CompiledProgram,
}

/// What the worker needs to decide how to split chunks, when the deployment compiles the shapes for it.
struct ContextParallelModel {
    scope: DsaCpScope,
    /// The cache the other ranks hold for a split request.
    copy_layout: KvCacheLayout,
    /// A single DSA sublayer.
    dsa_layer: CompiledProgram,
}

pub fn build(model_name: String, model: &Glm53FlashModelCfg, parallel: &Glm53FlashDpAttnEpParallel, deployment: &Dflash2Deployment, demand: &ExpertDemand,
    constants: &ConfigConstants, folding: LayerFolding, bridge: &PerfApiBridge) -> Result<UnisonGlm53FlashDflash2Model, BuildError> {
    check_deployment(&model_name, model, parallel, deployment.moe.exchange, deployment.context_parallel)?;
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
        // Each draft layer sees only sliding_window tokens, and vLLM reserves that much per request.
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
        copy_layout: copy_layout.expect("computed while recording"),
        dsa_layer: CompiledProgram::build(&recording, "dsa_layer", &format!("{model_name}.dsa_layer"), folding, &path.backends, bridge)?,
    })).transpose()?;
    Ok(UnisonGlm53FlashDflash2Model {
        name: model_name,
        dp_size: parallel.dp_size,
        max_model_len: parallel.max_model_len,
        draft_tokens,
        cudagraph_capture_sizes: sorted_capture_sizes(parallel),
        kda_group_size: deployment.kda_group_size,
        kv_cache_layout: kv_cache_layout.expect("computed while recording"),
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

    /// Each decode request needs exactly draft_tokens + 1 rows: the verify kernels are compiled at this width. Shortened requests are
    /// rejected.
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
        let model = self.context_parallel.as_ref().expect("dsa_rank_time_ms needs context parallelism compiled");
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

    /// Each scheduled request also has draft_tokens mask queries, for which vLLM reserves room in the scheduling budget.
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
