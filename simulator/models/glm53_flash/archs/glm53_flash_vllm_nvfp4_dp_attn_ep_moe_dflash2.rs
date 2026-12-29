//! `type: glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2`

use std::path::Path;

use anyhow::{bail, Context, Result};
use model_shared::dflash2_draft::checkpoint::GLM53_FLASH_DFLASH2;
use model_shared::dflash2_draft::{Dflash2DraftChain, DraftAttention, DraftTopk, DRAFT_ATTENTIONS, DRAFT_TOPKS};
use model_shared::expert_exchange::{ExpertExchange, EXPERT_EXCHANGES};
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use op::compound::vllm_prefill_chunks::VLLM_INDEXER_MAX_LOGITS_MB;
use kernel::bridge::{intern_backend, DType};
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use language::config_constants::ConfigConstants;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{checked_kernel_path, checkpoint_config, context_parallel_scope, dflash2_weight_layout};
use crate::config::{Glm53DsaFront, Glm53FlashKernelPath, Glm53FlashQuant, KdaSpecVerify};
use crate::programs::data_parallel::moe::{MoeExchange, MoeKernelPath};
use crate::programs::data_parallel::rules::{Glm53FlashDpAttnEpParallel, VLLM_FORK_KERNELS};
use crate::programs::data_parallel::speculative::{self, Dflash2Deployment, UnisonGlm53FlashDflash2Model};

const fn default_parallel_size() -> u16 {
    4
}

const fn default_kda_tp_gpus() -> u16 {
    1
}

const fn default_rank_token_budget() -> u32 {
    8192
}

/// The captured GLM-5.3-Flash deployment's `--max-model-len`.
const fn default_max_model_len() -> u32 {
    8192
}

const fn default_indexer_max_logits_mb() -> u32 {
    VLLM_INDEXER_MAX_LOGITS_MB
}

/// The DFlash2 checkpoint's own block size is 8: one bonus token plus seven
/// drafted positions.
const fn default_draft_tokens() -> u32 {
    7
}

/// The vLLM fork's GLM-5.3-Flash speculative verify.
const fn default_recurrent_per_position() -> KdaSpecVerify {
    KdaSpecVerify::RecurrentPerPosition
}

const fn default_router_gate_once() -> bool {
    true
}

/// The engine's DFlash2 draft attention call.
const fn default_fa4_fp8_split32() -> DraftAttention {
    DraftAttention::Fa4Fp8Split32
}

/// KDA recurrent state pool dtype (vLLM `--mamba-ssm-cache-dtype`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KdaStateDtype {
    #[default]
    Fp32,
    Bf16,
}

impl KdaStateDtype {
    pub fn dtype(self) -> DType {
        match self {
            Self::Fp32 => DType::Fp32,
            Self::Bf16 => DType::Bf16,
        }
    }
}

/// [`KdaStateDtype`]'s serde representation.
const KDA_STATE_DTYPES: [&str; 2] = ["fp32", "bf16"];
/// [`KdaSpecVerify`]'s serde representation.
const KDA_SPEC_VERIFIES: [&str; 2] = ["recoverssm", "recurrent_per_position"];

/// DSA front cut A (`dsa_hidden_gemm`): the GEMMs reading the hidden state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DsaHiddenGemmMode {
    /// The fork's separate projections.
    #[default]
    Separate,
    /// [`crate::config::Glm53DsaFront::hidden_split_state_writer`], priced by
    /// `dsa_hidden_gemm_backend`.
    Fp32SplitStateWriter,
}

const DSA_HIDDEN_GEMM_MODES: [&str; 2] = ["separate", "fp32_split_state_writer"];

/// DSA front cut B (`dsa_q_lora_gemm`): the GEMMs reading the normed q latent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DsaQLoraGemmMode {
    /// The fork's separate `q_b_proj` and indexer `wq_b`.
    #[default]
    Separate,
    /// [`crate::config::Glm53DsaFront::q_lora_hadamard_epilogue`], priced by
    /// `dsa_q_lora_gemm_backend`.
    ConcatHadamardEpilogue,
}

const DSA_Q_LORA_GEMM_MODES: [&str; 2] = ["separate", "concat_hadamard_epilogue"];

/// [`Glm53FlashVllmNvfp4DpAttnEpMoe`](super::Glm53FlashVllmNvfp4DpAttnEpMoe) verifying a DFlash2
/// proposer's drafts, one TP1 proposer per attention DP rank, with the DP
/// graph's options.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 {
    #[serde(flatten)]
    pub model: ModelSpec,
    #[serde(default = "default_parallel_size")]
    #[param(default = 4, cache_key)]
    pub ep_size: u16,
    /// KDA layers tensor-parallel over groups of this many owner ranks
    /// (the MLA layers stay on each request's owner rank); 1 is plain DP
    /// attention. Must divide `ep_size`.
    #[serde(default = "default_kda_tp_gpus")]
    #[param(default = 1, cache_key)]
    pub kda_tp_gpus: u16,
    /// Most tokens one DP rank runs in a step (the worker's
    /// `max_batch_tokens`): the top of the per-rank token grids the MoE
    /// exchange, the mega MoE and the KDA group gather are priced on. The
    /// worker's budget must be the same. Default 8192 (vLLM's
    /// `max_num_batched_tokens`).
    #[serde(default = "default_rank_token_budget")]
    #[param(default = 8192, cache_key)]
    pub rank_token_budget: u32,
    /// Each KDA layer's two low-rank gate up-projections (`f_b`, `g_b`) as
    /// one batched GEMM. Not a vLLM path.
    #[serde(default)]
    #[param(cache_key)]
    pub kda_gate_b_merged: bool,
    #[serde(default = "default_max_model_len")]
    #[param(default = 8192, cache_key)]
    pub max_model_len: u32,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`),
    /// `popularity` (measured loads, `expert_popularity_file`) or `corpus` (recorded routes, `token_corpus_file`).
    #[param(string, choices = ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    /// Measured per-expert popularity captured at the same EP size.
    /// Requires `routing = popularity`.
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Recorded per-token expert routes, as a manifest path. Requires
    /// `routing = corpus`.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--cudagraph-capture-sizes`, as for the DP graph.
    #[serde(default)]
    pub cudagraph_capture_sizes: Vec<u32>,
    /// The fork's two sparse-MLA layout copies; the DFlash2 fork is past
    /// vLLM 04730e8 and has none.
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub mla_layout_copies: bool,
    /// FlashKDA's q/k/v copies, as for the TP graph.
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub kda_qkv_copies: bool,
    #[serde(default = "default_indexer_max_logits_mb")]
    #[param(default = 512, cache_key)]
    pub indexer_max_logits_mb: u32,
    /// Candidate positions drafted per request per iteration, at most the
    /// Flash draft checkpoint's `block_size - 1` (7). The speculative
    /// worker's `draft_tokens` must match.
    #[serde(default = "default_draft_tokens")]
    #[param(default = 7, cache_key)]
    pub draft_tokens: u32,
    /// KDA recurrent state pool dtype (vLLM `--mamba-ssm-cache-dtype`).
    #[serde(default)]
    #[param(string, default = "fp32", choices = KDA_STATE_DTYPES, cache_key)]
    pub kda_state_dtype: KdaStateDtype,
    /// How the verify advances the KDA state: `recurrent_per_position` (the
    /// fork's GLM path, the default: a state per position, `1 + draft_tokens`
    /// state pages per request, no commit) or `recoverssm` (verify +
    /// commit, one state per request).
    #[serde(default = "default_recurrent_per_position")]
    #[param(string, default = "recurrent_per_position", choices = KDA_SPEC_VERIFIES, cache_key)]
    pub kda_spec_verify: KdaSpecVerify,
    /// Expert exchange: `measured_allgather` (vLLM's all-gatherv and
    /// reduce-scatterv), `fixed_pattern` (the fixed-pattern MNNVL
    /// exchange as measured; NVFP4 EP 8) or `mega_moe` (DeepGEMM's NVFP4
    /// mega MoE: dispatch, routed and shared experts and combine in one
    /// kernel; a what-if, vLLM runs GLM mega MoE only in MXFP8).
    #[serde(default)]
    #[param(string, default = "measured_allgather", choices = EXPERT_EXCHANGES, cache_key)]
    pub expert_exchange: ExpertExchange,
    /// Not a fork path: DSA front cut A ([`DsaHiddenGemmMode`]).
    #[serde(default)]
    #[param(string, default = "separate", choices = DSA_HIDDEN_GEMM_MODES, cache_key)]
    pub dsa_hidden_gemm: DsaHiddenGemmMode,
    /// `dsa_hidden_gemm: fp32_split_state_writer` only (required there):
    /// the epilogue's backend.
    #[serde(default)]
    #[param(cache_key)]
    pub dsa_hidden_gemm_backend: Option<String>,
    /// Not a fork path: DSA front cut B ([`DsaQLoraGemmMode`]).
    #[serde(default)]
    #[param(string, default = "separate", choices = DSA_Q_LORA_GEMM_MODES, cache_key)]
    pub dsa_q_lora_gemm: DsaQLoraGemmMode,
    /// `dsa_q_lora_gemm: concat_hadamard_epilogue` only (required there):
    /// the epilogue's backend.
    #[serde(default)]
    #[param(cache_key)]
    pub dsa_q_lora_gemm_backend: Option<String>,
    /// Not a fork path: DSA front cut C, `q_absorb` with the fp8 quant in
    /// its epilogue, on this backend.
    #[serde(default)]
    #[param(cache_key)]
    pub dsa_q_absorb_fp8_backend: Option<String>,
    /// Not a fork path: DSA indexer cut E, the decode rows' selected pools
    /// to the final page table in one launch, on this backend.
    #[serde(default)]
    #[param(cache_key)]
    pub dsa_topk_page_table_backend: Option<String>,
    /// Compute the MoE router gate once per layer (the fork since #55736)
    /// instead of twice (the 2026-09 capture's line).
    #[serde(default = "default_router_gate_once")]
    #[param(default = true, cache_key)]
    pub router_gate_once: bool,
    /// Price the FP8 scale transpose ahead of each EP rank's fused MoE
    /// (`moe.routed_scale_transpose`; vLLM 3f667d7eb, the 2026-09
    /// capture). Later versions and the NVFP4 path do not launch it.
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub moe_input_copy: bool,
    /// Fold the MoE block's shared + routed add into the next mHC post
    /// (`mhc_fused_sum_post_pre_rms_norm` `vllm_tilelang_post_addend`);
    /// the add is not billed.
    #[serde(default)]
    #[param(cache_key)]
    pub moe_combine_add_in_mhc_post: bool,
    /// DFlash2 draft attention leaf.
    #[serde(default = "default_fa4_fp8_split32")]
    #[param(string, default = "fa4_fp8_split32", choices = DRAFT_ATTENTIONS, cache_key)]
    pub draft_attention: DraftAttention,
    /// DFlash2 draft vocabulary top-k.
    #[serde(default)]
    #[param(string, default = "flashinfer", choices = DRAFT_TOPKS, cache_key)]
    pub draft_topk: DraftTopk,
    /// DFlash2 context K/V: one launch normalizes, rotates and writes every
    /// draft layer's cache (`layered_kv_norm_rope_cache_write`).
    #[serde(default)]
    #[param(cache_key)]
    pub draft_context_kv_store: bool,
    /// DFlash2 draft layers: one launch for q/k norm, RoPE, the fp8 query
    /// quant and the block's K/V write. Needs an fp8 `draft_attention`.
    #[serde(default)]
    #[param(cache_key)]
    pub draft_qk_norm_rope_kv_write: bool,
    /// DFlash2 draft layers: each conv finish fused with the residual
    /// RMSNorm after it.
    #[serde(default)]
    #[param(cache_key)]
    pub draft_conv_residual_norm: bool,
    /// Compile the DSA context-parallel shape;
    /// the speculative worker's `dsa_cp` needs it. Off compiles nothing
    /// new.
    #[serde(default)]
    #[param(cache_key)]
    pub dsa_context_parallel: bool,
    /// Also compile the whole-layer context-parallel shape;
    /// the worker's `dsa_cp_scope: layer` needs it. Needs
    /// `dsa_context_parallel`; off compiles nothing new.
    #[serde(default)]
    #[param(cache_key)]
    pub layer_context_parallel: bool,
}

impl Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonGlm53FlashDflash2Model> {
        GLM53_FLASH_DFLASH2.ensure_drafts(self.draft_tokens)?;
        let dsa_front = self.dsa_front()?;
        let model = checkpoint_config(&self.model, Glm53FlashQuant::Nvfp4)?;
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.n_routed_experts,
            experts_per_token: model.num_experts_per_tok,
            ep_size: self.ep_size,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: model.num_moe_layers(),
        };
        // The target verifies the drafted tokens plus the one they extend.
        let demand = source.demand(0..model.num_moe_layers() as usize, self.draft_tokens + 1)?;
        let parallel = Glm53FlashDpAttnEpParallel {
            dp_size: self.ep_size,
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
            kernel_path: checked_kernel_path(Glm53FlashKernelPath {
                mla_layout_copies: self.mla_layout_copies,
                kda_qkv_copies: self.kda_qkv_copies,
                indexer_max_logits_mb: self.indexer_max_logits_mb,
            })?,
        };
        let exchange = match self.expert_exchange {
            ExpertExchange::MeasuredAllgather | ExpertExchange::FixedPattern => MoeExchange::GatherScatter,
            ExpertExchange::MegaMoe => MoeExchange::MegaMoe,
        };
        let deployment = Dflash2Deployment {
            draft_tokens: self.draft_tokens,
            kda_verify: self.kda_spec_verify,
            kda_state_dtype: self.kda_state_dtype.dtype(),
            kda_gate_up_merged: self.kda_gate_b_merged,
            dsa_front,
            moe: MoeKernelPath {
                router_gate_once: self.router_gate_once,
                input_copy: self.moe_input_copy,
                rank_token_budget: self.rank_token_budget,
                exchange,
                // MegaMoe outputs routed + shared already summed, so there is no add to merge.
                sum_in_next_post: self.moe_combine_add_in_mhc_post && exchange == MoeExchange::GatherScatter,
                ..MoeKernelPath::default()
            },
            fixed_expert_exchange: self.expert_exchange == ExpertExchange::FixedPattern,
            kda_group_size: self.kda_tp_gpus.into(),
            context_parallel: context_parallel_scope(self.dsa_context_parallel, self.layer_context_parallel)?,
            draft_chain: Dflash2DraftChain {
                attention: self.draft_attention,
                topk: self.draft_topk,
                context_kv_store: self.draft_context_kv_store,
                qk_norm_rope_kv_write: self.draft_qk_norm_rope_kv_write,
                conv_residual_norm: self.draft_conv_residual_norm,
            },
            kernels: VLLM_FORK_KERNELS,
        };
        let constants = ConfigConstants::from_json(Path::new(&self.model.model_config))?;
        let mut built = speculative::build(name, &model, &parallel, &deployment, &demand, &constants, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)?;
        built.weight_layout = Some(dflash2_weight_layout(&model, self.ep_size, self.kda_tp_gpus, deployment.kda_state_dtype));
        Ok(built)
    }

    /// The fused launches at the front of the DSA layers and the backend of each.
    fn dsa_front(&self) -> Result<Glm53DsaFront> {
        let backend = |param: &str, backend: &Option<String>| match backend.as_deref() {
            Some("") => bail!("{param}: empty backend name"),
            other => Ok(other.map(intern_backend)),
        };
        let front_cut = |param: &str, on: bool, value: &Option<String>| match (on, backend(&format!("{param}_backend"), value)?) {
            (true, Some(b)) => Ok(Some(b)),
            (false, None) => Ok(None),
            (true, None) => bail!("{param} needs {param}_backend (the backend whose rows price it)"),
            (false, Some(_)) => bail!("{param}_backend is for a fused {param} mode"),
        };
        Ok(Glm53DsaFront {
            hidden_split_state_writer: front_cut(
                "dsa_hidden_gemm",
                self.dsa_hidden_gemm == DsaHiddenGemmMode::Fp32SplitStateWriter,
                &self.dsa_hidden_gemm_backend,
            )?,
            q_lora_hadamard_epilogue: front_cut(
                "dsa_q_lora_gemm",
                self.dsa_q_lora_gemm == DsaQLoraGemmMode::ConcatHadamardEpilogue,
                &self.dsa_q_lora_gemm_backend,
            )?,
            q_absorb_fp8: backend("dsa_q_absorb_fp8_backend", &self.dsa_q_absorb_fp8_backend)?,
            topk_page_table: backend("dsa_topk_page_table_backend", &self.dsa_topk_page_table_backend)?,
        })
    }
}

impl ArchParams for Glm53FlashVllmNvfp4DpAttnEpMoeDflash2 {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }

    fn max_batch_tokens(&self) -> Option<u32> {
        Some(self.rank_token_budget)
    }

    fn draft_tokens(&self) -> Option<u32> {
        Some(self.draft_tokens)
    }
}
