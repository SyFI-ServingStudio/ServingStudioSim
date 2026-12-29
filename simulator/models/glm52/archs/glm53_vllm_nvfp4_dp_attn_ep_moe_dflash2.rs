//! `type: glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2`

use anyhow::{Context, Result};
use model_shared::dflash2_draft::checkpoint::GLM53_DFLASH2;
use model_shared::dflash2_draft::{Dflash2DraftChain, DraftAttention, DraftTopk, DRAFT_ATTENTIONS, DRAFT_TOPKS};
use model_shared::expert_exchange::{ExpertExchange, EXPERT_EXCHANGES};
use model_shared::iterwise::sorted_capture_sizes;
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{num_sparse_layers, nvfp4_model_cfg, HisparseParams};
use crate::dflash2::Dflash2Deployment;
use crate::programs::data_parallel::{self, DataParallelOptions, UnisonGlm52DpModel};
use crate::programs::data_parallel::rules::{DsaTopkDecode, Glm52VllmNvfp4DpAttnParallel, DSA_TOPK_DECODES};

const fn default_parallel_size() -> u16 {
    4
}

const fn default_max_model_len() -> u32 {
    1_048_576
}

/// The DFlash2 checkpoint's own block size is 8: one bonus token plus seven drafted positions.
const fn default_draft_tokens() -> u32 {
    7
}

/// `sliding_window` in the DFlash2 draft checkpoint.
const fn default_draft_sliding_window() -> u32 {
    2048
}

/// [`Glm52VllmNvfp4DpAttnDsaMoe`](super::Glm52VllmNvfp4DpAttnDsaMoe) (the GLM-5.3 NVFP4 graph under vLLM
/// data-parallel attention and expert-parallel MoE, TP1 per rank) verifying
/// a DFlash2 proposer's drafts, one TP1 proposer per attention DP rank. See
/// [`Glm53VllmNvfp4DsaMoeDflash2`](super::Glm53VllmNvfp4DsaMoeDflash2). No KDA, so nothing is committed
/// after a verify.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Glm53VllmNvfp4DpAttnEpMoeDflash2 {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Data-parallel attention ranks, which are also the expert-parallel
    /// group: one GPU each.
    #[serde(default = "default_parallel_size")]
    #[param(default = 4, cache_key)]
    pub ep_size: u16,
    #[serde(default = "default_parallel_size")]
    #[param(default = 4, cache_key)]
    pub nvl_num_gpu: u16,
    /// Configured context cap and padded DSA-logits row stride.
    #[serde(default = "default_max_model_len")]
    #[param(default = 1048576, cache_key)]
    pub max_model_len: u32,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`),
    /// `popularity` (measured loads, `expert_popularity_file`) or `corpus` (recorded routes, `token_corpus_file`).
    #[param(string, choices = ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    /// Measured per-expert popularity captured at the same
    /// `expert_parallel_size`. Requires `routing = popularity`.
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Recorded per-token target expert routes from a `token_corpus` pass,
    /// as a manifest path. Requires `routing = corpus`. Only the body
    /// slice is read, grouped by the verify width.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM's CUDA-graph capture sizes, as for
    /// `glm52_vllm_nvfp4_dp_attn_dsa_moe`: counted in tokens, so a
    /// verify step pads its `requests * (draft_tokens + 1)` rows.
    #[serde(default)]
    pub cudagraph_capture_sizes: Vec<u32>,
    /// `measured_allgather` (vLLM's pynccl quantized all-gather +
    /// reduce-scatter), `fixed_pattern` (the fixed-pattern MNNVL
    /// all-gather + reduce-scatter in its place) or `mega_moe` (DeepGEMM
    /// nvfp4 mega MoE: dispatch, routed and shared experts and combine in
    /// one kernel; a what-if, vLLM runs GLM mega MoE only in MXFP8).
    #[serde(default)]
    #[param(string, default = "measured_allgather", choices = EXPERT_EXCHANGES, cache_key)]
    pub expert_exchange: ExpertExchange,
    /// DSA decode top-k: `vllm_cuda` (vLLM's persistent_topk),
    /// `best_of_deep_select` (the faster of DeepSelect and persistent_topk
    /// at each shape), or either priced on `uniform_measured` logits
    /// (`*_measured`).
    #[serde(default)]
    #[param(string, default = "vllm_cuda", choices = DSA_TOPK_DECODES, cache_key)]
    pub dsa_topk_decode: DsaTopkDecode,
    /// Sequence-sharded indexer what-if: the least context before a prefill chunk whose indexer is sharded
    /// over the ranks. Absent: off.
    #[serde(default)]
    #[param(cache_key)]
    pub indexer_shard_min_context: Option<u32>,
    /// Candidates each rank returns per sharded query (default 2048, the
    /// exact merge; fewer is an approximation of the top-2048).
    #[serde(default)]
    #[param(cache_key)]
    pub indexer_shard_candidates: Option<u32>,
    /// SGLang HiSparse KV offload (`op::hisparse`), enabled by setting
    /// `hisparse_buffer_tokens` (the per-request LRU device buffer, latent
    /// token slots per layer). Absent: the whole cache stays on the GPU.
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_buffer_tokens: Option<u32>,
    /// Indexer selection per layer per query position (default 2048).
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_top_k: Option<u32>,
    /// Host DRAM per node for the offloaded latent, GB (default 2000).
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_host_dram_gb_per_node: Option<f64>,
    /// GPUs sharing one node's host DRAM (default `nvl_num_gpu`).
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_gpus_per_node: Option<u16>,
    /// Host -> device bandwidth per GPU, GB/s (default 50).
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_h2d_gb_per_s: Option<f64>,
    /// Share of the miss copy not hidden by the IndexShare prefetch
    /// (default 0.5).
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_exposed_io_fraction: Option<f64>,
    /// Overlap of consecutive verify rows' top-k selections (default 0.5).
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_intra_step_overlap: Option<f64>,
    /// Replay-measured miss table (JSON, `tools/dsa-topk-capture/`); replaces
    /// the analytic miss curve and `hisparse_intra_step_overlap`. Absent:
    /// the analytic model.
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_miss_table: Option<String>,
    /// Measured decode kernel cost model (JSON, the HiSparse evaluator's
    /// `costmodel_*.json`); replaces `exposed_io_fraction * bytes /
    /// hisparse_h2d_gb_per_s` for decode misses. Absent: the bandwidth model.
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_kernel_model: Option<String>,
    /// How a prefill chunk reads a host-resident prefix: `none` (default)
    /// or `load_once` (`op::hisparse::HisparsePrefill`).
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_prefill: Option<String>,
    /// Candidate positions drafted per request per iteration: at most the
    /// draft checkpoint's `block_size - 1` (7). The speculative worker's
    /// `draft_tokens` must match.
    #[serde(default = "default_draft_tokens")]
    #[param(default = 7, cache_key)]
    pub draft_tokens: u32,
    /// The draft's own attention window (see
    /// `glm53_vllm_nvfp4_dsa_moe_dflash2`).
    #[serde(default = "default_draft_sliding_window")]
    #[param(default = 2048, cache_key)]
    pub draft_sliding_window: u32,
    /// DFlash2 draft attention leaf.
    #[serde(default)]
    #[param(string, default = "fa2_bf16", choices = DRAFT_ATTENTIONS, cache_key)]
    pub draft_attention: DraftAttention,
    /// DFlash2 draft vocabulary top-k.
    #[serde(default)]
    #[param(string, default = "flashinfer", choices = DRAFT_TOPKS, cache_key)]
    pub draft_topk: DraftTopk,
    /// DFlash2 context K/V in one launch (`layered_kv_norm_rope_cache_write`).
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
}

impl Glm53VllmNvfp4DpAttnEpMoeDflash2 {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonGlm52DpModel> {
        GLM53_DFLASH2.ensure_drafts(self.draft_tokens)?;
        let model = nvfp4_model_cfg(&self.model)?;
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.num_experts.get(),
            experts_per_token: model.router_top_k,
            ep_size: self.ep_size,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: num_sparse_layers(&model),
        };
        // The target verifies the drafted tokens plus the one they extend.
        let demand = source.demand(0..num_sparse_layers(&model) as usize, self.draft_tokens + 1)?;
        let parallel = Glm52VllmNvfp4DpAttnParallel {
            ep_size: self.ep_size,
            nvl_num_gpu: self.nvl_num_gpu,
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
            cudagraph_capture_sizes: sorted_capture_sizes(&self.cudagraph_capture_sizes),
            expert_exchange: self.expert_exchange,
            dsa_topk_decode: self.dsa_topk_decode,
            indexer_shard_min_context: self.indexer_shard_min_context,
            indexer_shard_candidates: self.indexer_shard_candidates.unwrap_or(2_048),
        };
        let hisparse = HisparseParams {
            buffer_tokens: self.hisparse_buffer_tokens,
            top_k: self.hisparse_top_k,
            host_dram_gb_per_node: self.hisparse_host_dram_gb_per_node,
            gpus_per_node: self.hisparse_gpus_per_node,
            h2d_gb_per_s: self.hisparse_h2d_gb_per_s,
            exposed_io_fraction: self.hisparse_exposed_io_fraction,
            intra_step_overlap: self.hisparse_intra_step_overlap,
            miss_table: self.hisparse_miss_table.as_deref(),
            kernel_model: self.hisparse_kernel_model.as_deref(),
            prefill: self.hisparse_prefill.as_deref(),
        };
        let dflash2 = Dflash2Deployment {
            draft_tokens: self.draft_tokens,
            sliding_window: self.draft_sliding_window,
            chain: Dflash2DraftChain {
                attention: self.draft_attention,
                topk: self.draft_topk,
                context_kv_store: self.draft_context_kv_store,
                qk_norm_rope_kv_write: self.draft_qk_norm_rope_kv_write,
                conv_residual_norm: self.draft_conv_residual_norm,
            },
        };
        let options = DataParallelOptions { hisparse: hisparse.config()?, dflash2: Some(dflash2) };
        data_parallel::build(name, &model, &parallel, &demand, &options, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Glm53VllmNvfp4DpAttnEpMoeDflash2 {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }

    fn draft_tokens(&self) -> Option<u32> {
        Some(self.draft_tokens)
    }
}
