//! `type: minimax_m4_dp_attn_ep_moe_dspark`

use anyhow::{Context, Result};
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, MARGINAL_ROUTING_KINDS};
use op::hisparse::HisparseConfig;
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{expert_demand, load_configs, HisparseParams};
use crate::config::{expert_placement, AttentionPlacement, AttentionPrologue, IndexerSplit, MinimaxM4Parallel};
use crate::programs::ep_moe::{self, UnisonMinimaxM4Model};

const fn default_dp_size() -> u16 {
    8
}

const fn default_max_model_len() -> u32 {
    1_048_576
}

const fn default_max_batch_tokens() -> u32 {
    8192
}

const fn default_draft_tokens() -> u32 {
    7
}

/// MiniMax-M4 verifying its DSpark block proposer under DP attention (each rank its own requests,
/// all heads), NVFP4 MegaMoE EP = `dp_size`. `draft_tokens: 0` runs the target alone
/// (chunked-prefill worker).
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct MinimaxM4DpAttnEpMoeDspark {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// The DSpark checkpoint config (default `model/config/minimax_m4_dspark.json`).
    #[serde(default)]
    #[param(cache_key)]
    pub draft_config: Option<String>,
    /// Attention DP ranks; EP = dp_size.
    #[serde(default = "default_dp_size")]
    #[param(default = 8, cache_key)]
    pub dp_size: u16,
    #[serde(default = "default_max_model_len")]
    #[param(default = 1048576, cache_key)]
    pub max_model_len: u32,
    /// The per-rank step token budget.
    #[serde(default = "default_max_batch_tokens")]
    #[param(default = 8192, cache_key)]
    pub max_batch_tokens: u32,
    #[serde(default = "default_draft_tokens")]
    #[param(default = 7, cache_key)]
    pub draft_tokens: u32,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`)
    /// or `popularity` (measured loads, `expert_popularity_file`).
    /// No M4 routing corpus exists.
    #[param(string, choices = MARGINAL_ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Redundant (EPLB) expert slots, as the TP tag.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub num_redundant_experts: u32,
    /// Forced load balance, as the TP tag.
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub force_load_balance: bool,
    /// Graph token sizes: rows pad up to the next one. Empty: no padding.
    #[serde(default)]
    pub cudagraph_capture_sizes: Vec<u32>,
    /// SGLang HiSparse KV offload of the MSA2 shared KV,
    /// enabled by setting `hisparse_buffer_tokens` (the per-request LRU
    /// device buffer, KV token slots per layer, rounded up to whole
    /// 16-token blocks). Absent: the whole cache stays on the GPU. The
    /// selection (top-k) comes from the model config; no M4 analytic
    /// miss curve or kernel model exists, so `hisparse_miss_table` is
    /// required.
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_buffer_tokens: Option<u32>,
    /// Host DRAM per node for the offloaded KV, GB (default 2000).
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_host_dram_gb_per_node: Option<f64>,
    /// GPUs sharing one node's host DRAM (required with HiSparse: the M4
    /// tags carry no NVLink-domain size to default from).
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_gpus_per_node: Option<u16>,
    /// Host -> device bandwidth per GPU, GB/s (default 50).
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_h2d_gb_per_s: Option<f64>,
    /// Share of the miss copy not hidden by the lookahead-2 indexer's
    /// prefetch (default 0.5; unmeasured for M4).
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_exposed_io_fraction: Option<f64>,
    /// Replay-measured miss table (JSON, `op::hisparse::MissTable`) of
    /// M4 MSA2 block selections at top_k = 2048 tokens; required with
    /// HiSparse.
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_miss_table: Option<String>,
    /// How a prefill chunk reads a host-resident prefix: `none` (default)
    /// or `load_once` (`op::hisparse::HisparsePrefill`).
    #[serde(default)]
    #[param(cache_key)]
    pub hisparse_prefill: Option<String>,
}

impl MinimaxM4DpAttnEpMoeDspark {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonMinimaxM4Model> {
        let hisparse = self.hisparse()?;
        let parallel = MinimaxM4Parallel {
            tp_size: 1,
            dp_size: self.dp_size,
            gpu_name: gpu.to_string(),
            max_model_len: self.max_model_len,
            max_batch_tokens: self.max_batch_tokens,
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
            draft_tokens: self.draft_tokens,
            fused_ag_min_rows: u32::MAX,
            fused_rs_min_rows: u32::MAX,
            attention_prologue: AttentionPrologue::Fused,
            indexer_split: IndexerSplit::Replicated,
            attention: AttentionPlacement::HeadParallel,
            draft_nccl_all_reduce: false,
            expert_placement: expert_placement(self.num_redundant_experts, self.force_load_balance),
            backends: Default::default(),
        };
        let (model, draft) = load_configs(&self.model, self.draft_config.as_deref())?;
        let demand = expert_demand(&model, &parallel, self.routing, self.routing_seed, self.expert_popularity_file.as_deref())?;
        ep_moe::build(name, &model, &draft, parallel, &demand, hisparse, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }

    /// The `hisparse_*` params as one config, `None` unless `hisparse_buffer_tokens` is set.
    pub fn hisparse(&self) -> Result<Option<HisparseConfig>> {
        let params = HisparseParams {
            buffer_tokens: self.hisparse_buffer_tokens,
            host_dram_gb_per_node: self.hisparse_host_dram_gb_per_node,
            gpus_per_node: self.hisparse_gpus_per_node,
            h2d_gb_per_s: self.hisparse_h2d_gb_per_s,
            exposed_io_fraction: self.hisparse_exposed_io_fraction,
            miss_table: self.hisparse_miss_table.as_deref(),
            prefill: self.hisparse_prefill.as_deref(),
        };
        params.config()
    }
}

impl ArchParams for MinimaxM4DpAttnEpMoeDspark {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }

    fn max_batch_tokens(&self) -> Option<u32> {
        Some(self.max_batch_tokens)
    }

    /// With `draft_tokens` 0 it runs the target alone, on the chunked-prefill worker.
    fn draft_tokens(&self) -> Option<u32> {
        (self.draft_tokens > 0).then_some(self.draft_tokens)
    }
}
