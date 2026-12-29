//! `type: minimax_m4_tp_attn_ep_moe_dspark`

use anyhow::{Context, Result};
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, MARGINAL_ROUTING_KINDS};
use op::hisparse::HisparseConfig;
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{expert_demand, load_configs, HisparseParams, ATTENTION_PROLOGUES};
use crate::config::{expert_placement, AttentionPlacement, AttentionPrologue, IndexerSplit, MinimaxM4Parallel};
use crate::programs::ep_moe::{self, UnisonMinimaxM4Model};

const INDEXER_SPLITS: [&str; 2] = ["replicated", "rows"];

const fn default_tp_size() -> u16 {
    8
}

const fn default_dp_size() -> u16 {
    1
}

fn default_indexer_split() -> String {
    "replicated".to_string()
}

fn default_attention_prologue() -> String {
    "fused".to_string()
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

/// MiniMax-M4 (released precision: MXFP8 projections, NVFP4 routed experts and index cache)
/// verifying its DSpark block proposer: TP attention and dense FFN with a sequence-parallel
/// residual over `dp_size` attention groups, NVFP4 MegaMoE EP = `tp_size * dp_size`, MSA2 sparse
/// attention. `draft_tokens: 0` runs the target alone (chunked-prefill worker).
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct MinimaxM4TpAttnEpMoeDspark {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// The DSpark checkpoint config (default `model/config/minimax_m4_dspark.json`).
    #[serde(default)]
    #[param(cache_key)]
    pub draft_config: Option<String>,
    /// TP of attention and the dense FFN.
    #[serde(default = "default_tp_size")]
    #[param(default = 8, cache_key)]
    pub tp_size: u16,
    /// Attention TP groups sharing the routed expert group.
    #[serde(default = "default_dp_size")]
    #[param(default = 1, cache_key)]
    pub dp_size: u16,
    /// Padded rows from which the fused BF16 all-gather + GEMM
    /// (`fused_ag_gemm`) competes with all-gather + MXFP8 GEMM; the faster
    /// at each step's shape is charged. Default 0: always compared.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub fused_ag_min_rows: u32,
    /// Padded rows from which the fused BF16 GEMM + reduce-scatter
    /// (`cute_gemm_rs`) competes with MXFP8 GEMM + reduce-scatter.
    /// Default 0: always compared.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub fused_rs_min_rows: u32,
    /// Placement of the MSA2 block indexer on the TP ranks: `replicated`
    /// (every rank scores every row) or `rows` (each rank scores and
    /// selects 1/tp of the query rows, then the ranks all-gather the
    /// selected block ids).
    #[serde(default = "default_indexer_split")]
    #[param(string, default = "replicated", choices = INDEXER_SPLITS, cache_key)]
    pub indexer_split: String,
    /// The MSA2 attention prologue: `fused` (one launch writes the FP8
    /// q / KV and the pooled NVFP4 index keys) or `separate` (the q/k glue,
    /// the indexer compressing and storing its own keys), for a rank
    /// geometry the fused launch has no rows for (TP8's 16 q heads).
    #[serde(default = "default_attention_prologue")]
    #[param(string, default = "fused", choices = ATTENTION_PROLOGUES, cache_key)]
    pub attention_prologue: String,
    #[serde(default = "default_max_model_len")]
    #[param(default = 1048576, cache_key)]
    pub max_model_len: u32,
    /// The per-step token budget (sizes the collectives' and MegaMoE's
    /// buffers; the worker's `max_batch_tokens` sets the schedule).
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
    /// Redundant (EPLB) expert slots over the EP group: each rank holds
    /// `(n_routed_experts + num_redundant_experts) / ep` slots, which must
    /// be whole. 0 keeps one slot per expert unless `force_load_balance`.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub num_redundant_experts: u32,
    /// Forced load balance: every token takes `top_k` distinct slots
    /// uniformly over all slots (`SlotPlacement::ForcedBalance`).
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

impl MinimaxM4TpAttnEpMoeDspark {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonMinimaxM4Model> {
        let hisparse = self.hisparse()?;
        let parallel = MinimaxM4Parallel {
            tp_size: self.tp_size,
            dp_size: self.dp_size,
            gpu_name: gpu.to_string(),
            max_model_len: self.max_model_len,
            max_batch_tokens: self.max_batch_tokens,
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
            draft_tokens: self.draft_tokens,
            fused_ag_min_rows: self.fused_ag_min_rows,
            fused_rs_min_rows: self.fused_rs_min_rows,
            attention_prologue: AttentionPrologue::parse(&self.attention_prologue)?,
            indexer_split: IndexerSplit::parse(&self.indexer_split)?,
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

impl ArchParams for MinimaxM4TpAttnEpMoeDspark {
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
