//! `type: kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark`

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use common::Fabric;
use language::query_shard;
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use language::config_constants::ConfigConstants;
use schema_derive::ParamStruct;
use serde::Deserialize;

use crate::config::{KimiDsparkCfg, KimiK31ModelCfg, KimiK31Parallel};
use crate::UnisonKimiK31Model;

const fn default_tp_size() -> u16 {
    16
}

const fn default_dp_size() -> u16 {
    1
}

const fn default_max_model_len() -> u32 {
    131072
}

const fn default_draft_tokens() -> u32 {
    7
}

const fn default_sparse_mla_shard_q_min_tokens() -> u32 {
    query_shard::DEFAULT_MIN_PREFILL_TOKENS
}

/// Kimi-K3.1-Pro NVFP4 (`KimiK31ForConditionalGeneration`) under the
/// vLLM Kimi-K3 fork verifying the DSpark proposer's drafts: TP attention and
/// dense layers, EP `tp_size * dp_size` routed experts. `dp_size` 1 is
/// plain TP (all-reduce boundaries); above 1 the graph runs sequence
/// parallel with the all-gather / reduce-scatter expert exchange.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct KimiK31VllmNvfp4TpAttnEpMoeDspark {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// The DSpark checkpoint config (default
    /// `model/config/kimi_k31_pro_dspark.json`).
    #[serde(default)]
    #[param(cache_key)]
    pub draft_config: Option<String>,
    #[serde(default = "default_tp_size")]
    #[param(default = 16, cache_key)]
    pub tp_size: u16,
    #[serde(default = "default_dp_size")]
    #[param(default = 1, cache_key)]
    pub dp_size: u16,
    /// Fabric of the sequence-parallel expert exchange (`nvlink` or
    /// `infiniband`); unused at `dp_size` 1. Default `nvlink`.
    #[serde(default)]
    #[param(cache_key)]
    pub ep_fabric: Option<String>,
    #[serde(default = "default_max_model_len")]
    #[param(default = 131072, cache_key)]
    pub max_model_len: u32,
    #[serde(default = "default_draft_tokens")]
    #[param(default = 7, cache_key)]
    pub draft_tokens: u32,
    /// vLLM `attention_config.sparse_mla_shard_q_min_tokens`: the fewest
    /// prefill tokens in a step whose sparse MLA queries are sharded by
    /// token.
    #[serde(default = "default_sparse_mla_shard_q_min_tokens")]
    #[param(default = 1024)]
    pub sparse_mla_shard_q_min_tokens: u32,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`),
    /// `popularity` (measured loads, `expert_popularity_file`) or `corpus` (recorded routes, `token_corpus_file`).
    #[param(string, choices = ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Recorded per-token routes (`routing = corpus`), 92 MoE layers.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// Graph token sizes (piecewise prefill and FULL verify): rows pad up
    /// to the next one. Empty: eager.
    #[serde(default)]
    pub cudagraph_capture_sizes: Vec<u32>,
}

impl KimiK31VllmNvfp4TpAttnEpMoeDspark {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonKimiK31Model> {
        ensure!(
            self.model.num_layers.is_none() && self.model.sim_num_layers.is_none(),
            "Kimi-K3.1 rejects num_layers/sim_num_layers overrides: the hybrid schedule is fixed"
        );
        let model = KimiK31ModelCfg::from_json(Path::new(&self.model.model_config))?;
        let draft = KimiDsparkCfg::from_json(Path::new(self.draft_config.as_deref().unwrap_or("model/config/kimi_k31_pro_dspark.json")))?;
        ensure!(
            self.draft_tokens == draft.block_size,
            "DSpark drafts its whole block: draft_tokens must be {}, got {}",
            draft.block_size,
            self.draft_tokens
        );
        ensure!(self.sparse_mla_shard_q_min_tokens >= 1, "sparse_mla_shard_q_min_tokens must be >= 1");
        let ep_fabric = match self.ep_fabric.as_deref().unwrap_or("nvlink") {
            "nvlink" => Fabric::Nvlink,
            "infiniband" => Fabric::Infiniband,
            other => bail!("ep_fabric must be nvlink or infiniband, got {other:?}"),
        };
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.num_experts,
            experts_per_token: model.experts_per_token,
            ep_size: self.tp_size * self.dp_size,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: model.num_moe_layers(),
        };
        let demand = source.demand(0..model.num_moe_layers() as usize, self.draft_tokens + 1)?;
        let parallel = KimiK31Parallel {
            tp_size: self.tp_size,
            dp_size: self.dp_size,
            gpu_name: gpu.to_string(),
            ep_fabric,
            max_model_len: self.max_model_len,
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
            draft_tokens: self.draft_tokens,
            shard_q_min_tokens: self.sparse_mla_shard_q_min_tokens,
            backends: Default::default(),
        };
        let constants = ConfigConstants::from_json(Path::new(&self.model.model_config))?;
        crate::build(name, &model, &draft, &parallel, &demand, &constants, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for KimiK31VllmNvfp4TpAttnEpMoeDspark {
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
