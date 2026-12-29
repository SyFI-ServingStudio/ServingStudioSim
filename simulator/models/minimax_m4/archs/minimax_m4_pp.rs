//! `type: minimax_m4_pp`

use anyhow::{Context, Result};
use model_shared::dspark_draft::DsparkConfig;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, MARGINAL_ROUTING_KINDS};
use kernel::expert_demand::ExpertDemand;
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{expert_demand, load_configs};
use crate::config::{expert_placement, AttentionPlacement, AttentionPrologue, IndexerSplit, MinimaxM4ModelCfg, MinimaxM4Parallel};
use crate::programs::pipeline::{self, Pipeline, PipelineModel};

const fn default_pp_size() -> u16 {
    8
}

const fn default_dp_size() -> u16 {
    1
}

const fn default_max_model_len() -> u32 {
    1_048_576
}

const fn default_max_batch_tokens() -> u32 {
    8192
}

/// MiniMax-M4 prefill under pipeline parallelism: `pp_size` contiguous layer stages, each `dp_size`
/// DP-attention ranks with NVFP4 MegaMoE EP = `dp_size` over them. Prefill rows only.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct MinimaxM4Pp {
    #[serde(flatten)]
    pub model: ModelSpec,
    #[serde(default = "default_pp_size")]
    #[param(default = 8, cache_key)]
    pub pp_size: u16,
    /// DP attention ranks (and the EP width) inside each stage.
    #[serde(default = "default_dp_size")]
    #[param(default = 1, cache_key)]
    pub dp_size: u16,
    #[serde(default = "default_max_model_len")]
    #[param(default = 1048576, cache_key)]
    pub max_model_len: u32,
    /// Maximum number of new tokens in one rank's pipeline microbatch.
    #[serde(default = "default_max_batch_tokens")]
    #[param(default = 8192, cache_key)]
    pub max_batch_tokens: u32,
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
    /// Redundant (EPLB) expert slots over each stage's EP group.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub num_redundant_experts: u32,
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub force_load_balance: bool,
}

impl MinimaxM4Pp {
    /// One model per stage, for the `pp` deployment.
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<Pipeline> {
        let (model, draft, parallel, demand) = self.inputs(gpu)?;
        Pipeline::build(name, &model, &draft, parallel, &demand, self.pp_size, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }

    /// One iteration through all the stages in turn, as one program.
    pub fn build_whole(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<PipelineModel> {
        let (model, draft, parallel, demand) = self.inputs(gpu)?;
        pipeline::build_whole(name, &model, &draft, parallel, &demand, self.pp_size, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }

    fn inputs(&self, gpu: &str) -> Result<(MinimaxM4ModelCfg, DsparkConfig, MinimaxM4Parallel, ExpertDemand)> {
        let parallel = MinimaxM4Parallel {
            tp_size: 1,
            dp_size: self.dp_size,
            gpu_name: gpu.to_string(),
            max_model_len: self.max_model_len,
            max_batch_tokens: self.max_batch_tokens,
            cudagraph_capture_sizes: Vec::new(),
            draft_tokens: 0,
            fused_ag_min_rows: u32::MAX,
            fused_rs_min_rows: u32::MAX,
            attention_prologue: AttentionPrologue::Fused,
            indexer_split: IndexerSplit::Replicated,
            attention: AttentionPlacement::HeadParallel,
            draft_nccl_all_reduce: false,
            expert_placement: expert_placement(self.num_redundant_experts, self.force_load_balance),
            backends: Default::default(),
        };
        let (model, draft) = load_configs(&self.model, None)?;
        let demand = expert_demand(&model, &parallel, self.routing, self.routing_seed, self.expert_popularity_file.as_deref())?;
        Ok((model, draft, parallel, demand))
    }
}

impl ArchParams for MinimaxM4Pp {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }

    fn max_batch_tokens(&self) -> Option<u32> {
        Some(self.max_batch_tokens)
    }
}
