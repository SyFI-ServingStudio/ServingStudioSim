//! `type: qwen36_local`

use std::path::Path;

use anyhow::{Context, Result};
use model_shared::iterwise::UnisonIterwiseModel;
use model_shared::routing::resolve_routing_source;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, MARGINAL_ROUTING_KINDS};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use crate::config::{Qwen36LocalParallel, Qwen36ModelCfg};

/// Exact text-only Qwen3.6-35B-A3B FP8 execution graph on one local H200.
/// TP1/EP1 are architectural invariants, so this selector exposes no
/// sharding parameters — but routing is not a sharding parameter. Every
/// expert lives on the one GPU, which removes dispatch/combine traffic, not
/// the grouped GEMM's dependence on how many tokens each expert draws: skew
/// leaves the total token-expert selections unchanged while redistributing
/// them into fuller and emptier groups.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Qwen36Local {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`)
    /// or `popularity` (measured loads, `expert_popularity_file`).
    #[param(string, choices = MARGINAL_ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
}

impl Qwen36Local {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel> {
        let model = Qwen36ModelCfg::from_json(Path::new(&self.model.model_config), &self.model)
            .context("loading exact Qwen3.6-35B-A3B FP8 model config")?;
        // EP1: the single rank owns every expert, so the "local" shard the grouped
        // GEMM sees is the whole global distribution.
        let demand = resolve_routing_source(
            self.routing,
            self.routing_seed,
            model.num_experts.get(),
            1,
            model.num_layers,
            model.top_k,
            self.expert_popularity_file.as_deref(),
        )?;
        let parallel = Qwen36LocalParallel { gpu_name: gpu.to_string() };
        crate::build(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Qwen36Local {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        self.model.max_position_embeddings()
    }
}
