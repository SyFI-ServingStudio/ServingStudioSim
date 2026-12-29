//! `type: inkling_vllm_nvfp4_rel_attn_moe`

use std::path::Path;

use anyhow::{ensure, Context, Result};
use model_shared::iterwise::UnisonIterwiseModel;
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use crate::config::{InklingExpertDemand, InklingExpertPrecision, InklingModelCfg, InklingVllmParallel};

const fn default_parallel_size() -> u16 {
    4
}

const fn default_enable_expert_parallel() -> bool {
    true
}

const fn default_max_model_len() -> u32 {
    8192
}

/// Inkling's ModelOpt NVFP4 checkpoints (`thinkingmachines/Inkling-NVFP4`,
/// `Inkling-Small-NVFP4`) under the vLLM fork's TP group: TP attention,
/// dense FFN and sink experts, replicated router, routed experts EP = TP
/// or MoE TP, and every sublayer closed by the Lamport RS + sconv + AG +
/// norm call.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct InklingVllmNvfp4RelAttnMoe {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Tensor-parallel rank count (at least 2: the Lamport boundary).
    #[serde(default = "default_parallel_size")]
    #[param(default = 4, cache_key)]
    pub tp_size: u16,
    /// vLLM `--enable-expert-parallel`. On, each rank owns
    /// `n_routed_experts / tp_size` whole experts (EP = TP). Off, each rank
    /// owns every expert, sliced on the intermediate axis (MoE TP).
    #[serde(default = "default_enable_expert_parallel")]
    #[param(default = true, cache_key)]
    pub enable_expert_parallel: bool,
    /// Configured context cap: the global layers' FA4 split count. It is
    /// also part of every attention layer's kernel config, local layers
    /// included (their context axis stops at it), and each request's
    /// context is validated against it.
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
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Recorded per-token expert routes from a `token_corpus` pass, as a
    /// manifest path. Requires `routing = corpus`. Its layer axis is the
    /// MoE layers; the BF16-expert layers and the NVFP4 ones each fold
    /// their own slice.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--cudagraph-capture-sizes`. Every kernel but attention runs
    /// on the token count padded up to the next captured size; attention
    /// on a uniform-decode step runs at the padded request count. The
    /// sizes also decide whether the sink experts overlap the routed call
    /// (FULL-graph decode or eager steps only). Empty: no padding (eager).
    #[serde(default)]
    pub cudagraph_capture_sizes: Vec<u32>,
}

impl InklingVllmNvfp4RelAttnMoe {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel> {
        ensure!(
            self.model.num_layers.is_none() && self.model.sim_num_layers.is_none(),
            "Inkling architecture rejects num_layers/sim_num_layers overrides; the exact local/global and dense/MoE layer schedule is required"
        );
        ensure!(!self.model.fp8, "Inkling NVFP4: set fp8: false (the checkpoint is ModelOpt NVFP4)");
        let model = InklingModelCfg::from_json(Path::new(&self.model.model_config)).context("loading Inkling config")?;
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.n_routed_experts,
            experts_per_token: model.num_experts_per_tok,
            ep_size: if self.enable_expert_parallel { self.tp_size } else { 1 },
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: model.num_moe_layers(),
        };
        // Ordinary decode: one row per request, so a verify block is one token.
        let demand_for = |precision: InklingExpertPrecision| model.moe_layer_range(precision)?.map(|layers| source.demand(layers, 1)).transpose();
        let demand = InklingExpertDemand {
            nvfp4: demand_for(InklingExpertPrecision::Nvfp4)?,
            bf16: demand_for(InklingExpertPrecision::Bf16)?,
        };
        ensure!(self.tp_size >= 2, "Inkling needs tp_size >= 2: only its fused tensor-parallel boundaries are modelled");
        let parallel = InklingVllmParallel {
            tp_size: self.tp_size,
            enable_expert_parallel: self.enable_expert_parallel,
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
        };
        crate::build(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for InklingVllmNvfp4RelAttnMoe {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }
}
