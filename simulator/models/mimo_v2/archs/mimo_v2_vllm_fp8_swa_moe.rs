//! `type: mimo_v2_vllm_fp8_swa_moe`

use std::path::Path;

use anyhow::{ensure, Context, Result};
use model_shared::iterwise::UnisonIterwiseModel;
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use crate::config::{MimoV2ModelCfg, MimoV2VllmParallel};

const fn default_parallel_size() -> u16 {
    4
}

/// The MiMo-V2.6-Flash capture's `--max-model-len` (its attention rows'
/// FA4 split count).
const fn default_max_model_len() -> u32 {
    131_072
}

/// MiMo-V2's FP8 checkpoints (`XiaomiMiMo/MiMo-V2.6-Flash-RL`) under
/// vLLM's TP group: TP attention over global and sliding-window layers
/// (FA4 DiffKV), replicated router, routed MXFP4 experts EP = TP with BF16
/// activations, and every TP all-reduce fused with the residual add and
/// RMSNorm (FlashInfer MNNVL).
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct MimoV2VllmFp8SwaMoe {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Tensor-parallel rank count; the routed experts are expert-parallel
    /// over the same ranks (`--enable-expert-parallel`).
    #[serde(default = "default_parallel_size")]
    #[param(default = 4, cache_key)]
    pub tp_size: u16,
    /// Configured context cap: FA4's split count on a FULL-graph decode
    /// and the context axis top of every attention layer's config. Each
    /// request's context is validated against it.
    #[serde(default = "default_max_model_len")]
    #[param(default = 131072, cache_key)]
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
    /// MoE layers (layer 0's dense MLP has none).
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--cudagraph-capture-sizes` (FULL_AND_PIECEWISE). Every kernel
    /// but attention runs on the token count padded up to the next
    /// captured size; attention on a uniform-decode step runs at the
    /// padded request count from a FULL graph. Empty: no padding, no graphs
    /// (eager).
    #[serde(default)]
    pub cudagraph_capture_sizes: Vec<u32>,
}

impl MimoV2VllmFp8SwaMoe {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel> {
        ensure!(
            self.model.num_layers.is_none() && self.model.sim_num_layers.is_none(),
            "MiMo-V2 architecture rejects num_layers/sim_num_layers overrides; the exact global/sliding-window and dense/MoE layer schedule is required"
        );
        ensure!(self.model.fp8, "MiMo-V2: set fp8: true (the checkpoint's linears are block FP8)");
        let model = MimoV2ModelCfg::from_json(Path::new(&self.model.model_config)).context("loading MiMo-V2 config")?;
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.n_routed_experts,
            experts_per_token: model.num_experts_per_tok,
            ep_size: self.tp_size,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: model.num_moe_layers(),
        };
        // Ordinary decode: one row per request, so a verify block is one token.
        let demand = source.demand(0..model.num_moe_layers() as usize, 1)?;
        let parallel = MimoV2VllmParallel {
            tp_size: self.tp_size,
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
        };
        crate::build(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for MimoV2VllmFp8SwaMoe {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }
}
