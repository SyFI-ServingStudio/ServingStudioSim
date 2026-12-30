//! `type: glm52_vllm_nvfp4_dsa_moe_speculative`

use anyhow::{ensure, Context, Result};
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, CheckpointFormat, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{num_sparse_layers, model_cfg, MTP_MODES};
use crate::config::Glm52MtpMode;
use crate::programs::tensor_parallel::{self, MtpDeployment, UnisonGlm52TpModel};
use crate::vllm_rules::Glm52VllmNvfp4DsaMoeParallel;

const fn default_parallel_size() -> u16 {
    4
}

const fn default_max_model_len() -> u32 {
    1_048_576
}

/// A speculative GLM must run its MTP layer, so unlike the ordinary arch it cannot default to `off`.
const fn default_mtp_mode() -> Glm52MtpMode {
    Glm52MtpMode::IndexShare
}

/// The measured Spec5 workload.
const fn default_draft_tokens() -> u32 {
    5
}

/// [`Glm52VllmNvfp4DsaMoe`](super::Glm52VllmNvfp4DsaMoe) driving its MTP layer as a real drafter:
/// one target verify pass over `draft_tokens + 1` rows per decode request,
/// then `draft_tokens` draft passes.
///
/// A separate selector because it builds a different model type, not the
/// same one with speculation switched on — the two compile different cost
/// trees, so nothing can read one's cost log as the other's. It pairs only
/// with the `speculative` worker.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Glm52VllmNvfp4DsaMoeSpeculative {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Shared tensor/expert-parallel rank count.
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
    /// The draft layer's own execution mode. `off` is rejected here: a
    /// speculative arch with no MTP layer has nothing to draft with.
    #[serde(default = "default_mtp_mode")]
    #[param(string, default = "index_share", choices = MTP_MODES, cache_key)]
    pub mtp_mode: Glm52MtpMode,
    /// Candidate positions drafted per request per iteration. Fixes the
    /// verify width at `draft_tokens + 1`, which selects a profiled kernel
    /// shape and so cannot vary per iteration.
    #[serde(default = "default_draft_tokens")]
    #[param(default = 5, cache_key)]
    pub draft_tokens: u32,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Recorded per-token expert routes from a `token_corpus` pass, as
    /// a manifest path. Requires `routing = corpus`. One artifact covers
    /// every routed layer, so the body MoE and the MTP MoE read slices
    /// of it rather than separate files.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--cudagraph-capture-sizes`: rows outside attention launch at the next captured size. `[]`: eager (no padding). Required, so
    /// that leaving it out cannot choose a price.
    pub cudagraph_capture_sizes: Vec<u32>,
}

impl Glm52VllmNvfp4DsaMoeSpeculative {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonGlm52TpModel> {
        ensure!(
            self.mtp_mode != Glm52MtpMode::Off,
            "a speculative GLM must run its MTP layer; mtp_mode=off leaves it with nothing to draft with"
        );
        let model = model_cfg(&self.model, CheckpointFormat::Nvfp4)?;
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
        // The target verifies the drafted tokens plus the one they extend: that many consecutive rows per request.
        let verify_width = self.draft_tokens.checked_add(1).context("speculative draft_tokens + 1 overflows u32")?;
        let body = num_sparse_layers(&model) as usize;
        let demand = source.demand(0..body, verify_width)?;
        let mtp = MtpDeployment {
            draft_tokens: self.draft_tokens,
            mode: self.mtp_mode,
            first_demand: source.demand(body..body + 1, verify_width)?,
            recurrent_demand: source.demand(body..body + 1, 1)?,
        };
        let parallel = Glm52VllmNvfp4DsaMoeParallel {
            ep_size: self.ep_size,
            nvl_num_gpu: self.nvl_num_gpu,
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
        };
        tensor_parallel::build_speculative(name, &model, &parallel, &demand, &mtp, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Glm52VllmNvfp4DsaMoeSpeculative {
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
