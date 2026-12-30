//! `type: glm53_vllm_nvfp4_dsa_moe_dflash2`

use anyhow::{Context, Result};
use model_shared::dflash2_draft::Dflash2DraftChain;
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, CheckpointFormat, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{num_sparse_layers, model_cfg};
use crate::dflash2::Dflash2Deployment;
use crate::programs::tensor_parallel::{self, UnisonGlm52TpModel};
use crate::vllm_rules::Glm52VllmNvfp4DsaMoeParallel;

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

/// The same GLM target graph driven by a **DFlash2** proposer instead of the
/// MTP layer.
///
/// The distinction that matters here is not the checkpoint but the drafting
/// shape: DFlash2 proposes a whole block in one forward pass, so there is no
/// recurrence to fold and the draft forwards `draft_tokens + 1` rows per
/// request rather than one. It also carries its own dense checkpoint, so it
/// routes nothing and has no `mtp_mode`.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Glm53VllmNvfp4DsaMoeDflash2 {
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
    /// Candidate positions drafted per request per iteration. Fixes the
    /// verify width at `draft_tokens + 1`, which selects a profiled kernel
    /// shape and so cannot vary per iteration.
    #[serde(default = "default_draft_tokens")]
    #[param(default = 7, cache_key)]
    pub draft_tokens: u32,
    /// The draft's own attention window. It caps the context each draft
    /// query attends to, not the draft's KV: vLLM allocates those layers as
    /// full attention, so their cache still grows with every token.
    #[serde(default = "default_draft_sliding_window")]
    #[param(default = 2048, cache_key)]
    pub draft_sliding_window: u32,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Recorded per-token target expert routes from a `token_corpus` pass,
    /// as a manifest path. Requires `routing = corpus`. Only the body
    /// slice is read: this target runs no MTP layer.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--cudagraph-capture-sizes`: rows outside attention launch at the next captured size. `[]`: eager (no padding). Required, so
    /// that leaving it out cannot choose a price.
    pub cudagraph_capture_sizes: Vec<u32>,
}

impl Glm53VllmNvfp4DsaMoeDflash2 {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonGlm52TpModel> {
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
        // The target verifies the drafted tokens plus the one they extend.
        let verify_width = self.draft_tokens.checked_add(1).context("speculative draft_tokens + 1 overflows u32")?;
        let demand = source.demand(0..num_sparse_layers(&model) as usize, verify_width)?;
        // vLLM's draft chain, no option of it a param.
        let dflash2 = Dflash2Deployment {
            draft_tokens: self.draft_tokens,
            sliding_window: self.draft_sliding_window,
            chain: Dflash2DraftChain::default(),
        };
        let parallel = Glm52VllmNvfp4DsaMoeParallel {
            ep_size: self.ep_size,
            nvl_num_gpu: self.nvl_num_gpu,
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
        };
        tensor_parallel::build_dflash2(name, &model, &parallel, &demand, &dflash2, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Glm53VllmNvfp4DsaMoeDflash2 {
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
