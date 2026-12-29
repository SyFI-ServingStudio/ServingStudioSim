//! `type: glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2`

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use model_shared::dflash2_draft::checkpoint::GLM53_FLASH_DFLASH2;
use model_shared::expert_exchange::ExpertExchange;
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use op::compound::vllm_prefill_chunks::VLLM_INDEXER_MAX_LOGITS_MB;
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use language::config_constants::ConfigConstants;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{checked_kernel_path, checkpoint_config, context_parallel_scope, dflash2_weight_layout};
use crate::config::{Glm53FlashKernelPath, Glm53FlashQuant};
use crate::programs::data_parallel::moe::MoeExchange;
use crate::programs::data_parallel::rules::Glm53FlashDpAttnEpParallel;
use crate::programs::data_parallel::speculative::{self, Dflash2Deployment, UnisonGlm53FlashDflash2Model};

/// The `type`, for error messages.
const ARCH_TYPE: &str = "glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2";

const fn default_ep_size() -> u16 {
    8
}

const fn default_rank_token_budget() -> u32 {
    8192
}

/// The captured GLM-5.3-Flash deployment's `--max-model-len`.
const fn default_max_model_len() -> u32 {
    8192
}

const fn default_indexer_max_logits_mb() -> u32 {
    VLLM_INDEXER_MAX_LOGITS_MB
}

/// The DFlash2 checkpoint's own block size is 8: one bonus token plus seven
/// drafted positions.
const fn default_draft_tokens() -> u32 {
    7
}

const fn default_fixed_pattern() -> ExpertExchange {
    ExpertExchange::FixedPattern
}

/// The KDA-TP design's one-node EP group.
const KDA_TP_FUSED_EXPERT_EXCHANGES: [&str; 2] = ["fixed_pattern", "mega_moe"];

/// GLM-5.3-Flash NVFP4 + DFlash2 under attention DP with the KDA layers
/// tensor-parallel in groups of `kda_tp_gpus`, the fixed-pattern expert
/// exchange and the design's kernels. Not a vLLM layout: a fixed
/// configuration of [`Glm53FlashVllmNvfp4DpAttnEpMoeDflash2`](super::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2); only
/// the deployment's shape is a parameter.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Attention DP ranks, which are also the EP group: one GPU each.
    /// 1 is one GPU running every expert: `expert_exchange: mega_moe` only.
    #[serde(default = "default_ep_size")]
    #[param(default = 8, cache_key)]
    pub ep_size: u16,
    /// GPUs per KDA tensor-parallel group (1 = plain DP attention). Must
    /// divide `ep_size`; the fastest group size depends on the load.
    #[param(cache_key)]
    pub kda_tp_gpus: u16,
    /// Most tokens one DP rank runs in a step (the worker's
    /// `max_batch_tokens`): the top of the per-rank token grids the MoE
    /// exchange, the mega MoE and the KDA group gather are priced on. The
    /// worker's budget must be the same. Default 8192 (vLLM's
    /// `max_num_batched_tokens`).
    #[serde(default = "default_rank_token_budget")]
    #[param(default = 8192, cache_key)]
    pub rank_token_budget: u32,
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
    /// Measured per-expert popularity captured at the same EP size.
    /// Requires `routing = popularity`.
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Recorded per-token expert routes, as a manifest path. Requires
    /// `routing = corpus`.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--cudagraph-capture-sizes`, as for the DP graph. `[]`: eager. Required, so that leaving it out cannot choose a price.
    pub cudagraph_capture_sizes: Vec<u32>,
    #[serde(default = "default_indexer_max_logits_mb")]
    #[param(default = 512, cache_key)]
    pub indexer_max_logits_mb: u32,
    /// Candidate positions drafted per request per iteration, at most the
    /// Flash draft checkpoint's `block_size - 1` (7). The speculative
    /// worker's `draft_tokens` must match.
    #[serde(default = "default_draft_tokens")]
    #[param(default = 7, cache_key)]
    pub draft_tokens: u32,
    /// The MoE layer's kernels, fixed at engine startup: `fixed_pattern`
    /// (the design's fused routed experts behind the fixed-pattern
    /// exchange, the shared expert beside them) or `mega_moe` (DeepGEMM's
    /// nvfp4 mega MoE: dispatch, routed and shared experts and combine in
    /// one launch).
    #[serde(default = "default_fixed_pattern")]
    #[param(string, default = "fixed_pattern", choices = KDA_TP_FUSED_EXPERT_EXCHANGES, cache_key)]
    pub expert_exchange: ExpertExchange,
    /// See the same field of
    /// `glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2`.
    #[serde(default)]
    #[param(cache_key)]
    pub dsa_context_parallel: bool,
    /// See the same field of
    /// `glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2`.
    #[serde(default)]
    #[param(cache_key)]
    pub layer_context_parallel: bool,
}

impl Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonGlm53FlashDflash2Model> {
        let exchange = match self.expert_exchange {
            ExpertExchange::FixedPattern => MoeExchange::GatherScatter,
            ExpertExchange::MegaMoe => MoeExchange::MegaMoe,
            other => bail!("{ARCH_TYPE}: expert_exchange is fixed_pattern or mega_moe, not {other:?}"),
        };
        ensure!(
            self.kda_tp_gpus >= 1 && self.ep_size % self.kda_tp_gpus == 0,
            "{ARCH_TYPE}: kda_tp_gpus {} must divide ep_size {}",
            self.kda_tp_gpus,
            self.ep_size
        );
        GLM53_FLASH_DFLASH2.ensure_drafts(self.draft_tokens)?;
        let model = checkpoint_config(&self.model, Glm53FlashQuant::Nvfp4)?;
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.n_routed_experts,
            experts_per_token: model.num_experts_per_tok,
            ep_size: self.ep_size,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: model.num_moe_layers(),
        };
        // The target verifies the drafted tokens plus the one they extend.
        let demand = source.demand(0..model.num_moe_layers() as usize, self.draft_tokens + 1)?;
        let parallel = Glm53FlashDpAttnEpParallel {
            dp_size: self.ep_size,
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
            kernel_path: checked_kernel_path(Glm53FlashKernelPath {
                mla_layout_copies: false,
                kda_qkv_copies: false,
                indexer_max_logits_mb: self.indexer_max_logits_mb,
            })?,
        };
        let mut deployment = Dflash2Deployment::fused_design(self.draft_tokens, self.kda_tp_gpus.into(), exchange);
        deployment.moe.rank_token_budget = self.rank_token_budget;
        deployment.context_parallel = context_parallel_scope(self.dsa_context_parallel, self.layer_context_parallel)?;
        let constants = ConfigConstants::from_json(Path::new(&self.model.model_config))?;
        let mut built = speculative::build(name, &model, &parallel, &deployment, &demand, &constants, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)?;
        built.weight_layout = Some(dflash2_weight_layout(&model, self.ep_size, self.kda_tp_gpus, deployment.kda_state_dtype));
        Ok(built)
    }
}

impl ArchParams for Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }

    fn max_batch_tokens(&self) -> Option<u32> {
        Some(self.rank_token_budget)
    }

    fn draft_tokens(&self) -> Option<u32> {
        Some(self.draft_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches a group size the EP group cannot split into and a tag with no
    /// routing (it has no synthetic default).
    #[test]
    fn the_tag_rejects_what_it_cannot_build() {
        let params = |kda_tp_gpus: u16| {
            serde_json::json!({
                "model_config": model_testing::test_support::config_file("glm53_flash_nvfp4.json"),
                "fp8": false,
                "kda_tp_gpus": kda_tp_gpus,
                "routing": "uniform",
                "cudagraph_capture_sizes": [],
            })
        };
        let arch: Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2 = serde_json::from_value(params(3)).unwrap();
        let error = arch.build("test".into(), "NVIDIA B200", &PerfApiBridge::structure_only()).err().unwrap();
        assert!(error.to_string().contains("must divide ep_size 8"));
        let mut no_routing = params(8);
        no_routing.as_object_mut().unwrap().remove("routing");
        assert!(serde_json::from_value::<Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2>(no_routing).is_err());
    }
}
