//! `type: glm53_flash_vllm_fp8_dp_attn_ep_moe`

use std::path::Path;

use anyhow::{Context, Result};
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use op::compound::vllm_prefill_chunks::VLLM_INDEXER_MAX_LOGITS_MB;
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use language::config_constants::ConfigConstants;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{checked_kernel_path, checkpoint_config};
use crate::config::{Glm53FlashKernelPath, Glm53FlashQuant, Glm53FlashWeightPlacement};
use crate::programs::data_parallel::rules::Glm53FlashDpAttnEpParallel;
use crate::programs::data_parallel::{self, UnisonGlm53FlashDpEpModel};

const fn default_parallel_size() -> u16 {
    4
}

/// The captured GLM-5.3-Flash deployment's `--max-model-len`.
const fn default_max_model_len() -> u32 {
    8192
}

const fn default_mla_layout_copies() -> bool {
    true
}

const fn default_indexer_max_logits_mb() -> u32 {
    VLLM_INDEXER_MAX_LOGITS_MB
}

/// [`Glm53FlashVllmFp8KdaDsaMoe`](super::Glm53FlashVllmFp8KdaDsaMoe)'s kernels under data-parallel
/// attention and expert-parallel MoE (vLLM `--data-parallel-size ep_size
/// --enable-expert-parallel`, TP1). Every GPU is its own engine with its
/// own batch, KV and KDA state; attention, dense FFN, shared expert and
/// lm_head run whole on each GPU's tokens, and only the routed experts are
/// sharded, behind an FP8 all-gather and a bf16 reduce-scatter.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Glm53FlashVllmFp8DpAttnEpMoe {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Data-parallel attention ranks, which are also the expert-parallel
    /// group: one GPU each.
    #[serde(default = "default_parallel_size")]
    #[param(default = 4, cache_key)]
    pub ep_size: u16,
    /// Configured context cap: the indexer's logits row stride and the
    /// sparse-index page-table extent.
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
    /// Measured per-expert popularity captured at the same
    /// `expert_parallel_size`. Requires `routing = popularity`.
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Recorded per-token expert routes from a `token_corpus` pass, as a
    /// manifest path. Requires `routing = corpus`.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--cudagraph-capture-sizes`. When every rank's batch fits a captured size, all ranks pad to the busiest rank's graph; otherwise
    /// they run eager on their own rows. `[]`: always eager. Required, so that leaving it out cannot choose a price.
    pub cudagraph_capture_sizes: Vec<u32>,
    /// The two sparse-MLA layout copies of vLLM fork 3f667d7: the
    /// `q_concat` transpose copy of the absorbed query and the `masked_fill_`
    /// over the attention output. vLLM 04730e8 and later write the query
    /// token-major and fill only under DCP or HiSparse; false models that.
    #[serde(default = "default_mla_layout_copies")]
    #[param(default = true, cache_key)]
    pub mla_layout_copies: bool,
    /// FlashKDA's q/k/v copies, as for the TP graph.
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub kda_qkv_copies: bool,
    /// vLLM `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`: the prefill indexer splits
    /// its queries so each MQA-logits call's fp32 `[rows, pools]` matrix
    /// fits this many MiB, and runs logits and top-k once per piece.
    #[serde(default = "default_indexer_max_logits_mb")]
    #[param(default = 512, cache_key)]
    pub indexer_max_logits_mb: u32,
}

impl Glm53FlashVllmFp8DpAttnEpMoe {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonGlm53FlashDpEpModel> {
        let model = checkpoint_config(&self.model, Glm53FlashQuant::Fp8Block)?;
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
        // Ordinary decode: one row per request, so a verify block is one token.
        let demand = source.demand(0..model.num_moe_layers() as usize, 1)?;
        let parallel = Glm53FlashDpAttnEpParallel {
            dp_size: self.ep_size,
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
            kernel_path: checked_kernel_path(Glm53FlashKernelPath {
                mla_layout_copies: self.mla_layout_copies,
                kda_qkv_copies: self.kda_qkv_copies,
                indexer_max_logits_mb: self.indexer_max_logits_mb,
            })?,
        };
        let constants = ConfigConstants::from_json(Path::new(&self.model.model_config))?;
        let mut built = data_parallel::build(name, &model, &parallel, &demand, &constants, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)?;
        built.weight_layout = Some(model.weight_layout(&Glm53FlashWeightPlacement::data_parallel(self.ep_size.into(), 1)));
        Ok(built)
    }
}

impl ArchParams for Glm53FlashVllmFp8DpAttnEpMoe {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }
}
