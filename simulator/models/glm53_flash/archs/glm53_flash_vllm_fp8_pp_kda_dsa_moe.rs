//! `type: glm53_flash_vllm_fp8_pp_kda_dsa_moe`

use std::path::Path;

use anyhow::{Context, Result};
use model_shared::pipeline::Pipeline;
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use op::compound::vllm_prefill_chunks::VLLM_INDEXER_MAX_LOGITS_MB;
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use language::config_constants::ConfigConstants;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{checked_kernel_path, checkpoint_config};
use crate::config::{Glm53FlashKernelPath, Glm53FlashQuant};
use crate::programs::pipeline::{self, Batches, Glm53FlashVllmFp8PpParallel};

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

/// [`Glm53FlashVllmFp8KdaDsaMoe`](super::Glm53FlashVllmFp8KdaDsaMoe)'s kernels under pure pipeline
/// parallelism. Each of `pp_size` stages is one GPU running a contiguous
/// layer range (vLLM's `get_pp_indices`) at TP1 / EP1: every head and
/// expert is local, so a stage has no collective. Each stage caches only
/// its own KDA (per request) and DSA (per token) layers; from PP12 a stage
/// has KDA layers but no DSA layer, which vLLM's hybrid cache rejects. MTP
/// is not run. Runs only under deployment `pp`.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Glm53FlashVllmFp8PpKdaDsaMoe {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Pipeline stages, one GPU each.
    #[param(cache_key)]
    pub pp_size: u16,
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
    /// Measured per-expert popularity captured at EP1 (one rank owns all
    /// 288 experts). Requires `routing = popularity`.
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Recorded per-token expert routes from a `token_corpus` pass, as a
    /// manifest path. Requires `routing = corpus`. Routes are per token, so
    /// a corpus captured at any EP size folds to EP1.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--cudagraph-capture-sizes`, as for the TP = EP graph. `[]`: no padding (eager). Required, so that leaving it out cannot choose
    /// a price.
    pub cudagraph_capture_sizes: Vec<u32>,
    /// vLLM `VLLM_PP_LAYER_PARTITION`: layers per stage, `pp_size` counts
    /// summing to 45. Empty: vLLM's default `get_pp_indices` split.
    #[serde(default)]
    pub layer_partition: Vec<u32>,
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

impl Glm53FlashVllmFp8PpKdaDsaMoe {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<Pipeline<Batches>> {
        let model = checkpoint_config(&self.model, Glm53FlashQuant::Fp8Block)?;
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.n_routed_experts,
            experts_per_token: model.num_experts_per_tok,
            // One GPU owns every expert.
            ep_size: 1,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: model.num_moe_layers(),
        };
        // Ordinary decode: one row per request, so a verify block is one token.
        let demand = source.demand(0..model.num_moe_layers() as usize, 1)?;
        let parallel = Glm53FlashVllmFp8PpParallel {
            pp_size: self.pp_size,
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
            layer_partition: self.layer_partition.clone(),
            kernel_path: checked_kernel_path(Glm53FlashKernelPath {
                mla_layout_copies: self.mla_layout_copies,
                kda_qkv_copies: self.kda_qkv_copies,
                indexer_max_logits_mb: self.indexer_max_logits_mb,
            })?,
        };
        // A bad `pp_size` or `layer_partition` is reported on its own, not as a failed build.
        pipeline::stage_ranges(model.num_layers, &parallel)?;
        let constants = ConfigConstants::from_json(Path::new(&self.model.model_config))?;
        pipeline::build(name, &model, &parallel, &demand, &constants, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Glm53FlashVllmFp8PpKdaDsaMoe {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }

    fn is_pipeline(&self) -> bool {
        true
    }
}
