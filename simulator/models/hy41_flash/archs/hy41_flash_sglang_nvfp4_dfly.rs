//! `type: hy41_flash_sglang_nvfp4_dfly`

use anyhow::{ensure, Context, Result};
use common::Fabric;
use kernel::PerfApiBridge;
use language::config_constants::ConfigConstants;
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use schema_derive::ParamStruct;
use serde::Deserialize;

use crate::config::Hy41FlashCfg;
use crate::program::{Deployment, Hy41FlashModel};
use crate::rules::{verify_graph_sizes, Engine};

/// Hy4.1-flash's NVFP4 checkpoint with its DFly draft on SGLang's image for the model, tensor parallel over `tp_size` GPUs with NVLink. A
/// step is a pure verification or a pure prefill. Greedy sampling only.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Hy41FlashSglangNvfp4Dfly {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// SGLang `--tp-size`. Every expert's width is split over the GPUs, not the experts.
    #[param(cache_key)]
    pub tp_size: u32,
    /// Which experts a token goes to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`), `popularity`
    /// (measured loads, `expert_popularity_file`) or `corpus` (recorded routes, `token_corpus_file`).
    #[param(string, choices = ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Per-token routes (`routing = corpus`).
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// SGLang `--context-length`; absent, the model's.
    #[serde(default)]
    #[param(cache_key)]
    pub max_model_len: Option<u32>,
    /// SGLang `--max-running-requests`, which also ends the list of graph sizes. A run writes it as the worker's `max_num_seqs`.
    #[param(cache_key)]
    pub max_running_requests: u32,
    /// SGLang `--chunked-prefill-size`: most tokens of a prefill step. A run writes it as the worker's `max_batch_tokens`.
    #[param(cache_key)]
    pub chunked_prefill_size: u32,
    /// Tokens drafted per request and step: the checkpoint's `dfly_block_size` less one.
    #[param(cache_key)]
    pub draft_tokens: u32,
}

impl Hy41FlashSglangNvfp4Dfly {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<Hy41FlashModel> {
        let model = Hy41FlashCfg::from_json(&self.model)?;
        let engine = Engine {
            gpu_name: gpu.to_string(),
            fabric: Fabric::Nvlink,
            tp_size: self.tp_size,
            max_model_len: self.max_model_len()?,
            max_running_requests: self.max_running_requests,
            chunked_prefill_size: self.chunked_prefill_size,
            verify_graph_sizes: verify_graph_sizes(self.max_running_requests),
            draft_tokens: self.draft_tokens,
        };
        engine.check(&model)?;
        let routed_layers = model.num_layers() - model.dense_layers;
        let demand = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.num_experts,
            experts_per_token: model.top_k,
            // Every GPU runs every expert.
            ep_size: 1,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: routed_layers,
        }.demand(0..routed_layers as usize, engine.verify_rows())?;
        let constants = ConfigConstants::from_json(self.model.model_config.as_ref())?;
        Hy41FlashModel::build(&name, Deployment { engine, model, constants, demand }, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Hy41FlashSglangNvfp4Dfly {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        let longest = self.model.max_position_embeddings()?;
        let max_model_len = self.max_model_len.unwrap_or(longest);
        ensure!((1..=longest).contains(&max_model_len), "max_model_len must be 1..={longest} (the checkpoint's max_position_embeddings), got {max_model_len}");
        Ok(max_model_len)
    }

    fn draft_tokens(&self) -> Option<u32> {
        Some(self.draft_tokens)
    }

    fn separates_prefill_and_decode(&self) -> bool {
        true
    }
}
