//! `type: minimax_m4_official_tp7_batch`

use std::path::Path;

use anyhow::Result;
use model_shared::spec::{ArchParams, ModelSpec};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{ensure_full_depth, OfficialRouting, OFFICIAL_ROUTING_KINDS};
use crate::programs::official::{self, UnisonOfficialModel};
use crate::programs::official::config::{OfficialStack, Plan};

/// MiniMax's own eight-rank TP7-batch decode graphs: index on rank 0, attention on ranks 1..8,
/// request-count segments up to `max_requests`, on the `speculative` worker.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct MinimaxM4OfficialTp7Batch {
    #[serde(flatten)]
    pub model: ModelSpec,
    #[param(cache_key)]
    pub draft_config: String,
    #[param(cache_key)]
    pub draft_tokens: u32,
    pub max_model_len: u32,
    /// Which experts a verify block's tokens go to: `uniform` (synthetic: equiprobable top-k experts) or
    /// `request_blocks` (measured, `request_block_popularity_file`).
    #[param(string, choices = OFFICIAL_ROUTING_KINDS, cache_key)]
    pub routing: OfficialRouting,
    /// Per-layer expert inclusion over whole verify blocks of a workload
    /// (single- and multi-request populations).
    #[serde(default)]
    #[param(cache_key)]
    pub request_block_popularity_file: Option<String>,
    /// Requests the captured graphs hold (1..=64): the most that run.
    #[param(cache_key)]
    pub max_requests: u32,
    /// 512-token pages in the plan's fixed target page pool.
    #[param(cache_key)]
    pub kv_pool_pages: u64,
    /// Router bias scale the request-block population was drawn with.
    #[serde(default)]
    #[param(default = 0.0, cache_key)]
    pub router_bias_scale: f64,
}

impl MinimaxM4OfficialTp7Batch {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonOfficialModel> {
        ensure_full_depth(&self.model)?;
        let plan = Plan {
            stack: OfficialStack::Tp7Batch,
            max_context: self.max_model_len,
            max_requests: self.max_requests,
            pool_pages: Some(self.kv_pool_pages),
            router_bias: Some(self.router_bias_scale),
            request_block_popularity_file: self.routing.request_blocks(self.request_block_popularity_file.as_deref())?,
        };
        official::build(&name, gpu, Path::new(&self.model.model_config), Path::new(&self.draft_config), plan, self.draft_tokens, bridge)
    }
}

impl ArchParams for MinimaxM4OfficialTp7Batch {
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
