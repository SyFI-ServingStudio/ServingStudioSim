//! `type: minimax_m4_official_dcp8`

use std::path::Path;

use anyhow::Result;
use engine::model::spec::{ArchParams, ModelSpec};
use engine::timing::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::ensure_full_depth;
use crate::programs::official::{self, UnisonOfficialModel};
use crate::programs::official::config::{OfficialStack, Plan};

/// MiniMax's own eight-rank DCP8 decode graph for one request, on the `speculative` worker.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct MinimaxM4OfficialDcp8 {
    #[serde(flatten)]
    pub model: ModelSpec,
    #[param(cache_key)]
    pub draft_config: String,
    #[param(cache_key)]
    pub draft_tokens: u32,
    pub max_model_len: u32,
    /// Per-layer expert inclusion over whole verify blocks of a workload
    /// (`model/expert_popularity/*.request_blocks.json`). Unset: routed
    /// rows draw equiprobable top-k experts.
    #[serde(default)]
    #[param(cache_key)]
    pub request_block_popularity_file: Option<String>,
}

impl MinimaxM4OfficialDcp8 {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonOfficialModel> {
        ensure_full_depth(&self.model)?;
        let plan = Plan {
            stack: OfficialStack::Dcp8,
            max_context: self.max_model_len,
            max_requests: 1,
            pool_pages: None,
            router_bias: None,
            request_block_popularity_file: self.request_block_popularity_file.as_ref().map(Into::into),
        };
        official::build(&name, gpu, Path::new(&self.model.model_config), Path::new(&self.draft_config), plan, self.draft_tokens, bridge)
    }
}

impl ArchParams for MinimaxM4OfficialDcp8 {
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
