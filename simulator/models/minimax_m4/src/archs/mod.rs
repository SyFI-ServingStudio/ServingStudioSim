//! The ways this model can be deployed: one file per `arch` type and named after it, with its parameters and how they become a built
//! model. How the model computes is in [`programs`](crate::programs).

mod minimax_m4_cp_prefill_ep_moe;
mod minimax_m4_dp_attn_ep_moe_dspark;
mod minimax_m4_official_dcp8;
mod minimax_m4_official_tp7_batch;
mod minimax_m4_owner_attn_ep_moe_dspark;
mod minimax_m4_pp;
mod minimax_m4_tp_attn_ep_moe_dspark;

use std::path::Path;
use std::sync::Arc;

use anyhow::{ensure, Error, Result};
use engine::model::dspark_draft::DsparkConfig;
use engine::model::routing::ExpertDemandSource;
use engine::model::spec::{ModelSpec, RoutingKind};
use engine::op::hisparse::{HisparseConfig, HisparsePrefill, MissTable};
use engine::timing::expert_demand::ExpertDemand;

pub use minimax_m4_cp_prefill_ep_moe::MinimaxM4CpPrefillEpMoe;
pub use minimax_m4_dp_attn_ep_moe_dspark::MinimaxM4DpAttnEpMoeDspark;
pub use minimax_m4_official_dcp8::MinimaxM4OfficialDcp8;
pub use minimax_m4_official_tp7_batch::MinimaxM4OfficialTp7Batch;
pub use minimax_m4_owner_attn_ep_moe_dspark::MinimaxM4OwnerAttnEpMoeDspark;
pub use minimax_m4_pp::MinimaxM4Pp;
pub use minimax_m4_tp_attn_ep_moe_dspark::MinimaxM4TpAttnEpMoeDspark;

use crate::config::{MinimaxM4ModelCfg, MinimaxM4Parallel};

/// The `attention_prologue` choices ([`AttentionPrologue::parse`](crate::config::AttentionPrologue::parse)).
const ATTENTION_PROLOGUES: [&str; 2] = ["fused", "separate"];

/// The official graphs are captured at the checkpoint's own depth.
fn ensure_full_depth(spec: &ModelSpec) -> Result<()> {
    ensure!(spec.num_layers.is_none() && spec.sim_num_layers.is_none(), "the official graphs run the full checkpoint depth");
    Ok(())
}

/// The target's and the draft's config. An arch without a draft still reads the draft's: the build takes its numbers.
fn load_configs(spec: &ModelSpec, draft_config: Option<&str>) -> Result<(MinimaxM4ModelCfg, DsparkConfig)> {
    ensure!(
        spec.num_layers.is_none() && spec.sim_num_layers.is_none(),
        "MiniMax-M4 rejects num_layers/sim_num_layers overrides: the dense/MoE schedule is fixed"
    );
    let model = MinimaxM4ModelCfg::from_json(Path::new(&spec.model_config))?;
    let draft = DsparkConfig::from_json(Path::new(draft_config.unwrap_or("model/config/minimax_m4_dspark.json")))?;
    Ok((model, draft))
}

/// The routed experts' demand at the width of a verify. No routing corpus of this model exists.
fn expert_demand(model: &MinimaxM4ModelCfg, parallel: &MinimaxM4Parallel, routing: RoutingKind, seed: Option<u64>, expert_popularity_file: Option<&str>) -> Result<ExpertDemand> {
    let source = ExpertDemandSource {
        kind: routing,
        seed,
        num_experts: model.n_routed_experts,
        experts_per_token: model.num_experts_per_tok,
        ep_size: parallel.ep_size(),
        expert_popularity_file,
        token_corpus_file: None,
        num_routed_layers: model.num_moe_layers(),
    };
    source.demand(0..model.num_moe_layers() as usize, parallel.draft_tokens + 1)
}

/// The `hisparse_*` params of the archs that can keep the K/V cache in host memory.
struct HisparseParams<'a> {
    buffer_tokens: Option<u32>,
    host_dram_gb_per_node: Option<f64>,
    gpus_per_node: Option<u16>,
    h2d_gb_per_s: Option<f64>,
    exposed_io_fraction: Option<f64>,
    miss_table: Option<&'a str>,
    prefill: Option<&'a str>,
}

impl HisparseParams<'_> {
    /// `None` unless `hisparse_buffer_tokens` is set. The program validates it: the model's block selection fixes `top_k` and rounds the
    /// buffer to whole blocks first.
    fn config(self) -> Result<Option<HisparseConfig>> {
        let Some(buffer_tokens) = self.buffer_tokens else {
            return Ok(None);
        };
        let defaults = HisparseConfig::default();
        Ok(Some(HisparseConfig {
            buffer_tokens,
            host_dram_gb_per_node: self.host_dram_gb_per_node.unwrap_or(defaults.host_dram_gb_per_node),
            gpus_per_node: self.gpus_per_node,
            h2d_gb_per_s: self.h2d_gb_per_s.unwrap_or(defaults.h2d_gb_per_s),
            exposed_io_fraction: self.exposed_io_fraction.unwrap_or(defaults.exposed_io_fraction),
            miss_table: self.miss_table.map(MissTable::load).transpose().map_err(Error::msg)?.map(Arc::new),
            prefill: HisparsePrefill::parse(self.prefill).map_err(Error::msg)?,
            ..defaults
        }))
    }
}
