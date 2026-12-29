//! `type: minimax_m4_cp_prefill_ep_moe`

use anyhow::{ensure, Context, Result};
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, MARGINAL_ROUTING_KINDS};
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{expert_demand, load_configs, ATTENTION_PROLOGUES};
use crate::config::{expert_placement, AttentionPlacement, AttentionPrologue, IndexerSplit, MinimaxM4Parallel};
use crate::programs::ep_moe::{self, UnisonMinimaxM4Model};

/// GPUs of the group: one NVLink board.
const RANKS: u16 = 8;

const fn default_tp_size() -> u16 {
    8
}

fn default_attention_prologue() -> String {
    "fused".to_string()
}

const fn default_max_model_len() -> u32 {
    1_048_576
}

const fn default_max_batch_tokens() -> u32 {
    8192
}

/// MiniMax-M4 context-parallel prefill on one eight-GPU NVLink group: every chunk's rows are split
/// over the eight ranks, which all hold the request's whole KV and index cache; a resident prefix
/// is broadcast to them before its first chunk. W_q / W_o and the dense FFN are TP over projection
/// groups of `tp_size`; NVFP4 MegaMoE EP = 8 on each rank's rows. Prefill rows only
/// (chunked-prefill worker).
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct MinimaxM4CpPrefillEpMoe {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Projection group width (W_q / W_o / dense FFN TP): 1, 2, 4 or 8.
    #[serde(default = "default_tp_size")]
    #[param(default = 8, cache_key)]
    pub tp_size: u16,
    /// The MSA2 attention prologue, as the TP tag (`fused` | `separate`).
    #[serde(default = "default_attention_prologue")]
    #[param(string, default = "fused", choices = ATTENTION_PROLOGUES, cache_key)]
    pub attention_prologue: String,
    #[serde(default = "default_max_model_len")]
    #[param(default = 1048576, cache_key)]
    pub max_model_len: u32,
    /// New rows the eight ranks run together per iteration.
    #[serde(default = "default_max_batch_tokens")]
    #[param(default = 8192, cache_key)]
    pub max_batch_tokens: u32,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`)
    /// or `popularity` (measured loads, `expert_popularity_file`).
    /// No M4 routing corpus exists.
    #[param(string, choices = MARGINAL_ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Redundant (EPLB) expert slots, as the TP tag.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub num_redundant_experts: u32,
    /// Forced load balance, as the TP tag.
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub force_load_balance: bool,
}

impl MinimaxM4CpPrefillEpMoe {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonMinimaxM4Model> {
        ensure!(
            self.tp_size > 0 && RANKS % self.tp_size == 0,
            "tp_size {} must be 1, 2, 4 or 8: projection groups of the {RANKS} context-parallel ranks",
            self.tp_size
        );
        let parallel = MinimaxM4Parallel {
            tp_size: self.tp_size,
            dp_size: RANKS / self.tp_size,
            gpu_name: gpu.to_string(),
            max_model_len: self.max_model_len,
            max_batch_tokens: self.max_batch_tokens,
            cudagraph_capture_sizes: Vec::new(),
            draft_tokens: 0,
            fused_ag_min_rows: u32::MAX,
            fused_rs_min_rows: u32::MAX,
            attention_prologue: AttentionPrologue::parse(&self.attention_prologue)?,
            indexer_split: IndexerSplit::Replicated,
            attention: AttentionPlacement::ContextParallel,
            draft_nccl_all_reduce: false,
            expert_placement: expert_placement(self.num_redundant_experts, self.force_load_balance),
            backends: Default::default(),
        };
        let (model, draft) = load_configs(&self.model, None)?;
        let demand = expert_demand(&model, &parallel, self.routing, self.routing_seed, self.expert_popularity_file.as_deref())?;
        ep_moe::build(name, &model, &draft, parallel, &demand, None, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for MinimaxM4CpPrefillEpMoe {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }

    fn max_batch_tokens(&self) -> Option<u32> {
        Some(self.max_batch_tokens)
    }
}
