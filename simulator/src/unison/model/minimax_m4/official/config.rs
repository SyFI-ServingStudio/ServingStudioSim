//! The official MiniMax M4 stack: its fixed layout, the model shape it accepts and the graphs one iteration runs.

use crate::contract::SpeculativeArchGroupInput;
use crate::unison::model::dspark_draft::DsparkConfig;
use crate::unison::model::minimax_m4::config::MinimaxM4ModelCfg;
use crate::unison::model::minimax_m4::official::kv as official_kv;
use crate::unison::model::minimax_m4::official::routing::{OfficialFfnRouting, RouterGeometry};
use anyhow::{ensure, Result};
use std::path::{Path, PathBuf};

pub(crate) const BACKEND: &str = "minimax_msa_v2_sm103";

pub(crate) const RANKS: u32 = 8;

pub(crate) const PAGE_TOKENS: u32 = official_kv::TP7_PAGE_TOKENS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OfficialStack {
    Dcp8,
    Tp7Batch,
}

impl OfficialStack {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Dcp8 => "dcp8",
            Self::Tp7Batch => "tp7_batch",
        }
    }
}

pub struct Plan {
    pub stack: OfficialStack,
    pub max_context: u32,
    pub max_requests: u32,
    pub pool_pages: Option<u64>,
    pub router_bias: Option<f64>,
    pub request_block_popularity_file: Option<PathBuf>,
}

pub(crate) struct ModelConfig {
    pub(crate) target: MinimaxM4ModelCfg,
    pub(crate) draft: DsparkConfig,
    pub(crate) lookahead: u32,
    pub(crate) positions: u32,
    pub(crate) plan: Plan,
    pub(crate) routing: OfficialFfnRouting,
}

impl ModelConfig {
    pub(crate) fn read(target: &Path, draft: &Path, plan: Plan, draft_tokens: u32) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct Source {
            index_lookahead_layers: u32,
            max_position_embeddings: u32,
            kv_cache_dtype: String,
            quantization_config: serde_json::Value,
        }
        let source: Source = serde_json::from_reader(std::fs::File::open(target)?)?;
        let target = MinimaxM4ModelCfg::from_json(target)?;
        let draft = DsparkConfig::from_json(draft)?;
        ensure!(
            source.quantization_config["routed_experts"] == "nvfp4"
                && target.intermediate_size
                    == target.num_experts_per_tok * target.moe_intermediate_size
                && source.quantization_config["dense_ffn"] == "mxfp8"
                && source.quantization_config["index_cache"] == "nvfp4"
                && source.kv_cache_dtype == "fp8_e4m3",
            "unsupported official target quantization"
        );
        ensure!(
            draft.block_size == draft_tokens
                && draft.hidden_size == target.hidden_size
                && draft.vocab_size == target.vocab_size
                && source.index_lookahead_layers <= target.num_hidden_layers,
            "incompatible target, draft or lookahead geometry"
        );
        ensure!(
            (1..=source.max_position_embeddings).contains(&plan.max_context),
            "invalid maximum context"
        );
        ensure!(
            match plan.stack {
                OfficialStack::Dcp8 => plan.max_requests == 1 && plan.pool_pages.is_none(),
                OfficialStack::Tp7Batch =>
                    (1..=64).contains(&plan.max_requests) && plan.pool_pages.is_some_and(|p| p > 0),
            },
            "invalid physical page pool or plan request capacity"
        );
        let routing = OfficialFfnRouting::load(
            plan.request_block_popularity_file.as_deref(),
            plan.stack.name(),
            plan.router_bias,
            plan.max_requests,
            RouterGeometry {
                layers: target.num_hidden_layers as usize,
                dense_layers: target.first_k_dense_replace as usize,
                experts: target.n_routed_experts,
                top_k: target.num_experts_per_tok,
                verify_rows: draft.block_size + 1,
            },
        )?;
        Ok(Self {
            target,
            draft,
            lookahead: source.index_lookahead_layers,
            positions: source.max_position_embeddings,
            routing,
            plan,
        })
    }
}

/// One request of the captured verify graph this step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GraphRequest {
    /// Committed target history before the first verify row.
    pub(crate) history: u32,
    /// Rows this verify commits (the target token plus accepted drafts).
    pub(crate) committed: u32,
    /// Rows the TP7 draft commit launch folds in at the start of the step.
    pub(crate) previous_commit: u32,
}

/// The graph's requests: each resident decode at its history, and each
/// one-token append after a resident prefix (a request's first step) at that
/// prefix with one committed row and nothing earlier to fold in.
///
/// The TP7 draft graph's commit launch folds in the rows the previous step
/// committed. The speculative contract carries this step's commits only, so
/// a resident decode's previous commit is taken as its current one: the same
/// per-request acceptance draws, one step apart.
pub(crate) fn graph_requests(group: &SpeculativeArchGroupInput) -> Vec<GraphRequest> {
    let appends = group
        .prefill_chunk_pairs
        .iter()
        .map(|&(prefix, _)| GraphRequest {
            history: prefix,
            committed: 1,
            previous_commit: 0,
        });
    let decodes = group.decode_requests.iter().map(|r| GraphRequest {
        history: r.kv_len - r.query_len,
        committed: r.committed_rows,
        previous_commit: r.committed_rows,
    });
    appends.chain(decodes).collect()
}

#[cfg(test)]
mod tests {
    use crate::contract::SpeculativeDecodeInput;
    use crate::unison::model::minimax_m4::official::config::*;

    #[test]
    fn a_requests_first_step_is_the_graph_at_its_resident_prefix() {
        let group = SpeculativeArchGroupInput {
            batch_tokens: 9,
            prefill_tokens: 1,
            decode_tokens: 8,
            prefill_chunk_pairs: vec![(900, 1)],
            decode_requests: vec![SpeculativeDecodeInput {
                kv_len: 5008,
                query_len: 8,
                committed_rows: 3,
            }],
            total_kv_len: 5000,
        };
        assert_eq!(
            graph_requests(&group),
            [
                GraphRequest {
                    history: 900,
                    committed: 1,
                    previous_commit: 0,
                },
                GraphRequest {
                    history: 5000,
                    committed: 3,
                    previous_commit: 3,
                },
            ]
        );
    }
}
