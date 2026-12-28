//! The DSpark draft: its checkpoint config, and how an iteration with it is read.

use crate::contract::SpeculativeArchInput;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::BuildError;
use crate::unison::model::deepseek_v41::config::{
    normalize_step, prefill_pairs, BoundedReplay, DeepseekV41AttentionEntry,
    DeepseekV41AttentionLayer, DeepseekV41AttentionTpWorkletInput, DeepseekV41CudaGraphs,
    DeepseekV41IndexRole, DeepseekV41ModelCfg, DeepseekV41Step, LayerKind, NormalizedInput,
};
use crate::unison::model::deepseek_v41::plumbing::PlumbingShape;
use crate::unison::op::compound::deepseek_v41_indexer::DeepseekV41CandidateRole;
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::path::Path;

/// The draft layers' compress ratio: SWA only.
pub(crate) const DRAFT_COMPRESS_RATIO: u32 = 0;

pub(crate) const ARCH_KIND: &str = "deepseek_v41_vllm_dspark";

pub(crate) fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

/// The DSpark fields of the checkpoint's `text_config`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DsparkCfg {
    /// `num_nextn_predict_layers`: draft decoder layers (3).
    pub num_draft_layers: u32,
    /// `dspark_block_size`: positions one proposal drafts (5).
    pub block_size: u32,
    /// `dspark_target_layer_ids`: target layers feeding `main_proj` ([37, 38, 39]).
    pub target_layer_ids: Vec<u32>,
    /// `dspark_markov_rank` (256).
    pub markov_rank: u32,
    /// `dspark_n_routed_experts` (128).
    pub num_experts: u32,
    /// `dspark_num_experts_per_tok` (3).
    pub top_k: u32,
}

#[derive(Deserialize)]
pub(crate) struct JsonDsparkConfig {
    num_nextn_predict_layers: u32,
    num_hidden_layers: u32,
    compress_ratios: Vec<u32>,
    dspark_block_size: u32,
    dspark_target_layer_ids: Vec<u32>,
    dspark_markov_rank: u32,
    dspark_n_routed_experts: u32,
    dspark_num_experts_per_tok: u32,
}

impl DsparkCfg {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading DeepSeek V4.1 config {}", path.display()))?;
        let raw: JsonDsparkConfig =
            serde_json::from_str(&text).context("parsing the DSpark fields")?;
        let body = raw.num_hidden_layers as usize;
        ensure!(
            raw.compress_ratios.len() == body + raw.num_nextn_predict_layers as usize
                && raw.compress_ratios[body..]
                    .iter()
                    .all(|&ratio| ratio == DRAFT_COMPRESS_RATIO),
            "DSpark draft layers must be SWA-only (compress ratio 0)"
        );
        ensure!(
            !raw.dspark_target_layer_ids.is_empty()
                && raw
                    .dspark_target_layer_ids
                    .iter()
                    .all(|&layer| layer < raw.num_hidden_layers),
            "dspark_target_layer_ids must name body layers, got {:?}",
            raw.dspark_target_layer_ids
        );
        ensure!(
            raw.num_nextn_predict_layers > 0
                && raw.dspark_block_size > 0
                && raw.dspark_markov_rank > 0
                && raw.dspark_num_experts_per_tok > 0
                && raw.dspark_num_experts_per_tok <= raw.dspark_n_routed_experts,
            "DSpark config fields must be positive with top-k <= experts"
        );
        Ok(Self {
            num_draft_layers: raw.num_nextn_predict_layers,
            block_size: raw.dspark_block_size,
            target_layer_ids: raw.dspark_target_layer_ids,
            markov_rank: raw.dspark_markov_rank,
            num_experts: raw.dspark_n_routed_experts,
            top_k: raw.dspark_num_experts_per_tok,
        })
    }
}

/// The draft MoE geometry over the target's checkpoint facts.
pub(crate) fn draft_model(model: &DeepseekV41ModelCfg, dspark: &DsparkCfg) -> DeepseekV41ModelCfg {
    DeepseekV41ModelCfg {
        num_experts: dspark.num_experts,
        top_k: dspark.top_k,
        ..model.clone()
    }
}

pub(crate) fn draft_kind(entry: DeepseekV41AttentionEntry) -> LayerKind {
    LayerKind {
        attention: DeepseekV41AttentionLayer {
            entry,
            compress_ratio: DRAFT_COMPRESS_RATIO,
            kv_source: false,
            index: DeepseekV41IndexRole::None,
            candidate: DeepseekV41CandidateRole::None,
        },
        engram: false,
        candidate_metadata: false,
        paged_metadata: false,
    }
}

/// Checks shared by the TP and DP proposers.
pub(crate) fn check_draft(
    dspark: &DsparkCfg,
    draft_demand: &ExpertDemand,
    draft_tokens: u32,
) -> std::result::Result<(), BuildError> {
    if draft_tokens != dspark.block_size {
        return Err(fit_failed(format!(
            "DSpark drafts dspark_block_size = {} positions per proposal, got draft_tokens {draft_tokens}",
            dspark.block_size
        )));
    }
    if draft_demand.num_experts() != dspark.num_experts as usize {
        return Err(fit_failed(format!(
            "draft expert demand covers {} experts, expected {}",
            draft_demand.num_experts(),
            dspark.num_experts
        )));
    }
    Ok(())
}

/// The draft call's shapes.
pub(crate) struct DraftStep {
    /// Target rows scheduled this step: the context-KV rows.
    pub(crate) context_tokens: u32,
    /// Requests the draft graph runs (padded to its FULL graph size).
    pub(crate) requests: u32,
    /// `draft_tokens x requests`: the backbone's rows.
    pub(crate) rows: u32,
    /// `draft_tokens x` live requests: the query rows the DFlash input prep
    /// marks non-padding (`_prepare_dflash_inputs_kernel`); the graph's pad
    /// slots past them are padding.
    pub(crate) scheduled_rows: u32,
    pub(crate) attention: DeepseekV41AttentionTpWorkletInput,
}

/// Split one speculative step into the target verify input, the decode
/// request count the sampler resamples, and the draft call's shapes.
pub(crate) fn normalize_dspark_input(
    graphs: &DeepseekV41CudaGraphs,
    input: &SpeculativeArchInput,
    draft_tokens: u32,
    max_model_len: u32,
    replay: Option<&BoundedReplay>,
) -> std::result::Result<(NormalizedInput, u32, DraftStep, PlumbingShape), String> {
    if input.draft_tokens != draft_tokens {
        return Err(format!(
            "input draft_tokens {} must match model draft_tokens {draft_tokens}",
            input.draft_tokens
        ));
    }
    if input.groups.len() != 1 {
        return Err(format!(
            "TP attention takes exactly one group, got {}",
            input.groups.len()
        ));
    }
    let group = &input.groups[0];
    let prefill = prefill_pairs(&group.prefill_chunk_pairs, max_model_len)?;
    let mut decode = Vec::with_capacity(group.decode_requests.len());
    for (index, request) in group.decode_requests.iter().enumerate() {
        request
            .check_verify_row(draft_tokens, max_model_len)
            .map_err(|reason| format!("decode request {index}: {reason}"))?;
        decode.push((request.query_len, request.kv_len));
    }
    let prefill_tokens: u32 = prefill.iter().map(|&(q, _)| q).sum();
    let decode_tokens: u32 = decode.iter().map(|&(q, _)| q).sum();
    if group.prefill_tokens != prefill_tokens
        || group.decode_tokens != decode_tokens
        || group.batch_tokens != prefill_tokens + decode_tokens
    {
        return Err("group token accounting is inconsistent".into());
    }
    // Every prefill chunk yields one logits row; every verify row one more.
    let logits_rows = prefill.len() as u32 + decode_tokens;
    let step = DeepseekV41Step { prefill, decode };
    let target = normalize_step(graphs, &step, draft_tokens + 1, logits_rows, replay, None);

    // Every scheduled request drafts a block. The draft forward is one FULL
    // graph keyed by the request count (the verify width's capture sizes);
    // past the largest it runs eager at the live count.
    let live = step.request_count();
    let graph = graphs.full_decode_requests(live, draft_tokens + 1);
    let requests = if live == 0 { 0 } else { graph.unwrap_or(live) };
    let rows = requests * draft_tokens;
    // Each draft row attends its request's window plus the block before it.
    let decode_kv_lens = step
        .prefill
        .iter()
        .map(|&(_, context)| context)
        .chain(step.decode.iter().map(|&(_, kv)| kv))
        .flat_map(|context| {
            (0..draft_tokens).map(move |offset| {
                context
                    .saturating_add(offset)
                    .min(max_model_len.saturating_sub(1))
            })
        })
        .collect();
    let plumbing = PlumbingShape {
        padded_tokens: target.full.rows,
        requests: live,
        contexts: step
            .prefill
            .iter()
            .map(|&(_, context)| context)
            .chain(step.decode.iter().map(|&(_, kv)| kv))
            .collect(),
        logits_rows: target.logits_rows,
        draft_requests: requests,
        draft_rows: rows,
    };
    let draft = DraftStep {
        context_tokens: group.batch_tokens,
        requests,
        rows,
        scheduled_rows: live.min(requests) * draft_tokens,
        attention: DeepseekV41AttentionTpWorkletInput {
            num_tokens: rows,
            prefill_query_context_pairs: Vec::new(),
            decode_kv_lens,
            aux_stream_live: graph.is_some(),
            full_graph: graph.is_some(),
            // Draft layers have no `mhc_stream` (`dspark.py:128-138`).
            mhc_overlap: false,
            write_kv_only: false,
            kv_written: false,
        },
    };
    Ok((target, step.decode.len() as u32, draft, plumbing))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch_selector::config::ModelSpec;
    use crate::contract::{SpeculativeArchGroupInput, SpeculativeDecodeInput};
    use crate::unison::model::deepseek_v41::config::{
        kv_cache_layout, kv_groups, vllm_default_cudagraph_capture_sizes, MAX_NUM_SEQS,
    };

    const CONFIG: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/model/config/deepseek_v41_flash.json"
    );

    fn model_cfg() -> DeepseekV41ModelCfg {
        let spec = ModelSpec {
            model_config: CONFIG.into(),
            num_layers: None,
            sim_num_layers: None,
            fp8: true,
            unison: false,
        };
        DeepseekV41ModelCfg::from_json(Path::new(CONFIG), &spec).unwrap()
    }

    fn dspark() -> DsparkCfg {
        DsparkCfg::from_json(Path::new(CONFIG)).unwrap()
    }

    fn uniform(experts: usize, layers: usize) -> ExpertDemand {
        ExpertDemand::Popularity {
            layerwise_global_ppm: vec![vec![1_000_000 / experts as u32; experts]; layers],
        }
    }

    #[test]
    fn checkpoint_dspark_fields_load() {
        assert_eq!(
            dspark(),
            DsparkCfg {
                num_draft_layers: 3,
                block_size: 5,
                target_layer_ids: vec![37, 38, 39],
                markov_rank: 256,
                num_experts: 128,
                top_k: 3,
            }
        );
    }

    #[test]
    fn draft_tokens_must_be_the_dspark_block() {
        assert!(check_draft(&dspark(), &uniform(128, 1), 5).is_ok());
        assert!(check_draft(&dspark(), &uniform(128, 1), 4).is_err());
    }

    #[test]
    fn kv_groups_follow_the_captured_groups() {
        // vLLM logs `kv cache group sizes (32 x6, 128, 8)`: six SWA groups,
        // one packed full group, one compressor-ring group.
        let groups = kv_groups(&model_cfg(), dspark().num_draft_layers);
        assert_eq!((groups.swa, groups.full, groups.ring), (6, 1, 1));
    }

    /// The TP4 DSpark capture's KV pool: 566,723 blocks per rank of
    /// 152,064 B logged "GPU KV cache size: 40,746,855 tokens, Maximum
    /// concurrency for 131,072 tokens per request: 310.87x". The draft adds three SWA layers
    /// to the target's 40 (six 32-token SWA groups instead of five).
    #[test]
    fn kv_cache_layout_reproduces_the_dspark_capture_pool() {
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        let layout = kv_cache_layout(&model_cfg(), 4, dspark().num_draft_layers);
        let block = 152_064_u64;
        assert_eq!(layout.engine.fixed_device_bytes, 4 * block);
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * 2048),
            ..Default::default()
        };
        let budget = 4 * 566_723 * block;
        let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
        let concurrency = accounting.concurrency_at(131_072);
        let logged = 310.87;
        assert!(
            (concurrency / logged - 1.0).abs() < 0.005,
            "{concurrency} vs {logged}"
        );
    }

    fn step(decode: &[(u32, u32)], prefill: &[(u32, u32)]) -> SpeculativeArchInput {
        let decode_requests: Vec<_> = decode
            .iter()
            .map(|&(kv_len, query_len)| SpeculativeDecodeInput {
                kv_len,
                query_len,
                committed_rows: query_len,
            })
            .collect();
        let prefill_tokens = prefill.iter().map(|&(_, a)| a).sum();
        let decode_tokens = decode.iter().map(|&(_, q)| q).sum();
        SpeculativeArchInput {
            draft_tokens: 5,
            groups: vec![SpeculativeArchGroupInput {
                batch_tokens: prefill_tokens + decode_tokens,
                prefill_tokens,
                decode_tokens,
                prefill_chunk_pairs: prefill.to_vec(),
                decode_requests,
                total_kv_len: 0,
            }],
            tokens_per_source_rank: Vec::new(),
            dsa_cp: Vec::new(),
        }
    }

    fn graphs() -> DeepseekV41CudaGraphs {
        DeepseekV41CudaGraphs::new(
            &vllm_default_cudagraph_capture_sizes(2048),
            MAX_NUM_SEQS,
            &[6],
        )
    }

    #[test]
    fn draft_runs_five_rows_per_padded_request_and_context_kv_every_target_row() {
        let (target, decode, draft, plumbing) = normalize_dspark_input(
            &graphs(),
            &step(&[(1000, 6); 3], &[(0, 200)]),
            5,
            131_072,
            None,
        )
        .unwrap();
        assert_eq!(decode, 3);
        assert_eq!(target.logits_rows, 1 + 18);
        assert_eq!(draft.context_tokens, 218);
        // Four requests run the four-request draft graph.
        assert_eq!((draft.requests, draft.rows), (4, 20));
        assert_eq!(draft.attention.decode_kv_lens.len(), 20);
        // The plumbing sees the live requests, the padded verify rows and the
        // draft graph's shapes.
        assert_eq!(plumbing.requests, 4);
        assert_eq!(plumbing.contexts, vec![200, 1000, 1000, 1000]);
        assert_eq!(plumbing.padded_tokens, target.full.rows);
        assert_eq!((plumbing.draft_requests, plumbing.draft_rows), (4, 20));
        // Five requests pad to the six-request graph (no 5 at q = 6).
        let (target, _, draft, _) =
            normalize_dspark_input(&graphs(), &step(&[(1000, 6); 5], &[]), 5, 131_072, None)
                .unwrap();
        assert_eq!(target.full.rows, 36);
        assert_eq!((draft.requests, draft.rows), (6, 30));
        assert!(
            normalize_dspark_input(&graphs(), &step(&[(1000, 6)], &[]), 4, 131_072, None).is_err()
        );
    }
}
