//! DeepInfer's DFlash step: the graphs it pads to, the sampler and how an iteration is read.

use crate::contract::SpeculativeArchInput;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::BuildError;
use crate::unison::model::deepseek_v41::config::{
    layer_input, prefill_pairs, BoundedReplay, DeepseekV41AttentionTpWorkletInput,
    DeepseekV41CudaGraphs, DeepseekV41Step, GraphMode, LayerInput,
};
use crate::unison::model::deepseek_v41::data_parallel::{
    fit_failed, normalize_dp_steps, DeepseekV41VllmDpParallel, DpLayerInput, DpStep, DP_SIZE,
};
use crate::unison::model::deepseek_v41::dspark::{check_draft, DsparkCfg};
use crate::unison::model::deepseek_v41::plumbing::PlumbingShape;

/// DeepInfer's graph sizes (`cuda_graph_runner.py` `build_graph_batch_sizes`):
/// powers of two below `interval`, then multiples of `interval`, then `max`.
pub(crate) fn graph_sizes(max_size: u32, interval: u32) -> Vec<u32> {
    assert!(
        max_size > 0 && interval > 0,
        "graph sizes need a positive max and interval"
    );
    let interval = interval.min(max_size);
    let mut sizes = Vec::new();
    let mut size = 1;
    while size < interval {
        sizes.push(size);
        size *= 2;
    }
    sizes.extend((interval..max_size).step_by(interval as usize));
    sizes.push(max_size);
    sizes
}

/// The captured size a replay of `n` uses (`select`: the first size >= n);
/// `None` past the largest graph.
pub(crate) fn graph_for(sizes: &[u32], n: u32) -> Option<u32> {
    sizes.iter().copied().find(|&size| size >= n)
}

/// The requests' sampling parameters, as far as they change the sampler's
/// launches (every request alike).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeepInferSampling {
    /// `top_p < 1`: the fused sampler's top-p radix pass runs.
    pub top_p: bool,
    /// `top_k > 0`: its top-k radix pass runs.
    pub top_k: bool,
    /// `top_logprobs`: a sorted top-k over the kept logprobs per verify row
    /// (`_prepare_top_info`); 0 = none.
    pub top_logprobs: u32,
}

/// One rank's step shapes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DflashShape {
    pub target_rows: u32,
    pub requests: u32,
    pub logits_rows: u32,
    pub draft_requests: u32,
    pub draft_rows: u32,
}

/// `DEEPINFER_SAMPLER_FORCE_TOPK` as DeepInfer's benchmark sets it
/// (`sampler_force_topk 1024` in the capture's results.jsonl).
pub(crate) const DEEPINFER_SAMPLER_FORCE_TOPK: u32 = 1024;

/// DeepInfer's TileLang `fused_sample`.
pub(crate) const DEEPINFER_SAMPLE_BACKENDS: &[&str] = &["tilelang"];

/// DeepInfer's DFlash options of the DP DSpark arch.
#[derive(Clone, Copy, Debug)]
pub struct DflashDeepInfer {
    /// `dflash_num_extra_experts`: the draft MoE's redundant slots.
    pub draft_num_redundant_experts: u32,
    /// `DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL`.
    pub graph_interval: u32,
    /// `DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL`.
    pub draft_graph_interval: u32,
    pub sampling: DeepInferSampling,
}

/// `target` is lane B's DP expansion; `draft_demand` covers the draft MoE.
/// DeepInfer's DFlash step: the graphs it pads the target and the draft to, and the sampler's cut.
pub(crate) struct DflashRules {
    pub(crate) target_graph_sizes: Vec<u32>,
    pub(crate) draft_graph_sizes: Vec<u32>,
    pub(crate) kept_logits: u32,
}

/// The checks a DP target with a draft needs beyond the target's own, and the draft's rules.
pub(crate) fn draft_rules(
    dspark: &DsparkCfg,
    parallel: &DeepseekV41VllmDpParallel,
    draft_demand: &ExpertDemand,
    draft_tokens: u32,
    dflash: Option<DflashDeepInfer>,
) -> std::result::Result<Option<DflashRules>, BuildError> {
    check_draft(dspark, draft_demand, draft_tokens)?;
    let engine = parallel.deepinfer;
    if engine.is_some() != dflash.is_some() {
        return Err(BuildError::FitFailed {
            kind: "deepseek_v41_vllm_dp_attn_ep_moe_dspark",
            reason: "the DFlash options come with engine: deepinfer and only with it".into(),
        });
    }
    let Some((engine, dflash)) = engine.zip(dflash) else {
        return Ok(None);
    };
    // Every draft layer routes from the draft's one demand row.
    draft_demand
        .layer(0)
        .map_err(|err| fit_failed(format!("mega MoE demand: {err:#}")))?;
    let verify_width = draft_tokens + 1;
    Ok(Some(DflashRules {
        target_graph_sizes: graph_sizes(engine.max_num_seqs * verify_width, dflash.graph_interval),
        draft_graph_sizes: graph_sizes(engine.max_num_seqs, dflash.draft_graph_interval),
        kept_logits: DEEPINFER_SAMPLER_FORCE_TOPK,
    }))
}

/// One rank's draft call.
#[derive(Clone, Debug)]
pub(crate) struct RankDraft {
    /// Verified rows sampled on this rank (0 on an idle rank).
    pub(crate) logits_rows: u32,
    /// Decode requests resampled on this rank.
    pub(crate) decode_requests: u32,
    /// Target rows this rank scheduled (the context-KV rows).
    pub(crate) context_tokens: u32,
    /// Requests the draft graph runs (padded).
    pub(crate) requests: u32,
    pub(crate) layer: LayerInput,
    pub(crate) plumbing: PlumbingShape,
    pub(crate) dflash: DflashShape,
}

/// Split one DP speculative step (one group per rank) into the target's DP
/// step, each rank's sample/draft shapes, and the draft layers' DP batch.
pub(crate) fn normalize_dp_dspark_input(
    graphs: &DeepseekV41CudaGraphs,
    deepinfer_graphs: Option<&(Vec<u32>, Vec<u32>)>,
    input: &SpeculativeArchInput,
    draft_tokens: u32,
    max_model_len: u32,
    replay: Option<&BoundedReplay>,
) -> std::result::Result<(DpStep, Vec<RankDraft>, DpLayerInput), String> {
    if input.draft_tokens != draft_tokens {
        return Err(format!(
            "input draft_tokens {} must match model draft_tokens {draft_tokens}",
            input.draft_tokens
        ));
    }
    if input.groups.len() != DP_SIZE as usize {
        return Err(format!(
            "DP{DP_SIZE} attention takes one group per rank, got {}",
            input.groups.len()
        ));
    }
    let verify_width = draft_tokens + 1;
    let mut steps = Vec::with_capacity(input.groups.len());
    let mut logits_rows = Vec::with_capacity(input.groups.len());
    for (rank, group) in input.groups.iter().enumerate() {
        let prefill = prefill_pairs(&group.prefill_chunk_pairs, max_model_len)
            .map_err(|reason| format!("rank {rank}: {reason}"))?;
        let mut decode = Vec::with_capacity(group.decode_requests.len());
        for (index, request) in group.decode_requests.iter().enumerate() {
            request
                .check_verify_row(draft_tokens, max_model_len)
                .map_err(|reason| format!("rank {rank} decode request {index}: {reason}"))?;
            decode.push((request.query_len, request.kv_len));
        }
        let prefill_tokens: u32 = prefill.iter().map(|&(q, _)| q).sum();
        let decode_tokens: u32 = decode.iter().map(|&(q, _)| q).sum();
        if group.prefill_tokens != prefill_tokens
            || group.decode_tokens != decode_tokens
            || group.batch_tokens != prefill_tokens + decode_tokens
        {
            return Err(format!("rank {rank} token accounting is inconsistent"));
        }
        logits_rows.push(prefill.len() as u32 + decode_tokens);
        steps.push(DeepseekV41Step { prefill, decode });
    }
    let mut target = normalize_dp_steps(graphs, &steps, verify_width, logits_rows.clone(), replay);
    if let Some((target_sizes, _)) = deepinfer_graphs {
        deepinfer_target_graph(&mut target, &steps, verify_width, target_sizes);
    }

    // Every scheduled request drafts a block; an idle rank runs the dummy's
    // one request (a one-token context). vLLM ranks agree on the draft
    // graph; each DeepInfer rank replays the DFlash graph of its own count.
    let live: Vec<u32> = steps.iter().map(|s| s.request_count().max(1)).collect();
    let busiest = live.iter().copied().max().unwrap_or(1);
    let graph = graphs.full_decode_requests(busiest, verify_width);
    let draft_requests: Vec<(u32, bool)> = live
        .iter()
        .map(|&live| match deepinfer_graphs {
            Some((_, draft_sizes)) => match graph_for(draft_sizes, live) {
                Some(padded) => (padded, true),
                None => (live, false),
            },
            None => (graph.unwrap_or(live), graph.is_some()),
        })
        .collect();
    let ranks: Vec<RankDraft> = steps
        .iter()
        .zip(&live)
        .zip(&logits_rows)
        .zip(&target.full.ranks)
        .zip(&draft_requests)
        .map(
            |((((step, &live), &logits), target_rank), &(requests, in_graph))| {
                let rows = requests * draft_tokens;
                let contexts: Vec<u32> = if step.request_count() == 0 {
                    vec![1]
                } else {
                    step.prefill
                        .iter()
                        .map(|&(_, context)| context)
                        .chain(step.decode.iter().map(|&(_, kv)| kv))
                        .collect()
                };
                // Each draft row attends its request's window plus the block before it.
                let decode_kv_lens = contexts
                    .iter()
                    .flat_map(|&context| {
                        (0..draft_tokens).map(move |offset| {
                            context
                                .saturating_add(offset)
                                .min(max_model_len.saturating_sub(1))
                        })
                    })
                    .collect();
                let plumbing = PlumbingShape {
                    padded_tokens: target_rank.rows,
                    requests: step.request_count(),
                    contexts: step
                        .prefill
                        .iter()
                        .map(|&(_, context)| context)
                        .chain(step.decode.iter().map(|&(_, kv)| kv))
                        .collect(),
                    logits_rows: logits,
                    draft_requests: requests,
                    draft_rows: rows,
                };
                let dflash = DflashShape {
                    target_rows: target_rank.rows,
                    requests: step.request_count(),
                    logits_rows: logits,
                    draft_requests: requests,
                    draft_rows: rows,
                };
                RankDraft {
                    dflash,
                    plumbing,
                    logits_rows: logits,
                    decode_requests: step.decode.len() as u32,
                    context_tokens: if step.request_count() == 0 {
                        1
                    } else {
                        step.prefill
                            .iter()
                            .chain(&step.decode)
                            .map(|&(q, _)| q)
                            .sum()
                    },
                    requests,
                    layer: LayerInput {
                        rows,
                        // `_prepare_dflash_inputs_kernel` marks each request's query
                        // rows non-padding, the idle rank's dummy request included
                        // (its draft is no `make_dummy` batch); graph slots past
                        // them are padding.
                        scheduled_rows: live * draft_tokens,
                        attention: DeepseekV41AttentionTpWorkletInput {
                            num_tokens: rows,
                            prefill_query_context_pairs: Vec::new(),
                            decode_kv_lens,
                            aux_stream_live: in_graph,
                            full_graph: in_graph,
                            // Draft layers have no `mhc_stream` (`dspark.py:128-138`).
                            mhc_overlap: false,
                            write_kv_only: false,
                            kv_written: false,
                        },
                    },
                }
            },
        )
        .collect();
    let draft = DpLayerInput::new(ranks.iter().map(|rank| rank.layer.clone()).collect());
    Ok((target, ranks, draft))
}

/// DeepInfer's main graph (`CudaGraphRunner.select`): a decode-only rank
/// replays the smallest captured row size that holds its rows, independently
/// of the other ranks; past the largest graph, or in a prompt step, it runs
/// eager. YoCo truncation is prompt-only, so a decode step has no replay batch.
pub(crate) fn deepinfer_target_graph(
    target: &mut DpStep,
    steps: &[DeepseekV41Step],
    verify_width: u32,
    sizes: &[u32],
) {
    if steps.iter().any(|step| !step.prefill.is_empty()) {
        return;
    }
    let dummy = vec![(verify_width, verify_width + 1)];
    let ranks: Vec<(u32, Option<u32>, &[(u32, u32)], bool)> = steps
        .iter()
        .map(|step| {
            let idle = step.decode.is_empty();
            let decode: &[(u32, u32)] = if idle { &dummy } else { &step.decode };
            let tokens: u32 = decode.iter().map(|&(q, _)| q).sum();
            (tokens, graph_for(sizes, tokens), decode, idle)
        })
        .collect();
    let all_graphed = ranks.iter().all(|&(_, rows, _, _)| rows.is_some());
    target.mode = if all_graphed {
        GraphMode::Full
    } else {
        GraphMode::Eager
    };
    target.full = DpLayerInput::new(
        ranks
            .iter()
            .map(|&(tokens, rows, decode, idle)| {
                let mode = if rows.is_some() {
                    GraphMode::Full
                } else {
                    GraphMode::Eager
                };
                let mut layer = layer_input(mode, rows.unwrap_or(tokens), Vec::new(), decode);
                if idle {
                    layer.scheduled_rows = 0;
                }
                layer
            })
            .collect(),
    );
    target.replay = None;
    target.deferred = false;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch_selector::config::ModelSpec;
    use crate::contract::{SpeculativeArchGroupInput, SpeculativeDecodeInput};
    use crate::unison::model::deepseek_v41::config::{
        kv_cache_layout, vllm_default_cudagraph_capture_sizes, DeepseekV41ModelCfg, MAX_NUM_SEQS,
    };
    use std::path::Path;

    #[test]
    fn graph_sizes_follow_deepinfer() {
        // build_graph_batch_sizes(384, 32) and (64, 8).
        let target = graph_sizes(384, 32);
        assert_eq!(&target[..6], &[1, 2, 4, 8, 16, 32]);
        assert_eq!(target.last(), Some(&384));
        assert_eq!(graph_for(&target, 380), Some(384));
        assert_eq!(graph_for(&target, 33), Some(64));
        assert_eq!(graph_for(&target, 385), None);
        let draft = graph_sizes(64, 8);
        assert_eq!(draft, vec![1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]);
        // interval past max collapses to the max.
        assert_eq!(graph_sizes(6, 8), vec![1, 2, 4, 6]);
    }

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

    /// The DP4 DSpark capture's per-rank pool: 493,892 blocks of the TP1
    /// stride logged 270.92x at 131,072 tokens (35,510,374 tokens).
    #[test]
    fn kv_cache_layout_reproduces_the_dp4_dspark_pool() {
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        let dspark = DsparkCfg::from_json(Path::new(CONFIG)).unwrap();
        let layout = kv_cache_layout(&model_cfg(), 1, dspark.num_draft_layers);
        let block = layout.engine.fixed_device_bytes;
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * 2048),
            ..Default::default()
        };
        let accounting = KvAccounting::resolve(&layout, options, 493_892 * block).unwrap();
        let concurrency = accounting.concurrency_at(131_072);
        assert!(
            (concurrency / 270.92 - 1.0).abs() < 0.005,
            "{concurrency} vs 270.92"
        );
    }

    fn group(decode: &[(u32, u32)]) -> SpeculativeArchGroupInput {
        let decode_tokens = decode.iter().map(|&(_, q)| q).sum();
        SpeculativeArchGroupInput {
            batch_tokens: decode_tokens,
            prefill_tokens: 0,
            decode_tokens,
            prefill_chunk_pairs: Vec::new(),
            decode_requests: decode
                .iter()
                .map(|&(kv_len, query_len)| SpeculativeDecodeInput {
                    kv_len,
                    query_len,
                    committed_rows: query_len,
                })
                .collect(),
            total_kv_len: 0,
        }
    }

    #[test]
    fn ranks_pad_the_draft_to_the_busiest_rank_and_idle_ranks_run_the_dummy() {
        let input = SpeculativeArchInput {
            draft_tokens: 5,
            groups: vec![
                group(&[(1000, 6); 5]),
                group(&[(2000, 6)]),
                group(&[]),
                group(&[(3000, 6); 2]),
            ],
            tokens_per_source_rank: Vec::new(),
            dsa_cp: Vec::new(),
        };
        let (target, ranks, draft) = normalize_dp_dspark_input(
            &DeepseekV41CudaGraphs::new(
                &vllm_default_cudagraph_capture_sizes(2048),
                MAX_NUM_SEQS,
                &[6],
            ),
            None,
            &input,
            5,
            131_072,
            None,
        )
        .unwrap();
        // The target: the idle rank's dummy is one verify-width request, so
        // the step stays a FULL graph at the busiest rank's six requests.
        assert_eq!(target.mode, GraphMode::Full);
        assert!(target.full.ranks.iter().all(|rank| rank.rows == 36));
        // The draft: every rank at the six-request graph, 30 rows.
        assert!(ranks
            .iter()
            .all(|rank| rank.requests == 6 && rank.layer.rows == 30));
        assert_eq!(draft.exchange.collective_tokens, vec![30; 4]);
        assert_eq!(
            ranks
                .iter()
                .map(|rank| rank.logits_rows)
                .collect::<Vec<_>>(),
            vec![30, 6, 0, 12]
        );
        assert_eq!(ranks[2].layer.attention.decode_kv_lens.len(), 5);
    }
}
