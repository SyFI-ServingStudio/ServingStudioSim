//! Which decode top-k kernel an iteration takes, and where its shared experts run.

use super::batch::{cooperative_topk, graph_topk, persistent_topk, shared_experts_on_aux_stream, BatchRules, ATTENTION_GROUPS, EXPERT_RANKS};
use super::config::{KimiDsparkCfg, KimiK31ModelCfg, KimiK31Parallel};
use common::Fabric;
use contract::{SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput};
use language::batch::{BatchStep, RowCountSource};
use model_testing::test_support::config_file;

/// TP16 on GB200, with DSpark drafting 7 tokens.
fn rules() -> BatchRules {
    let model = KimiK31ModelCfg::from_json(&config_file("kimi_k31_pro_nvfp4.json")).unwrap();
    let draft = KimiDsparkCfg::from_json(&config_file("kimi_k31_pro_dspark.json")).unwrap();
    BatchRules::new(&model, &draft, &KimiK31Parallel {
        tp_size: 16,
        dp_size: 1,
        gpu_name: "NVIDIA GB200".into(),
        ep_fabric: Fabric::Nvlink,
        max_model_len: 131_072,
        cudagraph_capture_sizes: vec![8, 16, 32, 64, 80, 128, 256, 512, 1024],
        draft_tokens: 7,
        shard_q_min_tokens: 1024,
        backends: Default::default(),
    })
}

fn step(prefills: Vec<(u32, u32)>, requests: u32) -> SpeculativeArchInput {
    let (prefill_tokens, decode_tokens) = (prefills.iter().map(|chunk| chunk.1).sum::<u32>(), 8 * requests);
    let request = SpeculativeDecodeInput { kv_len: 3000, query_len: 8, committed_rows: 1 };
    let group = SpeculativeArchGroupInput {
        batch_tokens: prefill_tokens + decode_tokens,
        prefill_tokens,
        decode_tokens,
        total_kv_len: prefills.iter().map(|chunk| chunk.0 + chunk.1).sum::<u32>() + 3000 * requests,
        prefill_chunk_pairs: prefills,
        decode_requests: vec![request; requests as usize],
    };
    SpeculativeArchInput { draft_tokens: 7, tokens_per_source_rank: vec![group.batch_tokens], groups: vec![group], drafts_unused: false, dsa_cp: Vec::new() }
}

/// vLLM's decode top-k: cooperative up to 64 rows, then the graph's own in a FULL graph, else the persistent one.
#[test]
fn decode_topk_kernel_follows_rows_and_graph() {
    let rules = &rules();
    let uncaptured = BatchRules { capture_sizes: Vec::new(), ..*rules };
    // (cooperative, persistent, graph), and whether the step replays a FULL graph.
    let route = |rules: &BatchRules, step: SpeculativeArchInput| {
        let batch = rules.iteration_batch(&step).unwrap();
        let attention = &batch.step(BatchStep::Named(ATTENTION_GROUPS)).rank_batches[0];
        let kernels = [cooperative_topk(), persistent_topk(), graph_topk()].map(|kernel| kernel.is_met(attention));
        (kernels, batch.replays_full_graph)
    };
    let (cooperative, persistent, graph) = ([true, false, false], [false, true, false], [false, false, true]);
    // 8 requests x 8 verify rows is the cooperative ceiling, in a graph or not.
    for requests in [1, 8] {
        assert_eq!(route(rules, step(vec![], requests)), (cooperative, true), "{requests} requests");
        assert_eq!(route(&uncaptured, step(vec![], requests)), (cooperative, false), "{requests} requests, no graph");
    }
    for requests in [9, 32] {
        assert_eq!(route(rules, step(vec![], requests)), (graph, true), "{requests} requests");
    }
    assert_eq!(route(&uncaptured, step(vec![], 9)), (persistent, false));
    assert_eq!(route(rules, step(vec![(0, 200)], 9)), (persistent, false));
    assert_eq!(route(rules, step(vec![(0, 200)], 0)), ([false; 3], false));
}

/// The shared experts run beside the routed ones up to 256 padded rows per GPU.
#[test]
fn shared_experts_leave_the_aux_stream_past_256_rows() {
    let rules = rules();
    let on_aux_stream = |rows| shared_experts_on_aux_stream().is_met(&rules.iteration_batch(&step(vec![(0, rows)], 0)).unwrap());
    assert_eq!([1, 256, 257].map(on_aux_stream), [true, true, false]);
}

/// Two groups in one 16-row graph, 9 + 0 real rows: the exchange moves the graph's rows, and only the real ones go to experts.
#[test]
fn expert_rows_leave_out_padding_and_the_idle_group() {
    let rules = BatchRules { tp_size: 8, dp_size: 2, ..rules() };
    let (mut input, idle) = (step(vec![(0, 9)], 0), step(vec![], 0));
    input.groups.extend(idle.groups);
    input.tokens_per_source_rank.extend(idle.tokens_per_source_rank);
    let batch = rules.iteration_batch(&input).unwrap();
    let experts = batch.step(BatchStep::Named(EXPERT_RANKS));
    assert_eq!(experts.resolve_row_count(RowCountSource::Tokens), 9);
    assert_eq!(experts.resolve_row_count(RowCountSource::GatheredTokens), 32);
}
