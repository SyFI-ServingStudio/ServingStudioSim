//! Which kernels run in each kind of step, without `profile.db`.

use kernel::expert_demand::ExpertDemand;
use kernel::{BuildError, PerfApiBridge};
use contract::{IterwiseUnifiedModel, SpeculativeUnifiedModel};
use contract::ArchGroupInput;
use model_testing::test_support::{assert_refuses_bad_steps, call_inputs, call_ran, config_file, group, iteration, tree_from, Evaluated};
use serde_json::json;

use super::{build, LoopedDataParallel, UnisonLoopedDpModel};
use crate::dflash2::Dflash2Deployment;
use crate::loop_config::LoopedModelCfg;
use crate::tests::{speculative_group, speculative_iteration};

const RANKS: u16 = 8;

fn model() -> UnisonLoopedDpModel {
    model_with(None)
}

fn model_with(dflash2: Option<&Dflash2Deployment>) -> UnisonLoopedDpModel {
    deployed(&parallel(), dflash2).unwrap()
}

fn parallel() -> LoopedDataParallel {
    LoopedDataParallel {
        ep_size: RANKS,
        max_model_len: 131_072,
        gpu_name: "NVIDIA B200".to_string(),
        cudagraph_capture_sizes: [1, 2, 4].into_iter().chain((8..256).step_by(8)).chain((256..=2048).step_by(16)).collect(),
    }
}

fn deployed(parallel: &LoopedDataParallel, dflash2: Option<&Dflash2Deployment>) -> Result<UnisonLoopedDpModel, BuildError> {
    let looped = LoopedModelCfg::from_json(&config_file("glm54_nvfp4.json")).unwrap();
    build("glm54".to_string(), &looped, parallel, &ExpertDemand::uniform(256), dflash2, &PerfApiBridge::structure_only().answering_misses())
}

fn evaluate(model: &UnisonLoopedDpModel, groups: &[ArchGroupInput]) -> Evaluated {
    Evaluated::iterwise(model, tree_from(IterwiseUnifiedModel::cost_log_manifest(model)), &iteration(RANKS, groups))
}

/// Catches a decode step that attends to the two banks of keys in two launches, or a mixed step that does it in one.
#[test]
fn only_a_rank_with_prefill_attends_to_the_banks_in_turn() {
    let model = model();
    let decode = evaluate(&model, &[group(&[], &[9_000, 9_001, 9_002])]);
    assert!(call_ran(&decode, "attention.sparse_decode_two_banks"));
    for call in ["attention.merge_banks", "attention.sparse_decode_window", "attention.index_remap", "attention.join_requests"] {
        assert!(!call_ran(&decode, call), "{call}");
    }
    let mixed = evaluate(&model, &[group(&[(63_457, 2_047)], &[32_363])]);
    assert!(!call_ran(&mixed, "attention.sparse_decode_two_banks"));
    for call in ["attention.merge_banks", "attention.sparse_decode_window", "attention.sparse_prefill_window", "attention.index_remap_window", "attention.join_requests"] {
        assert!(call_ran(&mixed, call), "{call}");
    }
    let prefill = evaluate(&model, &[group(&[(16_384, 2_048)], &[])]);
    assert!(call_ran(&prefill, "attention.merge_banks") && !call_ran(&prefill, "attention.join_requests"));
}

/// Catches v_up's quantization in the wrong launch: fused only when the whole step replays a graph of more than two rows.
#[test]
fn v_up_quantizes_only_in_a_whole_graph_of_three_or_more_rows() {
    let model = model();
    for (rows, fused) in [(1, false), (2, false), (3, true), (64, true)] {
        let step = evaluate(&model, &[group(&[], &vec![9_000; rows])]);
        assert_eq!((call_ran(&step, "attention.v_up_quant"), call_ran(&step, "attention.v_up")), (fused, !fused), "{rows} rows");
    }
    let mixed = evaluate(&model, &[group(&[(0, 2_040)], &[9_000; 8])]);
    assert!(call_ran(&mixed, "attention.v_up") && call_ran(&mixed, "attention.o_proj_input_quant") && !call_ran(&mixed, "attention.v_up_quant"));
}

/// Catches the fused score and top-k running below its 65,536 keys, or the dense pair running beside it.
#[test]
fn long_contexts_score_and_select_in_one_launch() {
    let model = model();
    for (context, fused) in [(65_504, false), (65_536, true)] {
        let step = evaluate(&model, &[group(&[(context - 2_048, 2_048)], &[])]);
        assert_eq!((call_ran(&step, "indexer.prefill_logits_topk"), call_ran(&step, "indexer.prefill_topk")), (fused, !fused), "{context} keys");
    }
}

/// Catches the window of a later cycle growing with the context: a chunk reads at most itself and the 127 tokens before it.
#[test]
fn the_window_bank_reads_only_the_last_tokens() {
    let step = evaluate(&model(), &[group(&[(16_384, 2_048)], &[])]);
    assert_eq!(call_inputs(&step, "attention.sparse_prefill_window", "query_context_pairs")[0], json!([[2_048, 2_175]]));
    assert_eq!(call_inputs(&step, "attention.sparse_prefill", "query_context_pairs")[0], json!([[2_048, 18_432]]));
}

/// Catches the later cycle's cache counted with the context, or with index keys of its own.
#[test]
fn a_repeated_layer_keeps_a_window_of_latent_and_no_index_keys() {
    let layout = IterwiseUnifiedModel::kv_cache_layout(&model());
    let bytes: Vec<u64> = [1_000, 2_000].iter().map(|&context| layout.pool_parts().map(|part| part.one_copy_bytes_at(context)).sum()).collect();
    assert_eq!(bytes[1] - bytes[0], 1_000 * (78 * 352 + 21 * 132));
    assert_eq!(bytes[0], 1_000 * (78 * 352 + 21 * 132) + 128 * 28 * 352);
}

/// Catches graph sizes out of order, which would pad a step to the wrong size, and groups the expert exchange cannot run.
#[test]
fn bad_deployments_are_refused() {
    for ep_size in [0, 3] {
        assert!(deployed(&LoopedDataParallel { ep_size, ..parallel() }, None).is_err());
    }
    for cudagraph_capture_sizes in [vec![8, 4], vec![0, 8], vec![8, 8]] {
        assert!(deployed(&LoopedDataParallel { cudagraph_capture_sizes, ..parallel() }, None).is_err());
    }
    // One request's 8 verify rows would replay the graph of 9.
    let draft = Dflash2Deployment { draft_tokens: 7, sliding_window: 2_048, chain: Default::default() };
    let odd_graph = LoopedDataParallel { cudagraph_capture_sizes: vec![1, 2, 4, 9, 16], ..parallel() };
    assert!(deployed(&odd_graph, Some(&draft)).is_err());
    assert!(deployed(&odd_graph, None).is_ok());
    // No verify step replays the graph of 9 after one of 8.
    let unused_graph = LoopedDataParallel { cudagraph_capture_sizes: vec![1, 2, 4, 8, 9, 16], ..parallel() };
    assert!(deployed(&unused_graph, Some(&draft)).is_ok());
}

#[test]
fn bad_steps_are_refused() {
    assert_refuses_bad_steps(&model(), 131_072);
}

/// Catches a verify step priced at one row per request, in the target or in the draft.
#[test]
fn a_verify_step_runs_eight_rows_per_request_and_then_drafts() {
    let model = model_with(Some(&Dflash2Deployment { draft_tokens: 7, sliding_window: 2_048, chain: Default::default() }));
    let batch = speculative_iteration(7, vec![speculative_group(&[], &[(9_000, 8), (9_100, 8)]); usize::from(RANKS)]);
    let tree = tree_from(SpeculativeUnifiedModel::cost_log_manifest(&model));
    let step = Evaluated::new(tree, |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(&batch, slots, scratch, inputs));
    let decode = |field: &str| call_inputs(&step, "attention.sparse_decode_two_banks", field)[0].clone();
    assert_eq!((decode("context_lens"), decode("decode_next_n")), (json!([9_000, 9_100]), json!(8)));
    assert_eq!(call_inputs(&step, "attention.v_up_quant", "m")[0], json!(16));
    assert!(call_ran(&step, "draft_tap.sum") && call_ran(&step, "dflash2.attention"));
    assert!(SpeculativeUnifiedModel::check_input(&model, &speculative_iteration(5, vec![speculative_group(&[], &[]); usize::from(RANKS)])).is_err());
}
