//! What the stages of a pipeline refuse. The bytes between stages are in [`hop_tests`](super::hop_tests), the numbers in
//! `tests/golden/arch/deployments/deepseek_v41_vllm_pp`.

use super::pipeline::Pipeline;
use crate::unison::config_constants::ConfigConstants;
use crate::model::test_support::missing_profile_rows;
use super::tests::{corpus_demand, deepinfer_engine, deferred_groups, group, groups, input, median_us, model_cfg, uniform_demand, DSPARK_CAPTURE, GPU};
use crate::contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::model::deepseek_v41::engram_fetch::EngramFetch;
use crate::model::deepseek_v41::data_parallel::DeepInferEngine;
use crate::model::deepseek_v41::stages::{CutHandoff, DeepseekV41VllmPpParallel};
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::PerfApiBridge;
use crate::model::deepseek_v41::config as deepseek_v41_config;

struct Case {
    name: String,
    parallel: DeepseekV41VllmPpParallel,
    fetch: EngramFetch,
}

fn contiguous(partition: &[u32]) -> DeepseekV41VllmPpParallel {
    DeepseekV41VllmPpParallel {
        pp_size: partition.len() as u16,
        layer_partition: partition.to_vec(),
        gpu_name: GPU.into(),
        max_model_len: 1_048_576,
        decoder_swa_bounded_replay: true,
        max_num_batched_tokens: 8192,
        cudagraph_capture_sizes: deepseek_v41_config::vllm_default_cudagraph_capture_sizes(2048),
        stage_layers: Vec::new(),
        cut_handoff: CutHandoff::V1,
        deepinfer: None,
    }
}

/// GPU0 has layers 0–9 and 20–back, GPU1 has 10–19 and back–39.
fn folded(back: u32, cut_handoff: CutHandoff) -> DeepseekV41VllmPpParallel {
    DeepseekV41VllmPpParallel { stage_layers: vec![vec![(0, 10), (20, back)], vec![(10, 20), (back, 40)]], cut_handoff, ..contiguous(&[20, 20]) }
}

/// profile.db has all experts on one GPU only for the DSpark corpus; DeepInfer's mega MoE only on the 16384-per-step grid.
fn engine() -> DeepInferEngine {
    DeepInferEngine { num_redundant_experts: 0, max_num_seqs: 256, ..deepinfer_engine(Some(140), false, false) }
}

fn cases() -> Vec<Case> {
    let case = |name: &str, parallel| Case { name: name.into(), parallel, fetch: EngramFetch::Uva };
    let mut cases = vec![
        case("pp4_8_6_6_20", contiguous(&[8, 6, 6, 20])),
        case("pp6_1_1_6_6_6_20", contiguous(&[1, 1, 6, 6, 6, 20])),
        case("pp8_1_2_4_3_4_3_7_16", contiguous(&[1, 2, 4, 3, 4, 3, 7, 16])),
        case("pp4_no_replay", DeepseekV41VllmPpParallel { decoder_swa_bounded_replay: false, ..contiguous(&[5, 7, 6, 22]) }),
        Case { name: "pp2_deepinfer".into(), parallel: DeepseekV41VllmPpParallel { deepinfer: Some(engine()), max_num_batched_tokens: 16_384, ..contiguous(&[20, 20]) }, fetch: EngramFetch::Off },
        Case { name: "fold30_v3_deepinfer".into(), parallel: DeepseekV41VllmPpParallel { deepinfer: Some(engine()), max_num_batched_tokens: 16_384, ..folded(30, CutHandoff::V3) }, fetch: EngramFetch::Off },
        Case { name: "fold30_v3_no_engram".into(), parallel: folded(30, CutHandoff::V3), fetch: EngramFetch::None },
    ];
    for (suffix, handoff) in [("v1", CutHandoff::V1), ("v2", CutHandoff::V2), ("v3", CutHandoff::V3)] {
        cases.push(case(&format!("pp2_20_20_{suffix}"), DeepseekV41VllmPpParallel { cut_handoff: handoff, ..contiguous(&[20, 20]) }));
        cases.push(case(&format!("fold30_{suffix}"), folded(30, handoff)));
    }
    // No captured graphs: every step is eager.
    for (name, parallel) in [("pp4_8_6_6_20_eager", contiguous(&[8, 6, 6, 20])), ("fold30_v2_eager", folded(30, CutHandoff::V2))] {
        cases.push(case(name, DeepseekV41VllmPpParallel { cudagraph_capture_sizes: Vec::new(), ..parallel }));
    }
    cases.push(Case { name: "pp2_deepinfer_eager".into(), parallel: DeepseekV41VllmPpParallel { deepinfer: Some(engine()), max_num_batched_tokens: 16_384, cudagraph_capture_sizes: Vec::new(), ..contiguous(&[20, 20]) }, fetch: EngramFetch::Off });
    cases
}

fn build_model(case: &Case, demand: &ExpertDemand, bridge: &PerfApiBridge) -> Pipeline {
    Pipeline::build("v41", &model_cfg(), &case.parallel, demand, &ConfigConstants::default(), case.fetch, bridge).unwrap()
}

fn batches(case: &Case) -> Vec<(String, UnifiedArchInput)> {
    let is_folded = !case.parallel.stage_layers.is_empty();
    // In a folded split, prefill needs a back pass.
    let mut batches: Vec<_> = groups().into_iter().filter(|(_, group)| !is_folded || group.prefill_chunk_pairs.is_empty())
        .map(|(name, group)| (name.to_string(), input(vec![group], None))).collect();
    // Over the step budget and over the largest capture: runs eagerly.
    let eager = || group(&[(100, case.parallel.max_num_batched_tokens + 100)], &[5000, 6000]);
    if is_folded {
        batches.push(("deferred_eager".into(), input(vec![eager()], Some(vec![vec![(300, 128)]]))));
    } else {
        batches.push(("eager_above_budget".into(), input(vec![eager()], None)));
    }
    if case.parallel.decoder_swa_bounded_replay {
        batches.extend(deferred_groups().into_iter().map(|(name, group, stash)| (name.to_string(), input(vec![group], Some(vec![stash])))));
        // Earlier window records to send: less than a window, more than a window, and a request shorter than the window.
        batches.push(("deferred_window_records".into(), input(vec![group(&[(4096, 150), (77, 1000), (31, 40)], &[501, 502])], Some(vec![vec![(300, 128)]]))));
    }
    batches
}

/// A folded split runs a prefill's front in one step and its back in a later one, so it refuses a prefill without a back pass.
#[test]
fn every_stage_refuses_what_the_pipeline_does_not_run() {
    let (bridge, demand) = (PerfApiBridge::structure_only(), uniform_demand());
    for case in cases() {
        let model = build_model(&case, &demand, &bridge);
        let is_folded = !case.parallel.stage_layers.is_empty();
        for stage in model.stages() {
            for (name, batch) in batches(&case) {
                assert_eq!(stage.check_input(&batch), Ok(()), "{} {name}", case.name);
            }
            let check = |prefills: &[(u32, u32)]| stage.check_input(&input(vec![group(prefills, &[])], None));
            assert!(check(&[(7, 0)]).is_err(), "{}", case.name);
            assert_eq!(check(&[(0, 10)]).is_err(), is_folded, "{}", case.name);
            assert_eq!(check(&[]), Ok(()), "{}", case.name);
        }
    }
}

#[test]
#[ignore = "needs profile.db, Python perf_api and the corpus in the local HF cache"]
fn v41_pipeline_missing_profile_rows() {
    let demand = corpus_demand(DSPARK_CAPTURE, 1);
    for case in cases() {
        println!("{}: missing rows {:?}", case.name, missing_profile_rows(|bridge| drop(build_model(&case, &demand, bridge))));
    }
}

/// Median time of one evaluation of the whole pipeline (release).
#[test]
#[ignore = "timing; needs profile.db, Python perf_api and the corpus in the local HF cache, and --release"]
fn v41_pipeline_eval_time() {
    let bridge = PerfApiBridge::new().unwrap();
    let demand = corpus_demand(DSPARK_CAPTURE, 1);
    for case in cases().into_iter().filter(|case| ["pp4_8_6_6_20", "fold30_v3"].contains(&case.name.as_str())) {
        let model = build_model(&case, &demand, &bridge);
        for (name, batch) in batches(&case).into_iter().filter(|(name, _)| ["decode_33_long", "prefill_2048", "deferred_flush"].contains(&name.as_str())) {
            let (mut slots, mut scratch) = (Vec::new(), Vec::new());
            let eval_us = median_us(|| { std::hint::black_box(model.eval_iter(&batch, &mut slots, &mut scratch)); });
            println!("{} {name}: slots {}  median {eval_us:.2} us", case.name, model.cost_log_manifest().slots.len());
        }
    }
}
