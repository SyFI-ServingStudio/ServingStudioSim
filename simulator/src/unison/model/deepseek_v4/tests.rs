//! Compares the model with its goldens; the method is in [`arch_comparison`](crate::unison::model::arch_comparison).

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

use super::model::{DeepseekV4Model, Deployment};
use crate::arch_selector::config::ModelSpec;
use crate::contract::{ArchGroupInput, IterwiseUnifiedModel, UnifiedArchInput};
use crate::arch::deepseek_v4_vllm as arch;
use crate::unison::model::deepseek_v4::config::{DeepseekV4ModelCfg, DeepseekV4VllmParallel};
use crate::arch::deepseek_v4_vllm::DeepseekV4VllmModel;
use crate::timing::routing::RoutingDistribution;
use crate::timing::PerfApiBridge;
use crate::unison::batch::IterationBatch;
use crate::unison::compile::CompiledProgram;
use crate::unison::model::arch_comparison::{accepted, exact_totals, iterwise_answers, slot_keys, tree_from, Evaluated};
use crate::unison::model::golden::Golden;
use crate::unison::trace::mixed_durations;

fn model_cfg() -> DeepseekV4ModelCfg {
    let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/deepseek_v4_flash_0731.json");
    let spec = ModelSpec { model_config: config.to_str().unwrap().into(), num_layers: None, sim_num_layers: None, fp8: true, unison: false };
    DeepseekV4ModelCfg::from_json(&config, &spec).unwrap()
}

/// The two public presets (overlapped and serial streams, no limit on tokens per step) and the two public_sim presets (8192 per step).
fn cases() -> Vec<(&'static str, DeepseekV4VllmParallel)> {
    let parallel = |serialize_streams, max_num_batched_tokens| DeepseekV4VllmParallel { ep_size: 4, nvl_num_gpu: 4, gpu_name: "NVIDIA H200".into(), serialize_streams, max_num_batched_tokens };
    vec![
        ("streams", parallel(false, 1_048_576)),
        ("serial_streams", parallel(true, 1_048_576)),
        ("streams_step8192", parallel(false, 8192)),
        ("serial_streams_step8192", parallel(true, 8192)),
    ]
}

fn build_both(parallel: &DeepseekV4VllmParallel, routing: &RoutingDistribution, bridge: &PerfApiBridge) -> (DeepseekV4VllmModel, DeepseekV4Model) {
    let model = model_cfg();
    let configs = arch::build_configs(&model, parallel, routing).unwrap();
    let before = arch::build("v4".into(), arch::resolve_configs(&configs), bridge).unwrap();
    (before, DeepseekV4Model::build("v4", Deployment::new(&model, parallel, routing).unwrap(), bridge).unwrap())
}

fn group(prefill: &[(u32, u32)], decode: &[u32]) -> ArchGroupInput {
    let prefill_tokens: u32 = prefill.iter().map(|&(_, append)| append).sum();
    ArchGroupInput {
        prefill_chunk_pairs: prefill.to_vec(),
        decode_kv_lens: decode.to_vec(),
        prefill_tokens,
        decode_tokens: decode.len() as u32,
        batch_tokens: prefill_tokens + decode.len() as u32,
        ..Default::default()
    }
}

fn input(groups: Vec<ArchGroupInput>) -> UnifiedArchInput {
    UnifiedArchInput { tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, ..Default::default() }
}

fn contexts(count: u32, first: u32) -> Vec<u32> {
    (0..count).map(|index| first + 397 * index % 40_000).collect()
}

fn batches() -> Vec<(&'static str, UnifiedArchInput)> {
    let same = |group: ArchGroupInput| input(vec![group; 4]);
    let idle = || group(&[], &[]);
    vec![
        ("decode_1", same(group(&[], &contexts(1, 900)))),
        ("decode_inside_window", same(group(&[], &[0, 2, 3, 126, 127, 128]))),
        ("decode_64", same(group(&[], &contexts(64, 1200)))),
        ("prefill_1", same(group(&[(0, 1)], &[]))),
        ("prefill_128", same(group(&[(0, 128)], &[]))),
        ("prefill_2048", same(group(&[(8192, 2048)], &[]))),
        ("prefill_many", same(group(&[(0, 300), (8192, 900), (512, 77), (60_000, 501), (3, 130)], &[]))),
        ("short_append_mixed", same(group(&[(4000, 1), (9000, 3)], &contexts(4, 1500)))),
        ("mixed", same(group(&[(1024, 1024)], &contexts(24, 7001)))),
        ("uneven_decode", input(vec![group(&[], &contexts(3, 2500)), group(&[], &contexts(30, 9000)), group(&[], &contexts(12, 700)), idle()])),
        ("prefill_beside_decode", input(vec![group(&[], &contexts(16, 5000)), idle(), group(&[(2048, 1500)], &[]), group(&[(0, 90)], &contexts(3, 800))])),
        ("busiest_rank_tied", input(vec![group(&[(0, 8)], &[]), group(&[], &contexts(8, 800)), idle(), idle()])),
        ("idle", same(idle())),
    ]
}

fn evaluate(model: &dyn IterwiseUnifiedModel, input: &UnifiedArchInput) -> Evaluated {
    Evaluated::iterwise(model, tree_from(model.cost_log_manifest()), input)
}

/// The launches an op reports agree with its evaluation: exactly the slots with time launch, a single launch has the recorded Input,
/// and with a bridge the launches priced one by one add up to the evaluated time. Elementwise calls past the profiled grid are
/// extrapolated by bandwidth in the evaluation, so their per-launch prices are not compared.
fn check_launches(context: &str, compiled: &CompiledProgram, batch: &IterationBatch, evaluated: &Evaluated, bridge: Option<&PerfApiBridge>) {
    const ELEMENTWISE_GRID_EDGE: u64 = 65_536;
    let launches = compiled.slot_launches(batch);
    let summed = bridge.map(|bridge| mixed_durations(compiled, batch, bridge, |_| 0.0));
    for (index, slot) in compiled.tree().slots.iter().enumerate() {
        let time = evaluated.slots[index].m.time_ms;
        assert_eq!(launches[index].is_some(), time > 0.0, "{context} {}: launched {}, time {time}", slot.name, launches[index].is_some());
        let Some(launched) = &launches[index] else { continue };
        let recorded = &evaluated.inputs[index];
        if let [only] = &launched.inputs[..] {
            assert_eq!(&serde_json::to_value(only).unwrap(), recorded, "{context} {}", slot.name);
        }
        let past_grid = slot.kind == "elementwise" && recorded["num_tokens"].as_u64().unwrap() > ELEMENTWISE_GRID_EDGE;
        if let Some(summed) = summed.as_ref().filter(|_| !past_grid) {
            assert_eq!(summed.slots[index].m.time_ms, time, "{context} {}: sum of the launches", slot.name);
        }
    }
}

#[test]
fn v4_structure_matches_original_arch() {
    let mut golden = Golden::open("deepseek_v4/v4_structure_matches_original_arch");
    let bridge = PerfApiBridge::structure_only();
    for (case, parallel) in cases() {
        let (before, after) = build_both(&parallel, &RoutingDistribution::uniform(256), &bridge);
        golden.original_kernels(case, &tree_from(before.cost_log_manifest()));
        golden.check_kernels(case, &tree_from(after.cost_log_manifest()));
        println!("{case}: slots {} → {}", before.cost_log_manifest().slots.len(), after.compiled.n_slots());
        golden.original_answer(case, iterwise_answers(&before));
        golden.check_answer(case, iterwise_answers(&after));
        let mut wrong_rows = input(vec![group(&[(0, 10)], &[]); 4]);
        wrong_rows.groups[0].batch_tokens = 11;
        let rejected = [
            input(vec![group(&[(0, 10)], &[]); 3]),
            wrong_rows,
            input(vec![group(&[(7, 0)], &[]); 4]),
            input(vec![group(&[(1_048_576, 1)], &[]); 4]),
            input(vec![group(&[], &[1_048_576]); 4]),
        ];
        let inputs: Vec<_> = batches().into_iter().map(|(_, batch)| batch).chain(rejected).collect();
        let context = format!("{case} check_input");
        golden.original_answer(&context, accepted(&inputs, |input| before.check_input(input)));
        golden.check_answer(&context, accepted(&inputs, |input| after.check_input(input)));
    }
    golden.finish();
}

/// The public presets' popularity file, from the local HF cache.
fn popularity() -> RoutingDistribution {
    let hub_cache = std::env::var("HF_HUB_CACHE")
        .or_else(|_| std::env::var("HF_HOME").map(|home| format!("{home}/hub")))
        .unwrap_or_else(|_| format!("{}/.cache/huggingface/hub", std::env::var("HOME").unwrap()));
    let path = format!("{hub_cache}/datasets--UW-SyFI--servingstudio-workload/snapshots/c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/deepseek_v4_flash/vllm/shape_grid_128/capture/20260822/popularity.json");
    crate::arch_selector::routing::resolve_routing_source(crate::arch_selector::config::RoutingKind::Popularity, None, 256, 4, 43, 6, Some(&path)).unwrap()
}

#[test]
#[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的热度文件"]
fn v4_metrics_match() {
    let bridge = PerfApiBridge::new().unwrap();
    let mut golden = Golden::open("deepseek_v4/v4_metrics_match");
    for (case, parallel) in cases() {
        let (before, after) = build_both(&parallel, &popularity(), &bridge);
        let mut never: BTreeSet<_> = slot_keys(after.compiled.tree()).into_iter().collect();
        for (name, batch) in batches() {
            let context = format!("{case} {name}");
            let (expected, actual) = (evaluate(&before, &batch), evaluate(&after, &batch));
            golden.original(&context, &expected);
            golden.check(&context, &actual);
            let priced = ["decode_64", "decode_65_above_graph", "prefill_2048", "mixed", "mixed_large"].contains(&name).then_some(&bridge);
            check_launches(&context, &after.compiled, &after.valid_batch(&batch), &actual, priced);
            let exact = exact_totals(&actual.tree.root, &actual.slots)[0];
            let scheduled = after.compiled.schedule_from_slots(&actual.slots).total_ms;
            assert!((scheduled - exact).abs() <= 1e-12 * exact, "{context}: 按 stream 排 {scheduled} vs cost tree {exact}");
            slot_keys(&actual.tree).iter().zip(&actual.slots).filter(|(_, metrics)| metrics.m.time_ms > 0.0).for_each(|(key, _)| { never.remove(key); });
        }
        println!("{case}: slots {} → {}；批次没走到的 (kind, config) {}：{never:#?}", before.cost_log_manifest().slots.len(), after.compiled.n_slots(), never.len());
    }
    golden.finish();
}

#[test]
#[ignore = "同上"]
fn v4_missing_profile_rows() {
    for (case, parallel) in cases() {
        let bridge = PerfApiBridge::new().unwrap();
        bridge.enable_dry_run();
        drop(build_both(&parallel, &popularity(), &bridge));
        let missing: BTreeSet<_> = bridge.take_dry_run_report().iter().filter(|entry| entry.missing > 0).map(|entry| format!("{} {}/{}", entry.kind, entry.missing, entry.total)).collect();
        println!("{case}: 缺行（两边合计）{missing:?}");
    }
}

/// Median time per evaluation (release).
#[test]
#[ignore = "计时：同上，加 --release"]
fn v4_eval_time() {
    fn median_us(mut evaluate: impl FnMut()) -> f64 {
        let mut samples: Vec<f64> = (0..4001).map(|_| {
            let start = Instant::now();
            evaluate();
            start.elapsed().as_secs_f64() * 1e6
        }).collect();
        samples.sort_by(f64::total_cmp);
        samples[samples.len() / 2]
    }
    let bridge = PerfApiBridge::new().unwrap();
    let (before, after) = build_both(&cases()[0].1, &popularity(), &bridge);
    for (name, batch) in batches().into_iter().filter(|(name, _)| ["decode_64", "prefill_2048", "mixed"].contains(name)) {
        let (mut slots, mut scratch) = (Vec::new(), Vec::new());
        let before_us = median_us(|| { std::hint::black_box(before.eval_iter(&batch, &mut slots, &mut scratch)); });
        let after_us = median_us(|| { std::hint::black_box(after.eval_iter(&batch, &mut slots, &mut scratch)); });
        println!("{name}: slots {} → {}  median {before_us:.2} → {after_us:.2} us", before.cost_log_manifest().slots.len(), after.compiled.n_slots());
    }
}
