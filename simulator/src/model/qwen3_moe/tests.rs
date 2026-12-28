//! Golden checks: the public presets' deployments, plus a few that only cover edge cases.

use std::path::Path;

use serde_json::json;

use super::*;
use crate::arch_selector::routing::resolve_routing_source;
use crate::contract::{ArchGroupInput, AttnArchInput, AttnLayerwiseModel, FfnArchInput, FfnLayerwiseModel, IterwiseUnifiedModel};
use crate::arch_selector::config::RoutingKind;
use crate::timing::routing::RoutingDistribution;
use crate::timing::{CostManifestDoc, PerfApiBridge};
use crate::model::test_support::{golden_bridge, contexts, group, hub_file, iteration, iterwise_answers, median_eval_us, missing_profile_rows, section_evaluated, tree_from, Evaluated};
use crate::model::golden::Golden;
use crate::model::iterwise::UnisonIterwiseModel;
use crate::model::qwen3_moe::config::{MoeModelCfg, Qwen3AttnParallel, Qwen3FfnMoeParallel, Qwen3Fp8FfnMoeParallel, Qwen3MoeFp8Parallel, Qwen3MoeParallel, Qwen3VllmMoeParallel};
use crate::model::qwen3_moe::layerwise::{UnisonQwen3AttnLayerwiseModel, UnisonQwen3FfnLayerwiseModel};

const GPU: &str = "NVIDIA H200";
const POPULARITY: &str = "c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/qwen3_235b_thinking_fp8/vllm/ctx8k_out1k/capture/20260803/popularity.json";

fn model(fp8: bool) -> MoeModelCfg {
    let file = if fp8 { "qwen3_235b_fp8.json" } else { "qwen3_235b.json" };
    MoeModelCfg::from_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config").join(file)).unwrap().with_fp8(fp8)
}

fn uniform(model: &MoeModelCfg) -> RoutingDistribution {
    RoutingDistribution::uniform(model.num_experts.get())
}

/// The public presets' popularity routing.
fn popularity(model: &MoeModelCfg, ep_size: u16) -> RoutingDistribution {
    resolve_routing_source(RoutingKind::Popularity, None, model.num_experts.get(), ep_size, model.num_layers, model.top_k, Some(&hub_file(POPULARITY))).unwrap()
}

// ───────────────────────── Whole iterations ─────────────────────────

#[derive(Clone, Copy, PartialEq, Debug)]
enum Flavor {
    Bf16,
    Fp8,
    Vllm,
}

/// (flavor, attn_tp, ep, hp, nvl).
const DEPLOYMENTS: [(Flavor, u16, u16, u16, u16); 9] = [
    (Flavor::Bf16, 4, 8, 1, 8),
    (Flavor::Bf16, 4, 32, 1, 8),
    (Flavor::Fp8, 1, 4, 1, 4),
    (Flavor::Fp8, 4, 4, 1, 4),
    (Flavor::Fp8, 1, 8, 1, 8),
    (Flavor::Fp8, 2, 8, 1, 8),
    (Flavor::Fp8, 4, 8, 1, 8),
    // Not in any preset: hp > 1, across NVLink domains.
    (Flavor::Fp8, 4, 8, 4, 4),
    (Flavor::Vllm, 4, 4, 1, 4),
];

fn deployments(with_popularity: bool, bridge: &PerfApiBridge) -> Vec<(String, UnisonIterwiseModel)> {
    let mut deployments = Vec::new();
    for (flavor, attn_tp_size, ep_size, hp_size, nvl_num_gpu) in DEPLOYMENTS {
        let model = model(flavor != Flavor::Bf16);
        let mut routings = vec![("uniform", uniform(&model))];
        if with_popularity {
            routings.push(("popularity", popularity(&model, ep_size)));
        }
        for (routing_name, routing) in routings {
            let gpu_name = GPU.to_string();
            let built = match flavor {
                Flavor::Bf16 => iterwise::build_bf16("qwen".into(), &model, &Qwen3MoeParallel { attn_tp_size, ep_size, hp_size, nvl_num_gpu, gpu_name }, &routing, bridge),
                Flavor::Fp8 => iterwise::build_fp8("qwen".into(), &model, &Qwen3MoeFp8Parallel { attn_tp_size, ep_size, hp_size, nvl_num_gpu, gpu_name }, &routing, bridge),
                Flavor::Vllm => iterwise::build_vllm_fp8("qwen".into(), &model, &Qwen3VllmMoeParallel { attn_tp_size, ep_size, hp_size, nvl_num_gpu, gpu_name }, &routing, bridge),
            };
            deployments.push((format!("{flavor:?} tp{attn_tp_size} ep{ep_size} hp{hp_size} nvl{nvl_num_gpu} {routing_name}"), built.unwrap()));
        }
    }
    deployments
}

fn batches() -> Vec<(&'static str, Vec<ArchGroupInput>)> {
    vec![
        ("decode", vec![group(&[], &contexts(64, 512)), group(&[], &contexts(40, 900))]),
        ("prefill", vec![group(&[(0, 2048), (0, 700)], &[]), group(&[(8192, 1024)], &[])]),
        ("混合", vec![group(&[(4096, 512), (0, 300)], &contexts(24, 1000)), group(&[], &contexts(31, 700))]),
        ("短 append", vec![group(&[(6000, 1), (9000, 3)], &contexts(17, 2000))]),
        ("一个 rank 空", vec![group(&[(0, 900)], &contexts(8, 4000)), group(&[], &[])]),
        ("单 token", vec![group(&[], &[100])]),
    ]
}

/// The most rows the vLLM deployment's fused all-reduce takes (4 GPUs, hidden 4096).
const FUSED_ALL_REDUCE_MAX_ROWS: u32 = 256;

/// Both sides of that limit (the vLLM deployment has a single group).
fn batches_around_the_fused_limit() -> Vec<(String, Vec<ArchGroupInput>)> {
    let limit = FUSED_ALL_REDUCE_MAX_ROWS;
    [limit - 1, limit, limit + 1].map(|tokens| (format!("{tokens} 行（上限 {limit}）"), vec![group(&[(0, tokens - 5)], &contexts(5, 3000))])).to_vec()
}

#[test]
fn iterwise_kernels_and_layouts_match_golden() {
    let mut golden = Golden::open("qwen3_moe/iterwise_kernels_and_layouts");
    for (name, model) in deployments(false, &PerfApiBridge::structure_only()) {
        golden.check_kernels(&name, model.forward.tree());
        golden.check_answer(&name, iterwise_answers(&model));
    }
    golden.finish();
}

#[test]
#[ignore = "needs profile.db, the Python perf_api and the popularity in the local HF cache"]
fn qwen3_moe_metrics_match_golden() {
    let mut golden = Golden::open("qwen3_moe/qwen3_moe_metrics");
    for (name, model) in deployments(true, &PerfApiBridge::new().unwrap()) {
        let mut batches: Vec<(String, Vec<ArchGroupInput>)> = batches().into_iter().map(|(batch_name, groups)| (batch_name.to_string(), groups)).collect();
        if model.num_attn_dp_groups() == 1 {
            batches.extend(batches_around_the_fused_limit());
        }
        for (batch_name, groups) in batches {
            let batch = iteration(model.num_attn_dp_groups(), &groups);
            let context = format!("{name} {batch_name}");
            golden.check(&context, &Evaluated::iterwise(&model, model.forward.tree().clone(), &batch));
        }
    }
    golden.finish();
}

#[test]
#[ignore = "needs profile.db, the Python perf_api and the popularity in the local HF cache"]
fn qwen3_moe_missing_profile_rows() {
    println!("whole iterations, missing rows: {:?}", missing_profile_rows(|bridge| drop(deployments(true, bridge))));
    println!("layerwise, missing rows: {:?}", missing_profile_rows(|bridge| {
        ATTENTION_DEPLOYMENTS.iter().for_each(|&(fp8, tp)| drop(attention_model(fp8, tp, bridge)));
        FFN_DEPLOYMENTS.iter().for_each(|&(fp8, tp, ep)| drop(ffn_model(fp8, tp, ep, true, bridge)));
    }));
}

#[test]
#[ignore = "timing; run with --release"]
fn qwen3_moe_eval_time() {
    for (name, model) in deployments(false, &PerfApiBridge::new().unwrap()) {
        for index in [0, 2] {
            let (batch_name, groups) = &batches()[index];
            let batch = iteration(model.num_attn_dp_groups(), groups);
            println!("{name} {batch_name}: slots {} {:.2} us", model.forward.n_slots(), median_eval_us(&model, &batch));
        }
    }
}

// ───────────────────────── AFD ─────────────────────────

/// (fp8, attn_tp).
const ATTENTION_DEPLOYMENTS: [(bool, u16); 5] = [(false, 2), (false, 4), (true, 2), (true, 4), (true, 1)];
/// (fp8, attn_tp, ep).
const FFN_DEPLOYMENTS: [(bool, u16, u16); 6] = [(false, 4, 8), (true, 2, 8), (true, 4, 8), (true, 4, 4), (true, 1, 4), (false, 4, 4)];

fn attention_model(fp8: bool, attn_tp_size: u16, bridge: &PerfApiBridge) -> UnisonQwen3AttnLayerwiseModel {
    layerwise::build_attention("qwen".into(), &model(fp8), &Qwen3AttnParallel { attn_tp_size, gpu_name: GPU.into() }, bridge).unwrap()
}

/// Random routing (the public preset uses seed 1) or uniform routing.
fn ffn_model(fp8: bool, attn_tp_size: u16, ep_size: u16, random_routing: bool, bridge: &PerfApiBridge) -> UnisonQwen3FfnLayerwiseModel {
    let model = model(fp8);
    let routing = if random_routing { RoutingDistribution::random(model.num_experts.get(), 1) } else { uniform(&model) };
    let (nvl_num_gpu, gpu_name) = (ep_size, GPU.to_string());
    if fp8 {
        layerwise::build_ffn_fp8("qwen".into(), &model, &Qwen3Fp8FfnMoeParallel { attn_tp_size, ep_size, nvl_num_gpu, gpu_name }, &routing, bridge).unwrap()
    } else {
        layerwise::build_ffn_bf16("qwen".into(), &model, &Qwen3FfnMoeParallel { attn_tp_size, ep_size, nvl_num_gpu, gpu_name }, &routing, bridge).unwrap()
    }
}

fn attention_answers(model: &dyn AttnLayerwiseModel) -> serde_json::Value {
    json!({
        "num_layers": model.num_layers(),
        "gpus_per_replica": model.gpus_per_replica(),
        "num_attn_dp_groups": model.num_attn_dp_groups(),
        "num_attn_shards": model.num_attn_shards(),
        "attn_to_ffn_bytes_per_token": model.attn_to_ffn_bytes_per_token(),
        "kv_cache_layout": model.kv_cache_layout(),
    })
}

fn ffn_answers(model: &dyn FfnLayerwiseModel) -> serde_json::Value {
    json!({
        "num_layers": model.num_layers(),
        "gpus_per_replica": model.gpus_per_replica(),
        "num_dp_groups": model.num_dp_groups(),
        "ffn_to_attn_bytes_per_token": model.ffn_to_attn_bytes_per_token(),
    })
}

/// The kernels of each section of an AFD side.
fn compare_sections(golden: &mut Golden, context: &str, document: &CostManifestDoc) {
    golden.check_answer(&format!("{context} sections"), document.sections.iter().map(|section| section.section.clone()).collect::<Vec<_>>());
    for section in &document.sections {
        golden.check_kernels(&format!("{context} {}", section.section), &tree_from(section.manifest.clone()));
    }
}

#[test]
fn layerwise_kernels_and_transfers_match_golden() {
    let mut golden = Golden::open("qwen3_moe/layerwise_kernels_and_transfers");
    let bridge = PerfApiBridge::structure_only();
    for (fp8, tp) in ATTENTION_DEPLOYMENTS {
        let model = attention_model(fp8, tp, &bridge);
        let context = format!("attn fp8={fp8} tp{tp}");
        golden.check_answer(&context, attention_answers(&model));
        compare_sections(&mut golden, &context, &model.cost_log_manifest());
    }
    for (fp8, tp, ep) in FFN_DEPLOYMENTS {
        let model = ffn_model(fp8, tp, ep, false, &bridge);
        let context = format!("ffn fp8={fp8} tp{tp} ep{ep}");
        golden.check_answer(&context, ffn_answers(&model));
        compare_sections(&mut golden, &context, &model.cost_log_manifest());
    }
    golden.finish();
}

#[test]
#[ignore = "needs profile.db and the Python perf_api"]
fn qwen3_layerwise_metrics_match_golden() {
    let mut golden = Golden::open("qwen3_moe/qwen3_layerwise_metrics");
    let bridge = PerfApiBridge::new().unwrap();
    for (fp8, tp) in ATTENTION_DEPLOYMENTS {
        let model = attention_model(fp8, tp, &bridge);
        let document = model.cost_log_manifest();
        for (name, groups) in batches() {
            let batch = AttnArchInput { groups: groups[..1].to_vec() };
            for layer in [0, 93] {
                golden.check(&format!("attn fp8={fp8} tp{tp} {name} 第 {layer} 层"),
                    &section_evaluated(&document.sections[0].manifest, |slots, scratch, inputs| model.attn_cost_with_inputs(layer, &batch, slots, scratch, inputs)));
            }
        }
    }
    for (fp8, tp, ep) in FFN_DEPLOYMENTS {
        for random_routing in [false, true] {
            let deployment = format!("ffn fp8={fp8} tp{tp} ep{ep} random={random_routing}");
            let bridge = golden_bridge(&deployment, |bridge| drop(ffn_model(fp8, tp, ep, random_routing, bridge)));
            let model = ffn_model(fp8, tp, ep, random_routing, &bridge);
            let document = model.cost_log_manifest();
            let last = model.num_layers() as usize - 1;
            for tokens in [[64, 40], [2748, 1024], [917, 0], [1, 3], [16384, 9000]] {
                let batch = FfnArchInput { tokens_per_group: (0..usize::from(ep / tp)).map(|group| tokens[group % 2]).collect() };
                let context = format!("{deployment} {:?}", batch.tokens_per_group);
                let section = |index: usize| &document.sections[index].manifest;
                golden.check(&format!("{context} prologue"), &section_evaluated(section(0), |slots, scratch, inputs| model.prologue_cost_with_inputs(&batch, slots, scratch, inputs)));
                for layer in [0, 1] {
                    golden.check(&format!("{context} pre_attn 第 {layer} 层"), &section_evaluated(section(1), |slots, scratch, inputs| model.pre_attn_cost_with_inputs(layer, &batch, slots, scratch, inputs)));
                }
                for (index, layer) in [(2, 0), (2, last - 1), (3, last)] {
                    golden.check(&format!("{context} post_attn 第 {layer} 层"), &section_evaluated(section(index), |slots, scratch, inputs| model.post_attn_cost_with_inputs(layer, &batch, slots, scratch, inputs)));
                }
                golden.check(&format!("{context} epilogue"), &section_evaluated(section(4), |slots, scratch, inputs| model.epilogue_cost_with_inputs(&batch, slots, scratch, inputs)));
            }
        }
    }
    golden.finish();
}

/// Everything the attention side of an AFD deployment answers.
pub(crate) fn compare_attention_side(golden: &mut Golden, context: &str, model: &dyn AttnLayerwiseModel) {
    golden.check_answer(context, attention_answers(model));
    let document = model.cost_log_manifest();
    compare_sections(golden, context, &document);
    for (name, groups) in batches() {
        let batch = AttnArchInput { groups: groups[..1].to_vec() };
        golden.check(&format!("{context} {name}"),
            &section_evaluated(&document.sections[0].manifest, |slots, scratch, inputs| model.attn_cost_with_inputs(0, &batch, slots, scratch, inputs)));
    }
}

/// [`compare_attention_side`] of an FFN side.
pub(crate) fn compare_ffn_side(golden: &mut Golden, context: &str, model: &dyn FfnLayerwiseModel) {
    golden.check_answer(context, ffn_answers(model));
    let document = model.cost_log_manifest();
    compare_sections(golden, context, &document);
    let last = model.num_layers() as usize - 1;
    for tokens in [[64, 40], [2748, 1024], [917, 0]] {
        let batch = FfnArchInput { tokens_per_group: (0..usize::from(model.num_dp_groups())).map(|group| tokens[group % 2]).collect() };
        let context = format!("{context} {tokens:?}");
        let section = |index: usize| &document.sections[index].manifest;
        golden.check(&format!("{context} prologue"), &section_evaluated(section(0), |slots, scratch, inputs| model.prologue_cost_with_inputs(&batch, slots, scratch, inputs)));
        golden.check(&format!("{context} pre_attn"), &section_evaluated(section(1), |slots, scratch, inputs| model.pre_attn_cost_with_inputs(0, &batch, slots, scratch, inputs)));
        golden.check(&format!("{context} post_attn"), &section_evaluated(section(2), |slots, scratch, inputs| model.post_attn_cost_with_inputs(0, &batch, slots, scratch, inputs)));
        golden.check(&format!("{context} last post_attn"), &section_evaluated(section(3), |slots, scratch, inputs| model.post_attn_cost_with_inputs(last, &batch, slots, scratch, inputs)));
        golden.check(&format!("{context} epilogue"), &section_evaluated(section(4), |slots, scratch, inputs| model.epilogue_cost_with_inputs(&batch, slots, scratch, inputs)));
    }
}

/// One round trip of a layer: post_attn (FFN side) and attention.
#[test]
#[ignore = "timing; run with --release"]
fn qwen3_layerwise_eval_time() {
    let bridge = PerfApiBridge::new().unwrap();
    let median = |eval: &mut dyn FnMut()| {
        let mut samples: Vec<f64> = (0..4001).map(|_| {
            let start = std::time::Instant::now();
            eval();
            start.elapsed().as_secs_f64() * 1e6
        }).collect();
        samples.sort_by(f64::total_cmp);
        samples[2000]
    };
    let (mut slots, mut scratch) = (Vec::new(), Vec::new());
    let ffn_batch = FfnArchInput { tokens_per_group: vec![836, 31] };
    let ffn_model = ffn_model(true, 4, 8, false, &bridge);
    let ffn_us = median(&mut || { std::hint::black_box(ffn_model.post_attn_cost(0, &ffn_batch, &mut slots, &mut scratch)); });
    let attention_batch = AttnArchInput { groups: batches()[2].1[..1].to_vec() };
    let attention_model = attention_model(true, 4, &bridge);
    let attention_us = median(&mut || { std::hint::black_box(attention_model.attn_cost(0, &attention_batch, &mut slots, &mut scratch)); });
    println!("AFD fp8 tp4 ep8: post_attn {ffn_us:.2} us; attn {attention_us:.2} us");
}

/// Bytes an AFD pair moves per token at attention TP4: the attention output one way, the next layer's QKV back, and the KV cache.
#[test]
fn afd_transfers_match_hand_counted_bytes() {
    let bridge = PerfApiBridge::structure_only();
    let (attn_tp_size, ep_size, nvl_num_gpu, gpu_name) = (4, 8, 8, GPU.to_string());
    let attention = |model: &MoeModelCfg| {
        let parallel = Qwen3AttnParallel { attn_tp_size, gpu_name: gpu_name.clone() };
        let attention = layerwise::build_attention("qwen".into(), model, &parallel, &bridge).unwrap();
        (attention.attn_to_ffn_bytes_per_token(), attention.kv_cache_layout().per_token_bytes())
    };
    // The formulas of moesim-rs standard_moe.rs. Qwen3-235B: 64 query heads, 4 KV heads, head_dim 128, 94 layers.
    let bf16 = model(false);
    // 64 * 128 = 8192 output elements; KV (4 + 4) * 128 = 1024 elements on 94 layers.
    assert_eq!(attention(&bf16), (16_384, 192_512));
    let parallel = Qwen3FfnMoeParallel { attn_tp_size, ep_size, nvl_num_gpu, gpu_name: gpu_name.clone() };
    let ffn = layerwise::build_ffn_bf16("qwen".into(), &bf16, &parallel, &uniform(&bf16), &bridge).unwrap();
    // 64 * 128 + 2 * 4 * 128 = 9216 QKV elements.
    assert_eq!(ffn.ffn_to_attn_bytes_per_token(), 18_432);

    let fp8 = model(true);
    // With fp8 weights the activations are still bf16; the KV cache is fp8.
    assert_eq!(attention(&fp8), (16_384, 96_256));
    let parallel = Qwen3Fp8FfnMoeParallel { attn_tp_size, ep_size, nvl_num_gpu, gpu_name };
    let ffn = layerwise::build_ffn_fp8("qwen".into(), &fp8, &parallel, &uniform(&fp8), &bridge).unwrap();
    assert_eq!(ffn.ffn_to_attn_bytes_per_token(), 18_432);
}
