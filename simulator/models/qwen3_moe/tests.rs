//! Rules the deployments of `tests/golden/arch/deployments/qwen3_*` do not reach.

use super::*;
use model_shared::routing::resolve_routing_source;
use contract::{AttnArchInput, AttnLayerwiseModel, FfnArchInput, FfnLayerwiseModel, IterwiseUnifiedModel};
use model_shared::spec::RoutingKind;
use kernel::routing::RoutingDistribution;
use kernel::PerfApiBridge;
use model_testing::layerwise::batches;
use model_testing::test_support::{call_ran, config_file, contexts, group, hub_file, iteration, median_eval_us, missing_profile_rows, step, Evaluated};
use model_shared::iterwise::UnisonIterwiseModel;
use crate::config::{MoeModelCfg, Qwen3AttnParallel, Qwen3FfnMoeParallel, Qwen3Fp8FfnMoeParallel, Qwen3MoeFp8Parallel, Qwen3MoeParallel, Qwen3VllmMoeParallel};
use crate::layerwise::{UnisonQwen3AttnLayerwiseModel, UnisonQwen3FfnLayerwiseModel};

const GPU: &str = "NVIDIA H200";
const POPULARITY: &str = "c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/qwen3_235b_thinking_fp8/vllm/ctx8k_out1k/capture/20260803/popularity.json";

fn model(fp8: bool) -> MoeModelCfg {
    let file = if fp8 { "qwen3_235b_fp8.json" } else { "qwen3_235b.json" };
    MoeModelCfg::from_json(&config_file(file)).unwrap().with_fp8(fp8)
}

fn uniform(model: &MoeModelCfg) -> RoutingDistribution {
    RoutingDistribution::uniform(model.num_experts.get())
}

/// The public presets' popularity routing.
fn popularity(model: &MoeModelCfg, ep_size: u16) -> RoutingDistribution {
    resolve_routing_source(RoutingKind::Popularity, None, model.num_experts.get(), ep_size, model.num_layers, model.top_k, Some(&hub_file(POPULARITY))).unwrap()
}

/// Qwen3-Coder-480B's popularity is borrowed from a capture of 128 experts and fits its 160.
#[test]
fn the_borrowed_coder_popularity_fits_the_model() {
    let model = MoeModelCfg::from_json(&config_file("qwen3_coder_480b.json")).unwrap();
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../model/expert_popularity/qwen3_coder_480b_borrowed_qwen3_235b_thinking.popularity.json");
    let routing = resolve_routing_source(RoutingKind::Popularity, None, model.num_experts.get(), 8, model.num_layers, model.top_k, Some(file)).unwrap();
    assert_eq!(routing.num_experts(), 160);
    assert_ne!(routing.ppm(), uniform(&model).ppm());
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

/// vLLM's fused all-reduce, residual and norm takes at most 256 rows (4 GPUs, hidden 4096); past them the three run on their own.
#[test]
fn the_fused_all_reduce_stops_at_its_row_limit() {
    let model = model(true);
    let parallel = Qwen3VllmMoeParallel { attn_tp_size: 4, ep_size: 4, hp_size: 1, nvl_num_gpu: 4, gpu_name: GPU.to_string() };
    let built = iterwise::build_vllm_fp8("qwen".into(), &model, &parallel, &uniform(&model), &PerfApiBridge::structure_only().answering_misses()).unwrap();
    for rows in [255, 256, 257] {
        let evaluated = Evaluated::iterwise(&built, built.forward.tree().clone(), &step(&built, &[group(&[(0, rows - 5)], &contexts(5, 3000))]));
        for (all_reduce, fused) in [("attn_block.tp_allreduce", "attn_block.tp_allreduce_residual_norm"), ("moe_combine_allreduce", "moe_combine_allreduce_residual_norm")] {
            assert_eq!((call_ran(&evaluated, all_reduce), call_ran(&evaluated, fused)), (rows > 256, rows <= 256), "{rows} rows");
        }
    }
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

/// The norm and QKV before the attention of a later layer are part of the layer before it, so `pre_attn` launches at layer 0 only.
#[test]
fn only_layer_0_has_a_pre_attention_section() {
    let model = ffn_model(true, 4, 8, false, &PerfApiBridge::structure_only().answering_misses());
    let batch = FfnArchInput { tokens_per_group: vec![64, 40] };
    let slots_at = |layer| {
        let mut slots = Vec::new();
        model.pre_attn_cost(layer, &batch, &mut slots, &mut Vec::new());
        slots.len()
    };
    assert!(slots_at(0) > 0);
    assert_eq!(slots_at(1), 0);
}

/// Bytes an AFD pair moves per token at attention TP4: the attention output one way, the next layer's QKV back, and the KV cache.
#[test]
fn afd_transfers_match_hand_counted_bytes() {
    let bridge = PerfApiBridge::structure_only().answering_misses();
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
