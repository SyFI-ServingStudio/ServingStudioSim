//! Golden checks: the public presets' deployments, plus a few that only cover edge cases.

use std::path::Path;

use serde_json::json;

use super::*;
use crate::arch_selector::routing::resolve_routing_source;
use crate::contract::{ArchGroupInput, AttnArchInput, AttnLayerwiseModel, FfnArchInput, FfnLayerwiseModel, IterwiseUnifiedModel};
use crate::unison::model::qwen3_moe::config::MoeModelCfg;
use crate::arch::{qwen3_attn_layerwise, qwen3_ffn_moe_layerwise, qwen3_fp8_ffn_moe_layerwise, qwen3_moe_dp_attn_ep_ffn, qwen3_moe_fp8_dp_attn_ep_ffn, qwen3_vllm_moe_dp_attn_ep_ffn};
use crate::arch_selector::config::RoutingKind;
use crate::timing::routing::RoutingDistribution;
use crate::timing::{CostManifestDoc, CostManifestSection, CostTree, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::model::arch_comparison::{comparison_bridge, contexts, group, hub_file, iteration, iterwise_answers, median_eval_us, missing_profile_rows, section_evaluated, tree_from, Evaluated};
use crate::unison::model::golden::Golden;
use crate::unison::model::iterwise::UnisonIterwiseModel;
use crate::unison::model::qwen3_moe::config as qwen3_moe_config;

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

struct Pair {
    name: String,
    before: Box<dyn IterwiseUnifiedModel>,
    tree: CostTree,
    after: UnisonIterwiseModel,
}

fn pairs(with_popularity: bool, bridge: &PerfApiBridge) -> Vec<Pair> {
    let mut pairs = Vec::new();
    for (flavor, attn_tp_size, ep_size, hp_size, nvl_num_gpu) in DEPLOYMENTS {
        let model = model(flavor != Flavor::Bf16);
        let mut routings = vec![("uniform", uniform(&model))];
        if with_popularity {
            routings.push(("popularity", popularity(&model, ep_size)));
        }
        for (routing_name, routing) in routings {
            let gpu_name = GPU.to_string();
            macro_rules! pair {
                ($original:ident, $parallel:ident, $build:ident) => {{
                    let parallel = crate::unison::model::qwen3_moe::config::$parallel { attn_tp_size, ep_size, hp_size, nvl_num_gpu, gpu_name };
                    let before = $original::build("qwen".into(), $original::resolve_configs(&$original::build_configs(&model, &parallel, &routing)), bridge).unwrap();
                    let tree = before.cost_tree();
                    (Box::new(before) as Box<dyn IterwiseUnifiedModel>, tree, iterwise::$build("qwen".into(), &model, &parallel, &routing, bridge).unwrap())
                }};
            }
            let (before, tree, after) = match flavor {
                Flavor::Bf16 => pair!(qwen3_moe_dp_attn_ep_ffn, Qwen3MoeParallel, build_bf16),
                Flavor::Fp8 => pair!(qwen3_moe_fp8_dp_attn_ep_ffn, Qwen3MoeFp8Parallel, build_fp8),
                Flavor::Vllm => pair!(qwen3_vllm_moe_dp_attn_ep_ffn, Qwen3VllmMoeParallel, build_vllm_fp8),
            };
            pairs.push(Pair { name: format!("{flavor:?} tp{attn_tp_size} ep{ep_size} hp{hp_size} nvl{nvl_num_gpu} {routing_name}"), before, tree, after });
        }
    }
    pairs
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

/// Both sides of the fused all-reduce's row limit (the vLLM deployment has only one group).
fn batches_around_the_fused_limit() -> Vec<(String, Vec<ArchGroupInput>)> {
    let limit = {
        let model = model(true);
        let parallel = qwen3_moe_config::Qwen3VllmMoeParallel { attn_tp_size: 4, ep_size: 4, hp_size: 1, nvl_num_gpu: 4, gpu_name: GPU.into() };
        qwen3_vllm_moe_dp_attn_ep_ffn::resolve_configs(&qwen3_vllm_moe_dp_attn_ep_ffn::build_configs(&model, &parallel, &uniform(&model))).moe_combine_max_fused_tokens
    };
    [limit - 1, limit, limit + 1].map(|tokens| (format!("{tokens} 行（上限 {limit}）"), vec![group(&[(0, tokens - 5)], &contexts(5, 3000))])).to_vec()
}

#[test]
fn iterwise_kernels_and_layouts_match_original_arch() {
    let mut golden = Golden::open("qwen3_moe/iterwise_kernels_and_layouts_match_original_arch");
    for Pair { name, before, tree, after } in pairs(false, &PerfApiBridge::structure_only()) {
        golden.original_kernels(&name, &tree);
        golden.check_kernels(&name, after.forward.tree());
        golden.original_answer(&name, iterwise_answers(&*before));
        golden.check_answer(&name, iterwise_answers(&after));
    }
    golden.finish();
}

#[test]
#[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的 popularity"]
fn qwen3_moe_metrics_match_original_arch() {
    let mut golden = Golden::open("qwen3_moe/qwen3_moe_metrics_match_original_arch");
    for Pair { name, before, tree, after } in pairs(true, &PerfApiBridge::new().unwrap()) {
        let mut batches: Vec<(String, Vec<ArchGroupInput>)> = batches().into_iter().map(|(batch_name, groups)| (batch_name.to_string(), groups)).collect();
        if before.num_attn_dp_groups() == 1 {
            batches.extend(batches_around_the_fused_limit());
        }
        for (batch_name, groups) in batches {
            let batch = iteration(before.num_attn_dp_groups(), &groups);
            let context = format!("{name} {batch_name}");
            golden.original(&context, &Evaluated::iterwise(&*before, tree.clone(), &batch));
            golden.check(&context, &Evaluated::iterwise(&after, after.forward.tree().clone(), &batch));
        }
    }
    golden.finish();
}

#[test]
#[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的 popularity"]
fn qwen3_moe_missing_profile_rows() {
    println!("整迭代缺行：{:?}", missing_profile_rows(|bridge| drop(pairs(true, bridge))));
    println!("逐层缺行：{:?}", missing_profile_rows(|bridge| {
        ATTENTION_DEPLOYMENTS.iter().for_each(|&(fp8, tp)| drop(attention_pair(fp8, tp, bridge)));
        FFN_DEPLOYMENTS.iter().for_each(|&(fp8, tp, ep)| drop(ffn_pair(fp8, tp, ep, true, bridge)));
    }));
}

#[test]
#[ignore = "计时，用 --release"]
fn qwen3_moe_eval_time() {
    for Pair { name, before, after, .. } in pairs(false, &PerfApiBridge::new().unwrap()) {
        for index in [0, 2] {
            let (batch_name, groups) = &batches()[index];
            let batch = iteration(before.num_attn_dp_groups(), groups);
            println!("{name} {batch_name}: slots {} 原 {:.2} us，DSL {:.2} us", after.forward.n_slots(), median_eval_us(&*before, &batch), median_eval_us(&after, &batch));
        }
    }
}

// ───────────────────────── AFD ─────────────────────────

/// (fp8, attn_tp).
const ATTENTION_DEPLOYMENTS: [(bool, u16); 5] = [(false, 2), (false, 4), (true, 2), (true, 4), (true, 1)];
/// (fp8, attn_tp, ep).
const FFN_DEPLOYMENTS: [(bool, u16, u16); 6] = [(false, 4, 8), (true, 2, 8), (true, 4, 8), (true, 4, 4), (true, 1, 4), (false, 4, 4)];

fn attention_pair(fp8: bool, attn_tp_size: u16, bridge: &PerfApiBridge) -> [Box<dyn AttnLayerwiseModel>; 2] {
    let (model, parallel) = (model(fp8), qwen3_moe_config::Qwen3AttnParallel { attn_tp_size, gpu_name: GPU.into() });
    let configs = qwen3_attn_layerwise::build_configs(&model, &parallel);
    [Box::new(qwen3_attn_layerwise::build("qwen".into(), qwen3_attn_layerwise::resolve_configs(&configs), bridge).unwrap()),
        Box::new(layerwise::build_attention("qwen".into(), &model, &parallel, bridge).unwrap())]
}

/// Random routing (the public preset uses seed 1) or uniform routing.
fn ffn_pair(fp8: bool, attn_tp_size: u16, ep_size: u16, random_routing: bool, bridge: &PerfApiBridge) -> [Box<dyn FfnLayerwiseModel>; 2] {
    let model = model(fp8);
    let routing = if random_routing { RoutingDistribution::random(model.num_experts.get(), 1) } else { uniform(&model) };
    let (nvl_num_gpu, gpu_name) = (ep_size, GPU.to_string());
    macro_rules! pair {
        ($original:ident, $parallel:ident, $build:ident) => {{
            let parallel = crate::unison::model::qwen3_moe::config::$parallel { attn_tp_size, ep_size, nvl_num_gpu, gpu_name };
            let configs = $original::build_configs(&model, &parallel, &routing);
            [Box::new($original::build("qwen".into(), $original::resolve_configs(&configs), bridge).unwrap()), Box::new(layerwise::$build("qwen".into(), &model, &parallel, &routing, bridge).unwrap())]
        }};
    }
    if fp8 { pair!(qwen3_fp8_ffn_moe_layerwise, Qwen3Fp8FfnMoeParallel, build_ffn_fp8) } else { pair!(qwen3_ffn_moe_layerwise, Qwen3FfnMoeParallel, build_ffn_bf16) }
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
fn compare_sections(golden: &mut Golden, context: &str, before: &CostManifestDoc, after: &CostManifestDoc) {
    let names = |document: &CostManifestDoc| document.sections.iter().map(|section| section.section.clone()).collect::<Vec<_>>();
    golden.original_answer(&format!("{context} sections"), names(before));
    golden.check_answer(&format!("{context} sections"), names(after));
    for (before, after) in before.sections.iter().zip(&after.sections) {
        let context = format!("{context} {}", before.section);
        golden.original_kernels(&context, &tree_from(before.manifest.clone()));
        golden.check_kernels(&context, &tree_from(after.manifest.clone()));
    }
}

#[test]
fn layerwise_kernels_and_transfers_match_original_arch() {
    let mut golden = Golden::open("qwen3_moe/layerwise_kernels_and_transfers_match_original_arch");
    let bridge = PerfApiBridge::structure_only();
    for (fp8, tp) in ATTENTION_DEPLOYMENTS {
        let [before, after] = attention_pair(fp8, tp, &bridge);
        let context = format!("attn fp8={fp8} tp{tp}");
        golden.original_answer(&context, attention_answers(&*before));
        golden.check_answer(&context, attention_answers(&*after));
        compare_sections(&mut golden, &context, &before.cost_log_manifest(), &after.cost_log_manifest());
    }
    for (fp8, tp, ep) in FFN_DEPLOYMENTS {
        let [before, after] = ffn_pair(fp8, tp, ep, false, &bridge);
        let context = format!("ffn fp8={fp8} tp{tp} ep{ep}");
        golden.original_answer(&context, ffn_answers(&*before));
        golden.check_answer(&context, ffn_answers(&*after));
        compare_sections(&mut golden, &context, &before.cost_log_manifest(), &after.cost_log_manifest());
    }
    golden.finish();
}

/// One section of one layer, on both sides (index 0: `before`, 1: `after`).
fn compare_section(golden: &mut Golden, context: &str, sections: [&CostManifestSection; 2],
    eval: impl Fn(usize, &mut Vec<LeafMetrics>, &mut Vec<LeafMetrics>, &mut Vec<SlotInput>) -> LeafMetrics) {
    let evaluated = |side: usize| section_evaluated(&sections[side].manifest, |slots, scratch, inputs| eval(side, slots, scratch, inputs));
    golden.original(context, &evaluated(0));
    golden.check(context, &evaluated(1));
}

#[test]
#[ignore = "需要 profile.db 和 Python perf_api"]
fn qwen3_layerwise_metrics_match_original_arch() {
    let mut golden = Golden::open("qwen3_moe/qwen3_layerwise_metrics_match_original_arch");
    let bridge = PerfApiBridge::new().unwrap();
    for (fp8, tp) in ATTENTION_DEPLOYMENTS {
        let models = attention_pair(fp8, tp, &bridge);
        let manifests = models.each_ref().map(|model| model.cost_log_manifest());
        for (name, groups) in batches() {
            let batch = AttnArchInput { groups: groups[..1].to_vec() };
            for layer in [0, 93] {
                compare_section(&mut golden, &format!("attn fp8={fp8} tp{tp} {name} 第 {layer} 层"), [&manifests[0].sections[0], &manifests[1].sections[0]],
                    |side, slots, scratch, inputs| models[side].attn_cost_with_inputs(layer, &batch, slots, scratch, inputs));
            }
        }
    }
    for (fp8, tp, ep) in FFN_DEPLOYMENTS {
        for random_routing in [false, true] {
            let deployment = format!("ffn fp8={fp8} tp{tp} ep{ep} random={random_routing}");
            let bridge = comparison_bridge(&deployment, |bridge| drop(ffn_pair(fp8, tp, ep, random_routing, bridge)));
            let models = ffn_pair(fp8, tp, ep, random_routing, &bridge);
            let manifests = models.each_ref().map(|model| model.cost_log_manifest());
            let last = models[0].num_layers() as usize - 1;
            for tokens in [[64, 40], [2748, 1024], [917, 0], [1, 3], [16384, 9000]] {
                let batch = FfnArchInput { tokens_per_group: (0..usize::from(ep / tp)).map(|group| tokens[group % 2]).collect() };
                let context = format!("{deployment} {:?}", batch.tokens_per_group);
                let section = |index: usize| [&manifests[0].sections[index], &manifests[1].sections[index]];
                compare_section(&mut golden, &format!("{context} prologue"), section(0), |side, slots, scratch, inputs| models[side].prologue_cost_with_inputs(&batch, slots, scratch, inputs));
                for layer in [0, 1] {
                    compare_section(&mut golden, &format!("{context} pre_attn 第 {layer} 层"), section(1), |side, slots, scratch, inputs| models[side].pre_attn_cost_with_inputs(layer, &batch, slots, scratch, inputs));
                }
                for (index, layer) in [(2, 0), (2, last - 1), (3, last)] {
                    compare_section(&mut golden, &format!("{context} post_attn 第 {layer} 层"), section(index), |side, slots, scratch, inputs| models[side].post_attn_cost_with_inputs(layer, &batch, slots, scratch, inputs));
                }
                compare_section(&mut golden, &format!("{context} epilogue"), section(4), |side, slots, scratch, inputs| models[side].epilogue_cost_with_inputs(&batch, slots, scratch, inputs));
            }
        }
    }
    golden.finish();
}

/// Everything one attention side of an AFD deployment answers (index 0: `before`, 1: `after`).
pub(in crate::unison) fn compare_attention_side(golden: &mut Golden, context: &str, models: [&dyn AttnLayerwiseModel; 2]) {
    golden.original_answer(context, attention_answers(models[0]));
    golden.check_answer(context, attention_answers(models[1]));
    let manifests = models.map(|model| model.cost_log_manifest());
    compare_sections(golden, context, &manifests[0], &manifests[1]);
    for (name, groups) in batches() {
        let batch = AttnArchInput { groups: groups[..1].to_vec() };
        compare_section(golden, &format!("{context} {name}"), [&manifests[0].sections[0], &manifests[1].sections[0]],
            |side, slots, scratch, inputs| models[side].attn_cost_with_inputs(0, &batch, slots, scratch, inputs));
    }
}

/// [`compare_attention_side`] of an FFN side.
pub(in crate::unison) fn compare_ffn_side(golden: &mut Golden, context: &str, models: [&dyn FfnLayerwiseModel; 2]) {
    golden.original_answer(context, ffn_answers(models[0]));
    golden.check_answer(context, ffn_answers(models[1]));
    let manifests = models.map(|model| model.cost_log_manifest());
    compare_sections(golden, context, &manifests[0], &manifests[1]);
    let last = models[0].num_layers() as usize - 1;
    for tokens in [[64, 40], [2748, 1024], [917, 0]] {
        let batch = FfnArchInput { tokens_per_group: (0..usize::from(models[0].num_dp_groups())).map(|group| tokens[group % 2]).collect() };
        let context = format!("{context} {tokens:?}");
        let section = |index: usize| [&manifests[0].sections[index], &manifests[1].sections[index]];
        compare_section(golden, &format!("{context} prologue"), section(0), |side, slots, scratch, inputs| models[side].prologue_cost_with_inputs(&batch, slots, scratch, inputs));
        compare_section(golden, &format!("{context} pre_attn"), section(1), |side, slots, scratch, inputs| models[side].pre_attn_cost_with_inputs(0, &batch, slots, scratch, inputs));
        compare_section(golden, &format!("{context} post_attn"), section(2), |side, slots, scratch, inputs| models[side].post_attn_cost_with_inputs(0, &batch, slots, scratch, inputs));
        compare_section(golden, &format!("{context} last post_attn"), section(3), |side, slots, scratch, inputs| models[side].post_attn_cost_with_inputs(last, &batch, slots, scratch, inputs));
        compare_section(golden, &format!("{context} epilogue"), section(4), |side, slots, scratch, inputs| models[side].epilogue_cost_with_inputs(&batch, slots, scratch, inputs));
    }
}

/// One round trip of a layer: post_attn (FFN side) and attention.
#[test]
#[ignore = "计时，用 --release"]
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
    let ffn = ffn_pair(true, 4, 8, false, &bridge).map(|model| median(&mut || { std::hint::black_box(model.post_attn_cost(0, &ffn_batch, &mut slots, &mut scratch)); }));
    let attention_batch = AttnArchInput { groups: batches()[2].1[..1].to_vec() };
    let attention = attention_pair(true, 4, &bridge).map(|model| median(&mut || { std::hint::black_box(model.attn_cost(0, &attention_batch, &mut slots, &mut scratch)); }));
    println!("AFD fp8 tp4 ep8：post_attn 原 {:.2} us，DSL {:.2} us；attn 原 {:.2} us，DSL {:.2} us", ffn[0], ffn[1], attention[0], attention[1]);
}

/// Bytes an AFD pair moves per token at attention TP4: the attention output one way, the next layer's QKV back, and the KV cache.
#[test]
fn afd_transfers_match_hand_counted_bytes() {
    let bridge = PerfApiBridge::structure_only();
    let (attn_tp_size, ep_size, nvl_num_gpu, gpu_name) = (4, 8, 8, GPU.to_string());
    let attention = |model: &MoeModelCfg| {
        let parallel = qwen3_moe_config::Qwen3AttnParallel { attn_tp_size, gpu_name: gpu_name.clone() };
        let attention = layerwise::build_attention("qwen".into(), model, &parallel, &bridge).unwrap();
        (attention.attn_to_ffn_bytes_per_token(), attention.kv_cache_layout().per_token_bytes())
    };
    // The formulas of moesim-rs standard_moe.rs. Qwen3-235B: 64 query heads, 4 KV heads, head_dim 128, 94 layers.
    let bf16 = model(false);
    // 64 * 128 = 8192 output elements; KV (4 + 4) * 128 = 1024 elements on 94 layers.
    assert_eq!(attention(&bf16), (16_384, 192_512));
    let parallel = qwen3_moe_config::Qwen3FfnMoeParallel { attn_tp_size, ep_size, nvl_num_gpu, gpu_name: gpu_name.clone() };
    let ffn = layerwise::build_ffn_bf16("qwen".into(), &bf16, &parallel, &uniform(&bf16), &bridge).unwrap();
    // 64 * 128 + 2 * 4 * 128 = 9216 QKV elements.
    assert_eq!(ffn.ffn_to_attn_bytes_per_token(), 18_432);

    let fp8 = model(true);
    assert_eq!(attention(&fp8), (8_192, 96_256));
    let parallel = qwen3_moe_config::Qwen3Fp8FfnMoeParallel { attn_tp_size, ep_size, nvl_num_gpu, gpu_name };
    let ffn = layerwise::build_ffn_fp8("qwen".into(), &fp8, &parallel, &uniform(&fp8), &bridge).unwrap();
    assert_eq!(ffn.ffn_to_attn_bytes_per_token(), 9_216);
}
