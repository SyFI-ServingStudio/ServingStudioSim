//! 对照原 arch：公开 preset 的部署，加几个只为边界情况的部署。

use std::path::Path;

use super::*;
use crate::arch::build::resolve_routing_source;
use crate::arch::contract::{ArchGroupInput, AttnArchInput, AttnLayerwiseModel, FfnArchInput, FfnLayerwiseModel, IterwiseUnifiedModel};
use crate::arch::moe_model_cfg::MoeModelCfg;
use crate::arch::{qwen3_attn_layerwise, qwen3_ffn_moe_layerwise, qwen3_fp8_ffn_moe_layerwise, qwen3_moe_dp_attn_ep_ffn, qwen3_moe_fp8_dp_attn_ep_ffn, qwen3_vllm_moe_dp_attn_ep_ffn};
use crate::arch::config::RoutingKind;
use crate::timing::routing::RoutingDistribution;
use crate::timing::{CostManifestSection, CostTree, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::model::arch_comparison::{assert_same, assert_same_kernels, assert_same_manifests, exact_section_totals, contexts, group, hub_file, iteration, median_eval_us, missing_profile_rows, Evaluated};
use crate::unison::model::iterwise::UnisonIterwiseModel;

const GPU: &str = "NVIDIA H200";
const POPULARITY: &str = "c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/qwen3_235b_thinking_fp8/vllm/ctx8k_out1k/capture/20260803/popularity.json";

fn model(fp8: bool) -> MoeModelCfg {
    let file = if fp8 { "qwen3_235b_fp8.json" } else { "qwen3_235b.json" };
    MoeModelCfg::from_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config").join(file)).unwrap().with_fp8(fp8)
}

fn uniform(model: &MoeModelCfg) -> RoutingDistribution {
    RoutingDistribution::uniform(model.num_experts.get())
}

/// 公开 preset 的 popularity 路由。
fn popularity(model: &MoeModelCfg, ep_size: u16) -> RoutingDistribution {
    resolve_routing_source(RoutingKind::Popularity, None, model.num_experts.get(), ep_size, model.num_layers, model.top_k, Some(&hub_file(POPULARITY))).unwrap()
}

// ───────────────────────── 整迭代 ─────────────────────────

#[derive(Clone, Copy, PartialEq, Debug)]
enum Flavor {
    Bf16,
    Fp8,
    Vllm,
}

/// (哪一种, attn_tp, ep, hp, nvl)。
const DEPLOYMENTS: [(Flavor, u16, u16, u16, u16); 9] = [
    (Flavor::Bf16, 4, 8, 1, 8),
    (Flavor::Bf16, 4, 32, 1, 8),
    (Flavor::Fp8, 1, 4, 1, 4),
    (Flavor::Fp8, 4, 4, 1, 4),
    (Flavor::Fp8, 1, 8, 1, 8),
    (Flavor::Fp8, 2, 8, 1, 8),
    (Flavor::Fp8, 4, 8, 1, 8),
    // 不在 preset 里：hp>1、跨 NVLink 域。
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
                    let parallel = $original::$parallel { attn_tp_size, ep_size, hp_size, nvl_num_gpu, gpu_name };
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

/// 融合 all-reduce 的行数上限两侧（vLLM 的部署只有一个组）。
fn batches_around_the_fused_limit() -> Vec<(String, Vec<ArchGroupInput>)> {
    let limit = {
        let model = model(true);
        let parallel = qwen3_vllm_moe_dp_attn_ep_ffn::Qwen3VllmMoeParallel { attn_tp_size: 4, ep_size: 4, hp_size: 1, nvl_num_gpu: 4, gpu_name: GPU.into() };
        qwen3_vllm_moe_dp_attn_ep_ffn::resolve_configs(&qwen3_vllm_moe_dp_attn_ep_ffn::build_configs(&model, &parallel, &uniform(&model))).moe_combine_max_fused_tokens
    };
    [limit - 1, limit, limit + 1].map(|tokens| (format!("{tokens} 行（上限 {limit}）"), vec![group(&[(0, tokens - 5)], &contexts(5, 3000))])).to_vec()
}

#[test]
fn iterwise_kernels_and_layouts_match_original_arch() {
    for Pair { name, before, tree, after } in pairs(false, &PerfApiBridge::structure_only()) {
        assert_same_kernels(&name, &tree, after.forward.tree());
        assert_eq!(format!("{:?}", before.kv_cache_layout()), format!("{:?}", after.kv_cache_layout()), "{name}");
        assert_eq!((before.gpus_per_replica(), before.num_attn_dp_groups(), before.num_attn_shards()),
            (after.gpus_per_replica(), after.num_attn_dp_groups(), after.num_attn_shards()), "{name}");
    }
}

#[test]
#[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的 popularity"]
fn qwen3_moe_metrics_match_original_arch() {
    for Pair { name, before, tree, after } in pairs(true, &PerfApiBridge::new().unwrap()) {
        let mut batches: Vec<(String, Vec<ArchGroupInput>)> = batches().into_iter().map(|(batch_name, groups)| (batch_name.to_string(), groups)).collect();
        if before.num_attn_dp_groups() == 1 {
            batches.extend(batches_around_the_fused_limit());
        }
        for (batch_name, groups) in batches {
            let batch = iteration(before.num_attn_dp_groups(), &groups);
            let idle = assert_same(&format!("{name} {batch_name}"), &Evaluated::iterwise(&*before, tree.clone(), &batch), &Evaluated::iterwise(&after, after.forward.tree().clone(), &batch));
            assert!(idle.is_empty(), "{name} {batch_name}: 没执行的 slot 记的 Input 不同：{idle:?}");
        }
    }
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

/// (fp8, attn_tp)。
const ATTENTION_DEPLOYMENTS: [(bool, u16); 5] = [(false, 2), (false, 4), (true, 2), (true, 4), (true, 1)];
/// (fp8, attn_tp, ep)。
const FFN_DEPLOYMENTS: [(bool, u16, u16); 6] = [(false, 4, 8), (true, 2, 8), (true, 4, 8), (true, 4, 4), (true, 1, 4), (false, 4, 4)];

fn attention_pair(fp8: bool, attn_tp_size: u16, bridge: &PerfApiBridge) -> [Box<dyn AttnLayerwiseModel>; 2] {
    let (model, parallel) = (model(fp8), qwen3_attn_layerwise::Qwen3AttnParallel { attn_tp_size, gpu_name: GPU.into() });
    let configs = qwen3_attn_layerwise::build_configs(&model, &parallel);
    [Box::new(qwen3_attn_layerwise::build("qwen".into(), qwen3_attn_layerwise::resolve_configs(&configs), bridge).unwrap()),
        Box::new(layerwise::build_attention("qwen".into(), &model, &parallel, bridge).unwrap())]
}

/// 随机路由（公开 preset 用 seed 1）或均匀路由。
fn ffn_pair(fp8: bool, attn_tp_size: u16, ep_size: u16, random_routing: bool, bridge: &PerfApiBridge) -> [Box<dyn FfnLayerwiseModel>; 2] {
    let model = model(fp8);
    let routing = if random_routing { RoutingDistribution::random(model.num_experts.get(), 1) } else { uniform(&model) };
    let (nvl_num_gpu, gpu_name) = (ep_size, GPU.to_string());
    macro_rules! pair {
        ($original:ident, $parallel:ident, $build:ident) => {{
            let parallel = $original::$parallel { attn_tp_size, ep_size, nvl_num_gpu, gpu_name };
            let configs = $original::build_configs(&model, &parallel, &routing);
            [Box::new($original::build("qwen".into(), $original::resolve_configs(&configs), bridge).unwrap()), Box::new(layerwise::$build("qwen".into(), &model, &parallel, &routing, bridge).unwrap())]
        }};
    }
    if fp8 { pair!(qwen3_fp8_ffn_moe_layerwise, Qwen3Fp8FfnMoeParallel, build_ffn_fp8) } else { pair!(qwen3_ffn_moe_layerwise, Qwen3FfnMoeParallel, build_ffn_bf16) }
}

#[test]
fn layerwise_kernels_and_transfers_match_original_arch() {
    let bridge = PerfApiBridge::structure_only();
    for (fp8, tp) in ATTENTION_DEPLOYMENTS {
        let [before, after] = attention_pair(fp8, tp, &bridge);
        let facts = |model: &dyn AttnLayerwiseModel| format!("{} {} {} {} {} {:?}", model.num_layers(), model.gpus_per_replica(), model.num_attn_dp_groups(), model.num_attn_shards(),
            model.attn_to_ffn_bytes_per_token(), model.kv_cache_layout());
        assert_eq!(facts(&*before), facts(&*after), "fp8={fp8} tp{tp}");
        assert_same_manifests(&format!("attn fp8={fp8} tp{tp}"), &before.cost_log_manifest(), &after.cost_log_manifest());
    }
    for (fp8, tp, ep) in FFN_DEPLOYMENTS {
        let [before, after] = ffn_pair(fp8, tp, ep, false, &bridge);
        let facts = |model: &dyn FfnLayerwiseModel| (model.num_layers(), model.gpus_per_replica(), model.num_dp_groups(), model.ffn_to_attn_bytes_per_token());
        assert_eq!(facts(&*before), facts(&*after), "fp8={fp8} tp{tp} ep{ep}");
        assert_same_manifests(&format!("ffn fp8={fp8} tp{tp} ep{ep}"), &before.cost_log_manifest(), &after.cost_log_manifest());
    }
}

/// 两边逐 slot 同序：slot 和 Input 逐位相等；总和按各自的树用 f64 汇总，差 ≤1e-13（两边 Sum 的嵌套不同，f32 总和可以差末位舍入，差几个 ULP 打印出来）。
fn assert_same_evaluation(context: &str, sections: [&CostManifestSection; 2], eval: impl Fn(usize, &mut Vec<LeafMetrics>, &mut Vec<LeafMetrics>, &mut Vec<SlotInput>) -> LeafMetrics) {
    let [before, after] = [0, 1].map(|side| {
        // 预先放脏数据：求值必须自己清掉。
        let (mut slots, mut scratch, mut inputs) = (vec![LeafMetrics::ZERO; 3], Vec::new(), Vec::new());
        let total = eval(side, &mut slots, &mut scratch, &mut inputs);
        assert_eq!(slots.len(), inputs.len(), "{context}");
        let bits = |metrics: &LeafMetrics| [metrics.m.time_ms.to_bits(), metrics.m.flops.to_bits(), metrics.m.bytes.to_bits()];
        let rows: Vec<String> = slots.iter().zip(&inputs).enumerate().map(|(index, (metrics, input))| {
            format!("{} {:?} {:?} {}", sections[side].manifest.slots[index].kind, bits(metrics), metrics.backend_index, serde_json::to_string(input).unwrap())
        }).collect();
        let exact = exact_section_totals(&sections[side].manifest, &slots);
        (rows, bits(&total), total, exact)
    });
    assert_eq!(before.0, after.0, "{context} slot");
    let ulps = [0, 1, 2].map(|axis| before.1[axis].abs_diff(after.1[axis]));
    for axis in 0..3 {
        assert!((before.3[axis] - after.3[axis]).abs() <= 1e-13 * before.3[axis], "{context} f64 总和 {:?} vs {:?}", before.3, after.3);
        assert!(ulps[axis] <= 4, "{context} f32 总和差 {ulps:?} ULP");
    }
    println!("{context}: {} slots 逐位相同，f32 总和差 {ulps:?} ULP，time {:.6} ms flops {:.6e} bytes {:.6e}", before.0.len(), after.2.m.time_ms, after.2.m.flops, after.2.m.bytes);
}

#[test]
#[ignore = "需要 profile.db 和 Python perf_api"]
fn qwen3_layerwise_metrics_match_original_arch() {
    let bridge = PerfApiBridge::new().unwrap();
    for (fp8, tp) in ATTENTION_DEPLOYMENTS {
        let models = attention_pair(fp8, tp, &bridge);
        let manifests = models.each_ref().map(|model| model.cost_log_manifest());
        for (name, groups) in batches() {
            let batch = AttnArchInput { groups: groups[..1].to_vec() };
            for layer in [0, 93] {
                assert_same_evaluation(&format!("attn fp8={fp8} tp{tp} {name} 第 {layer} 层"), [&manifests[0].sections[0], &manifests[1].sections[0]],
                    |side, slots, scratch, inputs| models[side].attn_cost_with_inputs(layer, &batch, slots, scratch, inputs));
            }
        }
    }
    for (fp8, tp, ep) in FFN_DEPLOYMENTS {
        for random_routing in [false, true] {
            let missing = missing_profile_rows(|bridge| drop(ffn_pair(fp8, tp, ep, random_routing, bridge)));
            if !missing.is_empty() {
                println!("ffn fp8={fp8} tp{tp} ep{ep} random={random_routing}：缺行 {missing:?}，跳过数值对照");
                continue;
            }
            let models = ffn_pair(fp8, tp, ep, random_routing, &bridge);
            let manifests = models.each_ref().map(|model| model.cost_log_manifest());
            let last = models[0].num_layers() as usize - 1;
            for tokens in [[64, 40], [2748, 1024], [917, 0], [1, 3], [16384, 9000]] {
                let batch = FfnArchInput { tokens_per_group: (0..usize::from(ep / tp)).map(|group| tokens[group % 2]).collect() };
                let context = format!("ffn fp8={fp8} tp{tp} ep{ep} random={random_routing} {:?}", batch.tokens_per_group);
                let section = |index: usize| [&manifests[0].sections[index], &manifests[1].sections[index]];
                assert_same_evaluation(&format!("{context} prologue"), section(0), |side, slots, scratch, inputs| models[side].prologue_cost_with_inputs(&batch, slots, scratch, inputs));
                for layer in [0, 1] {
                    assert_same_evaluation(&format!("{context} pre_attn 第 {layer} 层"), section(1), |side, slots, scratch, inputs| models[side].pre_attn_cost_with_inputs(layer, &batch, slots, scratch, inputs));
                }
                for (index, layer) in [(2, 0), (2, last - 1), (3, last)] {
                    assert_same_evaluation(&format!("{context} post_attn 第 {layer} 层"), section(index), |side, slots, scratch, inputs| models[side].post_attn_cost_with_inputs(layer, &batch, slots, scratch, inputs));
                }
                assert_same_evaluation(&format!("{context} epilogue"), section(4), |side, slots, scratch, inputs| models[side].epilogue_cost_with_inputs(&batch, slots, scratch, inputs));
            }
        }
    }
}

/// 一层的一次来回：post_attn（FFN 侧）和 attention。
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
