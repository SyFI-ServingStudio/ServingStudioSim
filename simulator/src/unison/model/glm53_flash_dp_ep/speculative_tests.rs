//! 投机部署对照原 arch（`arch/glm53_flash_vllm_nvfp4_dflash2.rs`）：两边用同一个 selector 的取值构建，同一批次各算一次。
//!
//! 两边的层折叠和 slot 名不同，按 (L1 kind, config 的值，含 backend) 分组比较：
//! - 每组的 time / flops / bytes 总量（乘上外层 Scale）严格相等；
//! - 每组里发射了的 slot 的 Input 和次数逐个相同；
//! - 迭代总和相等（两棵树的 f32 累加顺序不同，只差舍入）。
//!
//! 有意的差异只有一种：原 arch 把部署里根本不发射的 kernel 也铸成恒为零的 slot（合并之后的 f_b / g_b、fork 逐个列出 glue 时的
//! 占位、融合 kernel 代替掉的那几次、MoE 主 stream 编了两份），DSL 不录。只存在于原 arch 的组必须全部为零，否则报错。

use std::collections::{BTreeMap, BTreeSet};

use super::model::tests::{capture_sizes, close, corpus_path, model_cfg, slot_keys, slot_multipliers};
use super::speculative::{build, Dflash2Deployment, UnisonGlm53FlashDflash2Model};
use super::moe::MoeExchange;
use crate::arch::build::glm53_flash_nvfp4_dflash2;
use crate::arch::config::IterArchSel;
use crate::arch::contract::{DsaCpChunk, DsaCpScope, DsaCpSegment, SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel};
use crate::arch::glm53_flash_vllm_fp8_dp_attn_ep_moe::Glm53FlashDpAttnEpParallel;
use crate::arch::glm53_flash_vllm_nvfp4_dflash2::Glm53FlashDflash2Model;
use crate::arch::glm53_vllm_nvfp4_dsa_moe_dflash2::{DraftAttention, DraftTopk};
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::routing::RoutingDistribution;
use crate::timing::{CostTree, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::compile::LayerFolding;
use crate::worklet::KdaSpecVerify;

const GPU: &str = "NVIDIA B200";
const DP_SIZE: u16 = 8;
const MAX_MODEL_LEN: u32 = 1048576;

/// 一个要对照的部署：同一组取值，原 arch 的 selector 参数和 DSL 的部署描述。
pub(super) struct Case {
    pub(super) name: String,
    pub(super) tag: &'static str,
    pub(super) selector: serde_json::Value,
    pub(super) deployment: Dflash2Deployment,
}

const FORK_TAG: &str = "glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2";
const DESIGN_TAG: &str = "glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2";

fn design_case(kda_tp_gpus: u32, exchange: MoeExchange, draft_tokens: u32, context_parallel: Option<DsaCpScope>) -> Case {
    let exchange_name = match exchange {
        MoeExchange::GatherScatter => "fixed_pattern",
        MoeExchange::MegaMoe => "mega_moe",
    };
    Case {
        name: format!("design_kda_tp{kda_tp_gpus}_{exchange_name}_k{draft_tokens}{}", match context_parallel {
            None => "",
            Some(DsaCpScope::Dsa) => "_dsa_cp",
            Some(DsaCpScope::Layer) => "_layer_cp",
        }),
        tag: DESIGN_TAG,
        selector: serde_json::json!({"kda_tp_gpus": kda_tp_gpus, "expert_exchange": exchange_name, "draft_tokens": draft_tokens,
            "dsa_context_parallel": context_parallel.is_some(), "layer_context_parallel": context_parallel == Some(DsaCpScope::Layer)}),
        deployment: Dflash2Deployment { context_parallel, ..Dflash2Deployment::fused_design(draft_tokens, kda_tp_gpus, exchange) },
    }
}

/// 设计标签：public preset 的四个 KDA 组大小，两种 MoE 交换，两种 draft 深度。
fn design_cases() -> Vec<Case> {
    let fixed = [1, 2, 4, 8].map(|kda_tp_gpus| design_case(kda_tp_gpus, MoeExchange::GatherScatter, 7, None));
    let others = [design_case(1, MoeExchange::MegaMoe, 7, None), design_case(4, MoeExchange::MegaMoe, 7, None), design_case(4, MoeExchange::GatherScatter, 3, None)];
    fixed.into_iter().chain(others).collect()
}

/// 编译了拆 chunk 的形状。
fn context_parallel_cases() -> Vec<Case> {
    let scopes = [Some(DsaCpScope::Dsa), Some(DsaCpScope::Layer)];
    scopes.into_iter().flat_map(|scope| [1, 4].map(|kda_tp_gpus| design_case(kda_tp_gpus, MoeExchange::GatherScatter, 7, scope))).collect()
}

/// fork 标签和它的几个开关。
fn fork_cases() -> Vec<Case> {
    let recoverssm = |state_dtype: DType| Dflash2Deployment { kda_verify: KdaSpecVerify::Recoverssm, kda_state_dtype: state_dtype, ..Dflash2Deployment::vllm_fork(7) };
    let mut fused_draft = Dflash2Deployment::vllm_fork(7);
    fused_draft.draft_chain.attention = DraftAttention::Fa4Fp8NosplitFrom16;
    fused_draft.draft_chain.topk = DraftTopk::ThresholdSmallRows;
    fused_draft.draft_chain.context_kv_store = true;
    fused_draft.draft_chain.qk_norm_rope_kv_write = true;
    fused_draft.draft_chain.conv_residual_norm = true;
    vec![
        Case { name: "fork_k7".into(), tag: FORK_TAG, selector: serde_json::json!({}), deployment: Dflash2Deployment::vllm_fork(7) },
        Case { name: "fork_k3".into(), tag: FORK_TAG, selector: serde_json::json!({"draft_tokens": 3}), deployment: Dflash2Deployment::vllm_fork(3) },
        Case { name: "recoverssm_fused_conv".into(), tag: FORK_TAG, selector: serde_json::json!({"kda_state_dtype": "bf16", "kda_spec_verify": "recoverssm"}), deployment: recoverssm(DType::Bf16) },
        Case { name: "recoverssm_separate_conv".into(), tag: FORK_TAG, selector: serde_json::json!({"kda_state_dtype": "fp32", "kda_spec_verify": "recoverssm"}), deployment: recoverssm(DType::Fp32) },
        Case { name: "merged_gate_up".into(), tag: FORK_TAG, selector: serde_json::json!({"kda_gate_b_merged": true}), deployment: Dflash2Deployment { kda_gate_up_merged: true, ..Dflash2Deployment::vllm_fork(7) } },
        Case {
            name: "fused_draft_chain".into(), tag: FORK_TAG,
            selector: serde_json::json!({"draft_attention": "fa4_fp8_nosplit_from16", "draft_topk": "threshold_small_rows", "draft_context_kv_store": true,
                "draft_qk_norm_rope_kv_write": true, "draft_conv_residual_norm": true}),
            deployment: fused_draft,
        },
    ]
}

/// 原 arch 的 selector：默认值加 overrides。没有路由 corpus 缓存时用 uniform（只够结构测试，数值测试会缺行）。
pub(super) fn selector(tag: &str, overrides: &serde_json::Value) -> IterArchSel {
    let config = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash_nvfp4.json");
    let mut fields = serde_json::json!({
        "type": tag, "model_config": config, "fp8": false, "ep_size": DP_SIZE, "max_model_len": MAX_MODEL_LEN, "cudagraph_capture_sizes": capture_sizes(),
    });
    let map = fields.as_object_mut().unwrap();
    if std::path::Path::new(&corpus_path()).exists() {
        map.insert("routing".into(), "corpus".into());
        map.insert("token_corpus_file".into(), corpus_path().into());
    } else {
        map.insert("routing".into(), "uniform".into());
    }
    map.extend(overrides.as_object().unwrap().clone());
    serde_json::from_value(fields).unwrap()
}

pub(super) fn build_unison(case: &Case, folding: LayerFolding, bridge: &PerfApiBridge) -> UnisonGlm53FlashDflash2Model {
    let model = model_cfg("glm53_flash_nvfp4");
    let mut parallel = Glm53FlashDpAttnEpParallel::new(DP_SIZE, MAX_MODEL_LEN, GPU.into(), capture_sizes(), Default::default());
    parallel.kernel_path.mla_layout_copies = false;
    // 一个请求的几行 token 连续，专家需求按这么多行一起统计。
    let demand = ExpertDemand::corpus(&corpus_path(), case.deployment.draft_tokens + 1, 0..model.num_moe_layers() as usize)
        .unwrap_or_else(|_| ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42));
    build("glm".to_string(), &model, &parallel, &case.deployment, &demand, &ConfigConstants::default(), folding, bridge).unwrap()
}

pub(super) fn build_original(case: &Case, bridge: &PerfApiBridge) -> Glm53FlashDflash2Model {
    glm53_flash_nvfp4_dflash2(&selector(case.tag, &case.selector), GPU, "glm", bridge).unwrap()
}

/// decode 请求 (上下文, 接受行数)。
fn rank(width: u32, prefill_chunk_pairs: Vec<(u32, u32)>, decodes: Vec<(u32, u32)>) -> SpeculativeArchGroupInput {
    let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|&(_, appended)| appended).sum();
    let decode_tokens = decodes.len() as u32 * width;
    let total_kv_len = prefill_chunk_pairs.iter().map(|&(prefix, appended)| prefix + appended).sum::<u32>() + decodes.iter().map(|&(context, _)| context).sum::<u32>();
    SpeculativeArchGroupInput {
        batch_tokens: prefill_tokens + decode_tokens,
        prefill_tokens,
        decode_tokens,
        prefill_chunk_pairs,
        decode_requests: decodes.into_iter().map(|(kv_len, committed_rows)| SpeculativeDecodeInput { kv_len, query_len: width, committed_rows }).collect(),
        total_kv_len,
    }
}

/// count 个 decode，上下文从 first 起每个多 step，接受 1..=width 行轮换。
fn decodes(width: u32, count: u32, first: u32, step: u32) -> Vec<(u32, u32)> {
    (0..count).map(|request| (first + step * request, 1 + request % width)).collect()
}

/// pattern 依次铺满各 rank（不够时循环）。
fn iteration(width: u32, pattern: &[SpeculativeArchGroupInput]) -> SpeculativeArchInput {
    let groups: Vec<SpeculativeArchGroupInput> = (0..usize::from(DP_SIZE)).map(|index| pattern[index % pattern.len()].clone()).collect();
    SpeculativeArchInput { draft_tokens: width - 1, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, dsa_cp: Vec::new() }
}

/// 纯 decode、纯 prefill、混合、空 rank、短 append、上下文短到跳过 indexer，以及各个行数阈值的两侧。
pub(super) fn batches(width: u32) -> Vec<(String, SpeculativeArchInput)> {
    let rank = |prefills: Vec<(u32, u32)>, requests: Vec<(u32, u32)>| rank(width, prefills, requests);
    let decodes = |count, first, step| decodes(width, count, first, step);
    let mut batches = vec![
        ("decode_balanced".to_string(), iteration(width, &[rank(vec![], decodes(5, 9000, 971))])),
        ("decode_unbalanced_idle".into(), iteration(width, &[rank(vec![], decodes(12, 9000, 971)), rank(vec![], decodes(1, 90000, 0)), rank(vec![], vec![]), rank(vec![], decodes(40, 3000, 797))])),
        ("decode_eager_large".into(), iteration(width, &[rank(vec![], decodes(300, 4000, 97)), rank(vec![], decodes(20, 60000, 331)), rank(vec![], vec![])])),
        ("prefill_only".into(), iteration(width, &[rank(vec![(0, 4096), (0, 1000)], vec![]), rank(vec![(20000, 2048)], vec![])])),
        ("prefill_one_rank".into(), iteration(width, &[rank(vec![(0, 8192)], vec![]), rank(vec![], vec![]), rank(vec![], vec![])])),
        ("mixed".into(), iteration(width, &[rank(vec![(20000, 200), (0, 3000)], decodes(20, 4000, 613)), rank(vec![], decodes(30, 7000, 353)), rank(vec![], vec![])])),
        ("prefill_fits_graph".into(), iteration(width, &[rank(vec![(0, 1000)], vec![]), rank(vec![(512, 300)], decodes(8, 700, 97))])),
        // 前缀后只追加 1 个 token 的请求并进 decode，补成 width 行；上下文比 width 还短的按 width 算。
        ("append_1_pure_decode".into(), iteration(width, &[rank(vec![(6000, 1), (900, 1)], decodes(10, 4000, 97)), rank(vec![(2, 1)], vec![])])),
        ("append_1_with_prefill".into(), iteration(width, &[rank(vec![(6000, 1), (0, 1500)], decodes(10, 4000, 97)), rank(vec![(3000, 1)], vec![])])),
        // 上下文都不超过 index_topk：重放整图时照样跑 indexer，eager 时跳过。
        ("short_decode_replay".into(), iteration(width, &[rank(vec![], decodes(40, 300, 41)), rank(vec![], vec![])])),
        ("short_decode_eager".into(), iteration(width, &[rank(vec![], decodes(1, 9000, 0)), rank(vec![(0, 700)], decodes(40, 300, 41)), rank(vec![], decodes(30, 300, 41))])),
        ("short_decode_long_prefill".into(), iteration(width, &[rank(vec![(0, 3000)], decodes(40, 300, 41)), rank(vec![], decodes(30, 300, 41))])),
        ("context_topk_edge".into(), iteration(width, &[rank(vec![(0, 100)], vec![(2048, 1)]), rank(vec![(0, 100)], vec![(2049, width)])])),
        ("one_request".into(), iteration(width, &[rank(vec![], decodes(1, 200000, 0)), rank(vec![], vec![]), rank(vec![], vec![]), rank(vec![], vec![]), rank(vec![], vec![]), rank(vec![], vec![]), rank(vec![], vec![]), rank(vec![], vec![])])),
    ];
    // 请求数在阈值两侧：cooperative top-k 64 行、一波 SM 数（148 行上下）、共享专家 aux stream 256 行、draft attention 16 个请求、
    // draft top-k 560 行、图的最大捕获尺寸 2048 行。
    let threshold_requests: BTreeSet<u32> = [64 / width, 148 / width, 256 / width, 15, 560 / (width - 1), 2048 / width].into_iter().flat_map(|count| [count, count + 1]).collect();
    batches.extend(threshold_requests.into_iter().map(|count| (format!("decode_{count}_requests"), iteration(width, &[rank(vec![], decodes(count, 5000, 257)), rank(vec![], decodes(2, 30000, 1000))]))));
    batches
}

/// 拆 chunk 的批次：root 上的第 pair_index 个 chunk 按 split 给的 (rank, token 数) 拆开。
fn split_chunk(batch: &SpeculativeArchInput, owner: u16, pair_index: u32, scope: DsaCpScope, broadcast_prefix_tokens: u32, split: &[(u16, u32)]) -> DsaCpChunk {
    let mut next = batch.groups[usize::from(owner)].prefill_chunk_pairs[pair_index as usize].0;
    let segments = split.iter().map(|&(rank, tokens)| {
        next += tokens;
        DsaCpSegment { rank, prefix: next - tokens, tokens }
    }).collect();
    DsaCpChunk { owner, pair_index, segments, broadcast_prefix_tokens, scope }
}

/// 一个和几个 root、root 不算自己的 chunk、一个 token 的段、前缀广播、与普通 prefill / decode / 空 rank 混合、两种范围混在一起。
fn context_parallel_batches(width: u32, layer_scope: bool) -> Vec<(String, SpeculativeArchInput)> {
    let rank = |prefills: Vec<(u32, u32)>, requests: Vec<(u32, u32)>| rank(width, prefills, requests);
    let decodes = |count, first, step| decodes(width, count, first, step);
    let even = |tokens: u32| (0..DP_SIZE).map(|rank| (rank, tokens / u32::from(DP_SIZE))).collect::<Vec<_>>();
    let idle = || rank(vec![], vec![]);
    let one_owner = |prefills, requests| iteration(width, &[rank(prefills, requests), idle(), idle(), idle(), idle(), idle(), idle(), idle()]);
    let mut batches = Vec::new();
    for scope in [DsaCpScope::Dsa, DsaCpScope::Layer].into_iter().take(if layer_scope { 2 } else { 1 }) {
        let mut add = |name: &str, mut batch: SpeculativeArchInput, chunks: &[(u16, u32, u32, Vec<(u16, u32)>)]| {
            batch.dsa_cp = chunks.iter().map(|(owner, pair, prefix, split)| split_chunk(&batch, *owner, *pair, scope, *prefix, split)).collect();
            batches.push((format!("{scope:?}_{name}"), batch));
        };
        add("alone", one_owner(vec![(100000, 8192)], vec![]), &[(0, 0, 100000, even(8192))]);
        add("fits_graph", one_owner(vec![(0, 1600)], vec![]), &[(0, 0, 0, even(1600))]);
        add("with_decodes", iteration(width, &[rank(vec![(60000, 4096)], decodes(6, 9000, 971)), rank(vec![], decodes(12, 5000, 331)), rank(vec![], decodes(3, 700, 11)), idle()]),
            &[(0, 0, 0, vec![(0, 100), (1, 500), (2, 1496), (3, 2000)])]);
        // root 自己不算；最后一段不在 root 上。root 要另有请求：一点 DSA 工作都不剩时原 arch 的 DSA worklet 直接 panic，没有可比的值。
        add("owner_free", one_owner(vec![(30001, 3000)], decodes(1, 9000, 0)), &[(0, 0, 30001, vec![(1, 1500), (3, 1499), (6, 1)])]);
        // 两个 root，其中一个还有普通 chunk 和追加一个 token 的请求。
        add("two_owners", iteration(width, &[rank(vec![(512, 700), (40000, 4000), (6000, 1)], decodes(4, 9000, 97)), rank(vec![], decodes(9, 4000, 97)), rank(vec![(0, 4003)], vec![]), idle()]),
            &[(6, 0, 0, vec![(4, 2000), (5, 1003), (6, 1000)]), (0, 1, 40000, vec![(0, 1000), (1, 1000), (2, 1000), (7, 1000)])]);
        // 同一个 root 两个 chunk；段全留在自己上面的 chunk 没有收发。
        add("two_chunks", one_owner(vec![(20000, 2000), (50000, 2000)], decodes(2, 3000, 5)), &[(0, 0, 20000, vec![(0, 1000), (1, 1000)]), (0, 1, 50000, vec![(2, 1500), (3, 500)])]);
        add("all_on_owner", one_owner(vec![(20000, 2000)], vec![]), &[(0, 0, 0, vec![(0, 2000)])]);
    }
    if layer_scope {
        let mut batch = iteration(width, &[rank(vec![(20000, 2000), (0, 3000)], decodes(2, 3000, 5)), idle()]);
        batch.dsa_cp = vec![split_chunk(&batch, 0, 0, DsaCpScope::Layer, 20000, &[(0, 1000), (1, 1000)]), split_chunk(&batch, 2, 1, DsaCpScope::Dsa, 0, &[(2, 1000), (3, 2000)])];
        batches.push(("both_scopes".into(), batch));
    }
    batches
}

struct Evaluated {
    slots: Vec<LeafMetrics>,
    inputs: Vec<SlotInput>,
    total: LeafMetrics,
}

fn evaluate(model: &dyn SpeculativeUnifiedModel, batch: &SpeculativeArchInput) -> Evaluated {
    let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
    let total = model.eval_speculative_iter_with_inputs(batch, &mut slots, &mut scratch, &mut inputs);
    Evaluated { slots, inputs, total }
}

/// 一组 (kind, config)：[time, flops, bytes] 总量，以及发射了的 slot 的 (Input → 次数)。
#[derive(Default, Debug, PartialEq)]
struct KernelGroup {
    totals: [f64; 3],
    launches: BTreeMap<String, u32>,
}

fn kernel_groups(tree: &CostTree, evaluated: &Evaluated) -> BTreeMap<String, KernelGroup> {
    let mut groups: BTreeMap<String, KernelGroup> = BTreeMap::new();
    for (slot, (key, multiplier)) in slot_keys(tree).into_iter().zip(slot_multipliers(tree)).enumerate() {
        let metrics = &evaluated.slots[slot].m;
        let group = groups.entry(key).or_default();
        let values = [metrics.time_ms, metrics.flops, metrics.bytes].map(f64::from);
        if multiplier == 0 || values == [0.0; 3] {
            continue;
        }
        group.totals.iter_mut().zip(values).for_each(|(total, value)| *total += f64::from(multiplier) * value);
        *group.launches.entry(serde_json::to_string(&evaluated.inputs[slot]).unwrap()).or_insert(0) += multiplier;
    }
    groups
}

/// 逐组比较一个批次；有差别时列出全部。
pub(super) fn compare(context: &str, before: &Glm53FlashDflash2Model, before_tree: &CostTree, after: &UnisonGlm53FlashDflash2Model, batch: &SpeculativeArchInput) {
    let (expected, actual) = (evaluate(before, batch), evaluate(after, batch));
    let after_tree = after.forward_program().tree();
    let (expected_groups, actual_groups) = (kernel_groups(before_tree, &expected), kernel_groups(after_tree, &actual));
    let idle = KernelGroup::default();
    let differences: Vec<String> = expected_groups.keys().chain(actual_groups.keys()).collect::<BTreeSet<_>>().into_iter()
        .filter_map(|key| match (expected_groups.get(key), actual_groups.get(key)) {
            (Some(expected), Some(actual)) if expected == actual => None,
            // 只在原 arch 里的组：恒为零的 slot。
            (Some(expected), None) if *expected == idle => None,
            (expected, actual) => Some(format!("{key}\n    原 {expected:?}\n    DSL {actual:?}")),
        })
        .collect();
    assert!(differences.is_empty(), "{context}: {} 组不同\n{}", differences.len(), differences.join("\n"));
    let (before_total, after_total) = (&expected.total.m, &actual.total.m);
    for (what, before_value, after_value) in [("time", before_total.time_ms, after_total.time_ms), ("flops", before_total.flops, after_total.flops), ("bytes", before_total.bytes, after_total.bytes)] {
        assert!(close(f64::from(before_value), f64::from(after_value)), "{context} 总 {what}：{before_value} vs {after_value}");
    }
    assert_eq!(expected.total.coverage, actual.total.coverage, "{context} 覆盖标记");
    println!("{context:62} slots {} → {}  time {:.4} / {:.4} ms  flops {:.4e}  bytes {:.4e}  coverage {:?}", before_tree.n_slots(), after_tree.n_slots(),
        before_total.time_ms, after_total.time_ms, after_total.flops, after_total.bytes, actual.total.coverage);
}

/// 不需要 profile.db：DSL 的每一组 (kind, config) 原 arch 都有且次数不更多；KV 布局、投机接口的事实相同；非法批次两边都拒绝。
#[test]
fn structure_and_interface_match_original_arch() {
    let bridge = PerfApiBridge::structure_only();
    for case in fork_cases().into_iter().chain(design_cases()).chain(context_parallel_cases()) {
        let before = build_original(&case, &bridge);
        for folding in [LayerFolding::AdjacentIdentical, LayerFolding::AllIdentical] {
            let after = build_unison(&case, folding, &bridge);
            check_interface(&case.name, &before, &after, case.deployment.draft_tokens + 1);
        }
    }
}

pub(super) fn check_interface(name: &str, before: &Glm53FlashDflash2Model, after: &UnisonGlm53FlashDflash2Model, width: u32) {
    let before_tree = before.cost_tree();
    let count = |tree: &CostTree| {
        let mut counts: BTreeMap<String, u32> = BTreeMap::new();
        slot_keys(tree).into_iter().zip(slot_multipliers(tree)).for_each(|(key, multiplier)| *counts.entry(key).or_insert(0) += multiplier);
        counts
    };
    let (expected, actual) = (count(&before_tree), count(after.forward_program().tree()));
    let extra: Vec<String> = actual.iter().filter(|(key, count)| expected.get(*key).is_none_or(|expected| expected < count))
        .map(|(key, count)| format!("  {:?} → {count}  {key}", expected.get(key))).collect();
    assert!(extra.is_empty(), "{name}: DSL 多出来的 kernel：\n{}", extra.join("\n"));
    println!("{name}: slots {} → {}", before_tree.n_slots(), after.forward_program().n_slots());
    assert_eq!(serde_json::to_string(&before.kv_cache_layout()).unwrap(), serde_json::to_string(&after.kv_cache_layout()).unwrap(), "{name} KV 布局");
    assert_eq!(before.max_model_len(), after.max_model_len());
    assert_eq!(before.gpus_per_replica(), after.gpus_per_replica());
    assert_eq!(before.num_attn_dp_groups(), after.num_attn_dp_groups());
    assert_eq!(before.num_attn_shards(), after.num_attn_shards());
    assert_eq!(before.drafting_slots_per_request(), after.drafting_slots_per_request());

    let valid = iteration(width, &[rank(width, vec![(0, 100)], decodes(width, 3, 500, 7))]);
    let changed = |change: &dyn Fn(&mut SpeculativeArchInput)| {
        let mut batch = valid.clone();
        change(&mut batch);
        batch
    };
    let cases = [
        ("合法", valid.clone(), true),
        // 接近最大上下文时验证窗口被裁短：两边都不接受。
        ("验证行被裁短", changed(&|batch| {
            batch.groups[1].decode_requests[0].query_len = width - 1;
            batch.groups[1].decode_requests[0].committed_rows = 1;
            batch.groups[1].decode_tokens -= 1;
            batch.groups[1].batch_tokens -= 1;
            batch.tokens_per_source_rank[1] -= 1;
        }), false),
        ("上下文比验证行短", changed(&|batch| batch.groups[0].decode_requests[1].kv_len = width - 1), false),
        ("没有接受行", changed(&|batch| batch.groups[0].decode_requests[1].committed_rows = 0), false),
        ("接受行太多", changed(&|batch| batch.groups[0].decode_requests[1].committed_rows = width + 1), false),
        ("draft 数不同", changed(&|batch| batch.draft_tokens += 1), false),
        ("少一个组", changed(&|batch| { batch.groups.pop(); batch.tokens_per_source_rank.pop(); }), false),
        ("token 数不符", changed(&|batch| batch.groups[2].batch_tokens += 1), false),
        ("上下文超长", changed(&|batch| batch.groups[2].decode_requests[0].kv_len = MAX_MODEL_LEN + 1), false),
        ("拆开没有的 chunk", changed(&|batch| batch.dsa_cp = vec![DsaCpChunk { owner: 0, pair_index: 9, ..DsaCpChunk::default() }]), false),
        ("段不连续", changed(&|batch| {
            let mut chunk = split_chunk(batch, 0, 0, DsaCpScope::Dsa, 0, &[(0, 50), (1, 50)]);
            chunk.segments[1].prefix += 1;
            batch.dsa_cp = vec![chunk];
        }), false),
        ("段没盖满", changed(&|batch| batch.dsa_cp = vec![split_chunk(batch, 0, 0, DsaCpScope::Dsa, 0, &[(0, 50), (1, 49)])]), false),
        ("同一个 chunk 拆两次", changed(&|batch| batch.dsa_cp = vec![split_chunk(batch, 0, 0, DsaCpScope::Dsa, 0, &[(0, 50), (1, 50)]); 2]), false),
        ("空迭代", iteration(width, &[rank(width, vec![], vec![])]), false),
    ];
    for (what, batch, accepted) in cases {
        assert_eq!((before.check_input(&batch).is_ok(), after.check_input(&batch).is_ok()), (accepted, accepted), "{name} {what}");
    }
    let facts = |model: &dyn SpeculativeUnifiedModel| model.dsa_context_parallel()
        .map(|facts| (serde_json::to_string(&facts.copy_layout).unwrap(), facts.ranks, facts.layer_scope));
    let expected = facts(before);
    assert_eq!(expected, facts(after), "{name} context parallel");
    // 编译了哪种范围就只接受哪种。
    for scope in [DsaCpScope::Dsa, DsaCpScope::Layer] {
        let batch = changed(&|batch| batch.dsa_cp = vec![split_chunk(batch, 0, 0, scope, 0, &[(0, 50), (1, 50)])]);
        let accepted = expected.as_ref().is_some_and(|(_, _, layer_scope)| scope == DsaCpScope::Dsa || *layer_scope);
        assert_eq!((before.check_input(&batch).is_ok(), after.check_input(&batch).is_ok()), (accepted, accepted), "{name} {scope:?}");
    }
}

pub(super) fn compare_cases(cases: Vec<Case>, foldings: &[LayerFolding]) {
    let bridge = PerfApiBridge::new().unwrap();
    for case in cases {
        let before = build_original(&case, &bridge);
        let before_tree = before.cost_tree();
        for &folding in foldings {
            let after = build_unison(&case, folding, &bridge);
            for (batch_name, batch) in batches(case.deployment.draft_tokens + 1) {
                compare(&format!("{} {folding:?} {batch_name}", case.name), &before, &before_tree, &after, &batch);
            }
            let Some(scope) = case.deployment.context_parallel else { continue };
            for (batch_name, batch) in context_parallel_batches(case.deployment.draft_tokens + 1, scope == DsaCpScope::Layer) {
                compare(&format!("{} {folding:?} {batch_name}", case.name), &before, &before_tree, &after, &batch);
            }
            for (pairs, segments, contexts) in [
                (vec![(0, 3000), (900, 1)], vec![(20000, 1500)], vec![5000, 90000]), (vec![], vec![(0, 1)], vec![]), (vec![], vec![], vec![7000]), (vec![], vec![], vec![]),
            ] {
                let (expected, actual) = (before.dsa_rank_time_ms(&pairs, &segments, &contexts), after.dsa_rank_time_ms(&pairs, &segments, &contexts));
                assert!(close(expected, actual), "{} dsa_rank_time_ms {expected} vs {actual}", case.name);
            }
        }
    }
}

#[test]
#[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib dflash2_fork_metrics -- --ignored"]
fn dflash2_fork_metrics_match_original_arch() {
    compare_cases(fork_cases(), &[LayerFolding::AllIdentical, LayerFolding::AdjacentIdentical]);
}

#[test]
#[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib dflash2_design_metrics -- --ignored"]
fn dflash2_design_metrics_match_original_arch() {
    compare_cases(design_cases(), &[LayerFolding::AllIdentical, LayerFolding::AdjacentIdentical]);
}

#[test]
#[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib dflash2_context_parallel_metrics -- --ignored"]
fn dflash2_context_parallel_metrics_match_original_arch() {
    compare_cases(context_parallel_cases(), &[LayerFolding::AllIdentical, LayerFolding::AdjacentIdentical]);
}

/// 求值一次的耗时（含把调度输入变成批次），两边交替跑、各取中位数。只打印，不判断快慢。
#[test]
#[ignore = "需要 profile.db，用 release 跑：PYTHONPATH=<worktree> cargo test --release --lib dflash2_eval_time -- --ignored --nocapture"]
fn dflash2_eval_time() {
    let bridge = PerfApiBridge::new().unwrap();
    let fork = fork_cases().swap_remove(0);
    for case in [fork, design_case(1, MoeExchange::GatherScatter, 7, None), design_case(4, MoeExchange::GatherScatter, 7, None), design_case(4, MoeExchange::MegaMoe, 7, None),
        design_case(4, MoeExchange::GatherScatter, 7, Some(DsaCpScope::Layer))] {
        let (before, after) = (build_original(&case, &bridge), build_unison(&case, LayerFolding::AllIdentical, &bridge));
        let models: [&dyn SpeculativeUnifiedModel; 2] = [&before, &after];
        for (batch_name, batch) in batches(case.deployment.draft_tokens + 1).into_iter().filter(|(name, _)| ["decode_balanced", "mixed"].contains(&name.as_str())) {
            let mut times = [Vec::new(), Vec::new()];
            let (mut slots, mut scratch) = (Vec::new(), Vec::new());
            for _ in 0..501 {
                for (model, times) in models.iter().zip(&mut times) {
                    let start = std::time::Instant::now();
                    std::hint::black_box(model.eval_speculative_iter(&batch, &mut slots, &mut scratch));
                    times.push(start.elapsed().as_secs_f64() * 1e6);
                }
            }
            let [before_times, after_times] = times;
            let batch_times = (0..501).map(|_| {
                let start = std::time::Instant::now();
                std::hint::black_box(after.iteration_batch(&batch));
                start.elapsed().as_secs_f64() * 1e6
            }).collect();
            let median = [before_times, after_times, batch_times].map(|mut times: Vec<f64>| {
                times.sort_by(f64::total_cmp);
                times[times.len() / 2]
            });
            println!("{:40} {batch_name:16} slots {} → {}  eval 中位数 {:.1} → {:.1} us（其中构造批次 {:.1}）", case.name, before.cost_tree().n_slots(), after.forward_program().n_slots(), median[0], median[1], median[2]);
        }
    }
}
