//! Checks of the speculative deployments: both sides are built from the same selector values and evaluate the same batches; see
//! [`arch_comparison`](crate::unison::model::arch_comparison) for the rules.
//!
//! The one intended difference: the DSL does not record kernels the deployment never launches (f_b / g_b once merged, glue placeholders
//! when the fork's launches are listed one by one, launches a fused kernel replaces, the MoE main stream's second copy), while the golden
//! has them as zero slots. So slots that did not run are not compared.

use std::collections::BTreeSet;

use super::model::tests::{capture_sizes, corpus_path, demand, model_cfg};
use super::speculative::{build, Dflash2Deployment, UnisonGlm53FlashDflash2Model};
use super::moe::MoeExchange;
use crate::arch::build::glm53_flash_nvfp4_dflash2;
use crate::arch_selector::config::IterArchSel;
use crate::contract::{DsaCpChunk, DsaCpScope, DsaCpSegment, SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel};
use crate::unison::model::glm53_flash_dp_ep::config::Glm53FlashDpAttnEpParallel;
use crate::arch::glm53_flash_vllm_nvfp4_dflash2::Glm53FlashDflash2Model;
use crate::unison::model::dflash2_draft::{DraftAttention, DraftTopk};
use crate::timing::bridge::DType;
use crate::timing::{CostTree, PerfApiBridge};
use crate::unison::model::arch_comparison::{accepted, speculative_answers, without_weights, Evaluated};
use crate::unison::model::golden::Golden;
use crate::unison::config_constants::ConfigConstants;
use crate::unison::compile::LayerFolding;
use crate::unison::model::glm53_flash_config::KdaSpecVerify;

const GPU: &str = "NVIDIA B200";
const DP_SIZE: u16 = 8;
const MAX_MODEL_LEN: u32 = 1048576;

/// A deployment to check: the same values as selector fields and as the DSL's deployment.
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

/// The design tag: the public preset's four KDA group sizes, two MoE exchanges, two draft depths.
fn design_cases() -> Vec<Case> {
    let fixed = [1, 2, 4, 8].map(|kda_tp_gpus| design_case(kda_tp_gpus, MoeExchange::GatherScatter, 7, None));
    let others = [design_case(1, MoeExchange::MegaMoe, 7, None), design_case(4, MoeExchange::MegaMoe, 7, None), design_case(4, MoeExchange::GatherScatter, 3, None)];
    fixed.into_iter().chain(others).collect()
}

/// With the shapes for split chunks compiled.
fn context_parallel_cases() -> Vec<Case> {
    let scopes = [Some(DsaCpScope::Dsa), Some(DsaCpScope::Layer)];
    scopes.into_iter().flat_map(|scope| [1, 4].map(|kda_tp_gpus| design_case(kda_tp_gpus, MoeExchange::GatherScatter, 7, scope))).collect()
}

/// The fork tag and a few of its switches.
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

/// The selector: the defaults plus `overrides`.
fn selector(tag: &str, overrides: &serde_json::Value, uses_corpus: bool) -> IterArchSel {
    let config = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash_nvfp4.json");
    let mut fields = serde_json::json!({
        "type": tag, "model_config": config, "fp8": false, "ep_size": DP_SIZE, "max_model_len": MAX_MODEL_LEN, "cudagraph_capture_sizes": capture_sizes(),
    });
    let map = fields.as_object_mut().unwrap();
    if uses_corpus {
        map.insert("routing".into(), "corpus".into());
        map.insert("token_corpus_file".into(), corpus_path().into());
    } else {
        map.insert("routing".into(), "uniform".into());
    }
    map.extend(overrides.as_object().unwrap().clone());
    serde_json::from_value(fields).unwrap()
}

pub(super) fn build_unison(case: &Case, folding: LayerFolding, uses_corpus: bool, bridge: &PerfApiBridge) -> UnisonGlm53FlashDflash2Model {
    let model = model_cfg("glm53_flash_nvfp4");
    let mut parallel = Glm53FlashDpAttnEpParallel::new(DP_SIZE, MAX_MODEL_LEN, GPU.into(), capture_sizes(), Default::default());
    parallel.kernel_path.mla_layout_copies = false;
    // A request's rows are consecutive tokens, so expert demand is counted over that many rows together.
    let demand = demand(&model, case.deployment.draft_tokens + 1, uses_corpus);
    build("glm".to_string(), &model, &parallel, &case.deployment, &demand, &ConfigConstants::default(), folding, bridge).unwrap()
}

pub(super) fn build_original(case: &Case, uses_corpus: bool, bridge: &PerfApiBridge) -> Glm53FlashDflash2Model {
    glm53_flash_nvfp4_dflash2(&selector(case.tag, &case.selector, uses_corpus), GPU, "glm", bridge).unwrap()
}

/// Decode requests are (context, accepted rows).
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

/// `count` decodes whose contexts start at `first` and grow by `step`, with accepted rows cycling through 1..=width.
fn decodes(width: u32, count: u32, first: u32, step: u32) -> Vec<(u32, u32)> {
    (0..count).map(|request| (first + step * request, 1 + request % width)).collect()
}

/// `pattern` fills the ranks in order, repeated as needed.
fn iteration(width: u32, pattern: &[SpeculativeArchGroupInput]) -> SpeculativeArchInput {
    let groups: Vec<SpeculativeArchGroupInput> = (0..usize::from(DP_SIZE)).map(|index| pattern[index % pattern.len()].clone()).collect();
    SpeculativeArchInput { draft_tokens: width - 1, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, dsa_cp: Vec::new() }
}

/// Pure decode, pure prefill, mixed, empty ranks, one-token appends, contexts short enough to skip the indexer, and both sides of each row
/// threshold.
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
        // Requests that append one token to a prefix join the decodes and get width rows; a context shorter than width counts as width.
        ("append_1_pure_decode".into(), iteration(width, &[rank(vec![(6000, 1), (900, 1)], decodes(10, 4000, 97)), rank(vec![(2, 1)], vec![])])),
        ("append_1_with_prefill".into(), iteration(width, &[rank(vec![(6000, 1), (0, 1500)], decodes(10, 4000, 97)), rank(vec![(3000, 1)], vec![])])),
        // No context exceeds index_topk: a full graph replay still runs the indexer, eager skips it.
        ("short_decode_replay".into(), iteration(width, &[rank(vec![], decodes(40, 300, 41)), rank(vec![], vec![])])),
        ("short_decode_eager".into(), iteration(width, &[rank(vec![], decodes(1, 9000, 0)), rank(vec![(0, 700)], decodes(40, 300, 41)), rank(vec![], decodes(30, 300, 41))])),
        ("short_decode_long_prefill".into(), iteration(width, &[rank(vec![(0, 3000)], decodes(40, 300, 41)), rank(vec![], decodes(30, 300, 41))])),
        ("context_topk_edge".into(), iteration(width, &[rank(vec![(0, 100)], vec![(2048, 1)]), rank(vec![(0, 100)], vec![(2049, width)])])),
        ("one_request".into(), iteration(width, &[rank(vec![], decodes(1, 200000, 0)), rank(vec![], vec![]), rank(vec![], vec![]), rank(vec![], vec![]), rank(vec![], vec![]), rank(vec![], vec![]), rank(vec![], vec![]), rank(vec![], vec![])])),
    ];
    // Request counts on both sides of the thresholds: cooperative top-k 64 rows, one wave of SMs (about 148 rows), the shared expert's aux
    // stream 256 rows, draft attention 16 requests, draft top-k 560 rows, the largest graph capture size 2048 rows.
    let threshold_requests: BTreeSet<u32> = [64 / width, 148 / width, 256 / width, 15, 560 / (width - 1), 2048 / width].into_iter().flat_map(|count| [count, count + 1]).collect();
    batches.extend(threshold_requests.into_iter().map(|count| (format!("decode_{count}_requests"), iteration(width, &[rank(vec![], decodes(count, 5000, 257)), rank(vec![], decodes(2, 30000, 1000))]))));
    batches
}

/// Splits chunk pair_index of the root as `split` says, in (rank, tokens).
fn split_chunk(batch: &SpeculativeArchInput, owner: u16, pair_index: u32, scope: DsaCpScope, broadcast_prefix_tokens: u32, split: &[(u16, u32)]) -> DsaCpChunk {
    let mut next = batch.groups[usize::from(owner)].prefill_chunk_pairs[pair_index as usize].0;
    let segments = split.iter().map(|&(rank, tokens)| {
        next += tokens;
        DsaCpSegment { rank, prefix: next - tokens, tokens }
    }).collect();
    DsaCpChunk { owner, pair_index, segments, broadcast_prefix_tokens, scope }
}

/// One and several roots, a root that runs none of its chunk, a one-token segment, prefix broadcast, mixes with plain prefill / decode /
/// empty ranks, both scopes together.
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
        // The root runs none of the chunk and the last segment is not on it. It needs another request, because the golden's side cannot
        // evaluate a rank with no DSA work.
        add("owner_free", one_owner(vec![(30001, 3000)], decodes(1, 9000, 0)), &[(0, 0, 30001, vec![(1, 1500), (3, 1499), (6, 1)])]);
        // Two roots, one of which also has a plain chunk and a one-token append.
        add("two_owners", iteration(width, &[rank(vec![(512, 700), (40000, 4000), (6000, 1)], decodes(4, 9000, 97)), rank(vec![], decodes(9, 4000, 97)), rank(vec![(0, 4003)], vec![]), idle()]),
            &[(6, 0, 0, vec![(4, 2000), (5, 1003), (6, 1000)]), (0, 1, 40000, vec![(0, 1000), (1, 1000), (2, 1000), (7, 1000)])]);
        // Two chunks on one root; a chunk whose segments all stay on its root exchanges nothing.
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

fn evaluate(model: &dyn SpeculativeUnifiedModel, tree: &CostTree, batch: &SpeculativeArchInput) -> Evaluated {
    Evaluated::new(tree.clone(), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(batch, slots, scratch, inputs))
}

/// Without profile.db: the golden has every (kind, config) group of the DSL; KV layout and the speculative interface's answers match; both
/// reject invalid batches.
#[test]
fn structure_and_interface_match_original_arch() {
    let mut golden = Golden::open("glm53_flash_dp_ep/speculative_structure_and_interface_match_original_arch");
    let bridge = PerfApiBridge::structure_only();
    for case in fork_cases().into_iter().chain(design_cases()).chain(context_parallel_cases()) {
        let before = build_original(&case, false, &bridge);
        for folding in [LayerFolding::AdjacentIdentical, LayerFolding::AllIdentical] {
            let after = build_unison(&case, folding, false, &bridge);
            check_interface(&mut golden, &case.name, &before, &after, case.deployment.draft_tokens + 1);
        }
    }
    golden.finish();
}

fn check_interface(golden: &mut Golden, name: &str, before: &Glm53FlashDflash2Model, after: &UnisonGlm53FlashDflash2Model, width: u32) {
    golden.original_kernels(name, &before.cost_tree());
    golden.check_no_other_kernels(name, after.forward_program().tree());
    golden.original_answer(name, without_weights(speculative_answers(before)));
    golden.check_answer(name, without_weights(speculative_answers(after)));

    let valid = iteration(width, &[rank(width, vec![(0, 100)], decodes(width, 3, 500, 7))]);
    let changed = |change: &dyn Fn(&mut SpeculativeArchInput)| {
        let mut batch = valid.clone();
        change(&mut batch);
        batch
    };
    let cases = [
        ("合法", valid.clone(), true),
        // Near the maximum context the verify window is shortened, which is rejected.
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
    for (what, batch, accepted) in &cases {
        assert_eq!(after.check_input(batch).is_ok(), *accepted, "{name} {what}");
    }
    // Only the compiled scope is accepted.
    let scopes = [DsaCpScope::Dsa, DsaCpScope::Layer].map(|scope| changed(&|batch| batch.dsa_cp = vec![split_chunk(batch, 0, 0, scope, 0, &[(0, 50), (1, 50)])]));
    let inputs: Vec<_> = cases.into_iter().map(|(_, batch, _)| batch).chain(scopes).collect();
    let context = format!("{name} check_input");
    golden.original_answer(&context, accepted(&inputs, |input| before.check_input(input)));
    golden.check_answer(&context, accepted(&inputs, |input| after.check_input(input)));
}

fn compare_cases(golden_name: &str, cases: Vec<Case>) {
    let mut golden = Golden::open(&format!("glm53_flash_dp_ep/{golden_name}")).ignoring_idle_slots();
    let bridge = PerfApiBridge::new().unwrap();
    for case in cases {
        let width = case.deployment.draft_tokens + 1;
        let mut named_batches = batches(width);
        if let Some(scope) = case.deployment.context_parallel {
            named_batches.extend(context_parallel_batches(width, scope == DsaCpScope::Layer));
        }
        let rank_loads = [
            (vec![(0, 3000), (900, 1)], vec![(20000, 1500)], vec![5000, 90000]), (vec![], vec![(0, 1)], vec![]), (vec![], vec![], vec![7000]), (vec![], vec![], vec![]),
        ];
        let rank_times = |model: &dyn SpeculativeUnifiedModel| rank_loads.iter()
            .map(|(pairs, segments, contexts)| model.dsa_rank_time_ms(pairs, segments, contexts)).collect::<Vec<_>>();
        let splits_chunks = case.deployment.context_parallel.is_some();
        let before = build_original(&case, true, &bridge);
        let before_tree = before.cost_tree();
        for (batch_name, batch) in &named_batches {
            golden.original(&format!("{} {batch_name}", case.name), &evaluate(&before, &before_tree, batch));
        }
        let rank_time_context = format!("{} dsa_rank_time_ms", case.name);
        if splits_chunks {
            golden.original_times(&rank_time_context, &rank_times(&before));
        }
        for folding in [LayerFolding::AllIdentical, LayerFolding::AdjacentIdentical] {
            let after = build_unison(&case, folding, true, &bridge);
            for (batch_name, batch) in &named_batches {
                golden.check(&format!("{} {batch_name}", case.name), &evaluate(&after, after.forward_program().tree(), batch));
            }
            if splits_chunks {
                golden.check_times(&rank_time_context, &rank_times(&after));
            }
        }
    }
    golden.finish();
}

#[test]
#[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib dflash2_fork_metrics -- --ignored"]
fn dflash2_fork_metrics_match_original_arch() {
    compare_cases("dflash2_fork_metrics_match_original_arch", fork_cases());
}

#[test]
#[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib dflash2_design_metrics -- --ignored"]
fn dflash2_design_metrics_match_original_arch() {
    compare_cases("dflash2_design_metrics_match_original_arch", design_cases());
}

#[test]
#[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib dflash2_context_parallel_metrics -- --ignored"]
fn dflash2_context_parallel_metrics_match_original_arch() {
    compare_cases("dflash2_context_parallel_metrics_match_original_arch", context_parallel_cases());
}

/// Time of one evaluation (including turning the scheduler's input into a batch): both sides run in turn, median of each. Prints only,
/// judges nothing.
#[test]
#[ignore = "需要 profile.db，用 release 跑：PYTHONPATH=<worktree> cargo test --release --lib dflash2_eval_time -- --ignored --nocapture"]
fn dflash2_eval_time() {
    let bridge = PerfApiBridge::new().unwrap();
    let fork = fork_cases().swap_remove(0);
    for case in [fork, design_case(1, MoeExchange::GatherScatter, 7, None), design_case(4, MoeExchange::GatherScatter, 7, None), design_case(4, MoeExchange::MegaMoe, 7, None),
        design_case(4, MoeExchange::GatherScatter, 7, Some(DsaCpScope::Layer))] {
        let (before, after) = (build_original(&case, true, &bridge), build_unison(&case, LayerFolding::AllIdentical, true, &bridge));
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
