//! Tests against the golden. Both models are built from the same expert demand and deployment parameters and evaluate the same batches.
//! By the rules in `arch_comparison`, the kernels that run match bit for bit and in count, and slots that did not run log the same Input.

use crate::arch::build::dflash2_draft_resolved;
use crate::arch_selector::routing::resolve_routing_source;
use crate::arch_selector::config::RoutingKind;
use crate::contract::{SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel};
use crate::unison::model::glm52::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::arch::glm52_vllm_nvfp4_dsa_moe as original;
use crate::unison::model::glm52::vllm_rules::Glm52VllmNvfp4DsaMoeParallel;
use crate::arch::glm53_vllm_nvfp4_dsa_moe_dflash2::{self as original_dflash2, Glm53VllmNvfp4DsaMoeDflash2Model};
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::PerfApiBridge;
use crate::unison::compile::LayerFolding;
use crate::unison::model::arch_comparison::{accepted, comparison_bridge, config_file, contexts, group, hub_file, iteration, iterwise_answers, median_eval_us, median_us, speculative_answers, Evaluated};
use crate::unison::model::golden::Golden;
use crate::unison::model::dflash2_draft::{Dflash2DraftChain, DraftAttention, DraftTopk};
use crate::unison::model::dflash2_draft::checkpoint::GLM53_DFLASH2;

use super::tensor_parallel::{self, Dflash2Deployment, MtpDeployment, UnisonGlm52TpModel};

pub(super) const GPU: &str = "NVIDIA B200";
const SNAPSHOT: &str = "c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c";
pub(super) const BODY_LAYERS: usize = 75;

pub(super) fn model_cfg() -> Glm52ModelCfg {
    Glm52ModelCfg::from_json(&config_file("glm52_nvfp4.json")).unwrap()
}

/// The deployment's expert routing evidence.
#[derive(Clone, Copy)]
pub(super) enum Routing {
    Popularity(&'static str),
    Corpus(&'static str),
    /// No capture: only the structure is compared.
    Uniform,
}

impl Routing {
    /// layers is a range of the 75 sparse body layers plus the MTP layer; group_size is the consecutive rows per request.
    pub(super) fn demand(self, layers: std::ops::Range<usize>, group_size: u32, rank_count: u16) -> ExpertDemand {
        let (kind, path) = match self {
            Routing::Corpus(path) => return ExpertDemand::corpus(&hub_file(&format!("{SNAPSHOT}/{path}")), group_size, layers).unwrap(),
            Routing::Popularity(path) => (RoutingKind::Popularity, Some(hub_file(&format!("{SNAPSHOT}/{path}")))),
            Routing::Uniform => (RoutingKind::Uniform, None),
        };
        let routing = resolve_routing_source(kind, None, 256, rank_count, BODY_LAYERS as u32, 8, path.as_deref()).unwrap();
        if layers.end <= BODY_LAYERS { ExpertDemand::popularity(&routing, layers.len() as u32) } else { ExpertDemand::popularity_summed(&routing) }
    }
}

fn parallel(rank_count: u16, max_model_len: u32) -> Glm52VllmNvfp4DsaMoeParallel {
    Glm52VllmNvfp4DsaMoeParallel { ep_size: rank_count, nvl_num_gpu: rank_count, max_model_len, gpu_name: GPU.to_string() }
}

// ───────────────────────── Without speculation ─────────────────────────

pub(super) const POPULARITY_LONG: &str = "glm52_nvfp4/vllm/c32_long/capture/20260824/popularity.json";
pub(super) const POPULARITY_DIVERSE: &str = "glm52_nvfp4/vllm/diverse_100/capture/20260830/popularity.json";

fn build_iterwise(rank_count: u16, max_model_len: u32, routing: Routing, bridge: &PerfApiBridge) -> (original::Glm52VllmNvfp4DsaMoeModel, UnisonGlm52TpModel) {
    let (model, parallel) = (model_cfg(), parallel(rank_count, max_model_len));
    let demand = routing.demand(0..BODY_LAYERS, 1, rank_count);
    let configs = original::build_configs(&model, &parallel, &demand, None, false, Glm52MtpMode::Off).unwrap();
    let before = original::build("glm".to_string(), original::resolve_configs(&configs), bridge).unwrap();
    (before, tensor_parallel::build("glm".to_string(), &model, &parallel, &demand, LayerFolding::AllIdentical, bridge).unwrap())
}

#[test]
fn tensor_parallel_structure_matches_original() {
    let mut golden = Golden::open("glm52/tensor_parallel_structure_matches_original");
    for (rank_count, max_model_len) in [(4, 8_192), (4, 1_048_576), (8, 131_072), (2, 65_536)] {
        let (before, after) = build_iterwise(rank_count, max_model_len, Routing::Uniform, &PerfApiBridge::structure_only());
        let context = format!("tp{rank_count} max_model_len={max_model_len}");
        golden.original_kernels(&context, &before.cost_tree());
        golden.check_kernels(&context, after.forward.tree());
        golden.original_answer(&context, iterwise_answers(&before));
        golden.check_answer(&context, iterwise_answers(&after));
    }
    golden.finish();
}

/// Prefills `(prefix, append)` on both sides of vLLM's 512 MB indexer logits budget (2^27 rows x keys): requests packed into one
/// launch, one request run in row slices, and a pack on each side of a sliced request.
pub(super) fn indexer_split_prefills(max_model_len: u32) -> Vec<(&'static str, Vec<(u32, u32)>)> {
    let cases = vec![
        ("indexer packs", vec![(3_000, 1_000), (900, 700), (4_000, 2_000)]),
        ("indexer packs twice", vec![(3_000, 1_000), (20_000, 2_000), (60_000, 1_500), (500, 300)]),
        ("indexer fills the budget", vec![(63_488, 2_048)]),
        ("indexer slices one request", vec![(232_311, 32_768)]),
        ("indexer slices between packs", vec![(500, 300), (260_000, 4_000), (7_000, 1_000), (100, 50)]),
    ];
    cases.into_iter().filter(|(_, prefills)| prefills.iter().all(|&(prefix, append)| prefix + append <= max_model_len)).collect()
}

#[test]
fn tensor_parallel_indexer_launches_match_original() {
    let mut golden = Golden::open("glm52/tensor_parallel_indexer_launches_match_original");
    for max_model_len in [8_192, 131_072, 1_048_576] {
        let (before, after) = build_iterwise(4, max_model_len, Routing::Uniform, &PerfApiBridge::structure_only());
        for (batch_name, prefills) in indexer_split_prefills(max_model_len) {
            let batch = iteration(1, &[group(&prefills, &[2_000])]);
            let context = format!("tp4 max_model_len={max_model_len} {batch_name}");
            golden.original(&context, &Evaluated::iterwise(&before, before.cost_tree(), &batch));
            golden.check(&context, &Evaluated::iterwise(&after, after.forward.tree().clone(), &batch));
        }
    }
    golden.finish();
}

/// Decode only, prefill only, mixed, one-token appends, both sides of the all-reduce fusion limit and the shared-expert threshold.
pub(super) fn batches(max_model_len: u32) -> Vec<(&'static str, crate::contract::ArchGroupInput)> {
    let context = |value: u32| value.min(max_model_len);
    let decode = |count: u32| contexts(count, 3_000).into_iter().map(context).collect::<Vec<_>>();
    let indexer_splits = indexer_split_prefills(max_model_len).into_iter().map(|(name, prefills)| (name, group(&prefills, &[])));
    let mut batches = vec![
        ("decode ×1", group(&[], &[context(2_000)])),
        ("decode ×32", group(&[], &decode(32))),
        ("decode ×256（共享专家重叠）", group(&[], &decode(256))),
        ("decode ×257", group(&[], &decode(257))),
        ("prefill 1024", group(&[(0, 1024)], &[])),
        ("prefill 带前缀 ×2", group(&[(4_096, 2_048), (100, 700)], &[])),
        ("prefill 8192", group(&[(0, 8_192)], &[])),
        ("混合", group(&[(2_000, 3_000), (0, 77)], &decode(40))),
        ("短 append", group(&[(5_000, 1), (0, 1)], &decode(7))),
        ("只有短 append", group(&[(5_000, 1)], &[])),
        ("上下文到顶", group(&[(max_model_len - 9, 9)], &[max_model_len, 1])),
    ];
    batches.extend(indexer_splits);
    batches
}

#[test]
#[ignore = "要 profile.db"]
fn tensor_parallel_metrics_match_original() {
    let mut golden = Golden::open("glm52/tensor_parallel_metrics_match_original");
    let popularity = [(4, 8_192), (4, 65_536), (4, 131_072), (4, 262_144), (4, 524_288), (4, 1_048_576), (8, 131_072), (8, 1_048_576)];
    for path in [POPULARITY_LONG, POPULARITY_DIVERSE] {
        for (rank_count, max_model_len) in popularity {
            let routing = Routing::Popularity(path);
            let deployment = format!("tp{rank_count} max_model_len={max_model_len} {}", path.split('/').nth(2).unwrap());
            let bridge = comparison_bridge(&deployment, |bridge| drop(build_iterwise(rank_count, max_model_len, routing, bridge)));
            let (before, after) = build_iterwise(rank_count, max_model_len, routing, &bridge);
            for (batch_name, group) in batches(max_model_len) {
                let batch = iteration(1, &[group]);
                let context = format!("{deployment} {batch_name}");
                golden.original(&context, &Evaluated::iterwise(&before, before.cost_tree(), &batch));
                golden.check(&context, &Evaluated::iterwise(&after, after.forward.tree().clone(), &batch));
            }
        }
    }
    golden.finish();
}

// ───────────────────────── MTP speculation ─────────────────────────

const MTP_POPULARITY: &str = "glm52_nvfp4/vllm_mtp_k5/diverse_100/capture/20260922/popularity.json";
const MTP_POPULARITY_EARLIER: &str = "glm52_nvfp4/vllm_mtp_k5/diverse_100/capture/20260902/popularity.json";
const MTP_CORPUS: &str = "glm52_nvfp4/vllm_mtp_k5/quadrant_c48/capture/20260923/manifest.json";

fn build_speculative(rank_count: u16, max_model_len: u32, draft_tokens: u32, mode: Glm52MtpMode, routing: Routing, bridge: &PerfApiBridge)
    -> (original::Glm52VllmNvfp4DsaMoeSpeculativeModel, UnisonGlm52TpModel) {
    let (model, parallel) = (model_cfg(), parallel(rank_count, max_model_len));
    let demand = |layers, group_size| routing.demand(layers, group_size, rank_count);
    let body = demand(0..BODY_LAYERS, draft_tokens + 1);
    let mtp = MtpDeployment {
        draft_tokens,
        mode,
        first_demand: demand(BODY_LAYERS..BODY_LAYERS + 1, draft_tokens + 1),
        recurrent_demand: demand(BODY_LAYERS..BODY_LAYERS + 1, 1),
    };
    let configs = original::build_speculative_configs(&model, &parallel, &body, &mtp.first_demand, &mtp.recurrent_demand, false, mode, draft_tokens).unwrap();
    let before = original::build_speculative("glm".to_string(), original::resolve_configs(&configs), bridge).unwrap();
    (before, tensor_parallel::build_speculative("glm".to_string(), &model, &parallel, &body, &mtp, LayerFolding::AllIdentical, bridge).unwrap())
}

/// One group's speculative input. decodes is (context, verify rows).
pub(super) fn speculative_group(prefill_chunk_pairs: &[(u32, u32)], decodes: &[(u32, u32)]) -> SpeculativeArchGroupInput {
    let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|&(_, appended)| appended).sum();
    let decode_tokens: u32 = decodes.iter().map(|&(_, rows)| rows).sum();
    SpeculativeArchGroupInput {
        batch_tokens: prefill_tokens + decode_tokens,
        prefill_tokens,
        decode_tokens,
        prefill_chunk_pairs: prefill_chunk_pairs.to_vec(),
        decode_requests: decodes.iter().map(|&(kv_len, query_len)| SpeculativeDecodeInput { kv_len, query_len, committed_rows: 1 }).collect(),
        total_kv_len: prefill_chunk_pairs.iter().map(|&(prefix, appended)| prefix + appended).chain(decodes.iter().map(|&(context, _)| context)).sum(),
    }
}

pub(super) fn speculative_iteration(draft_tokens: u32, groups: Vec<SpeculativeArchGroupInput>) -> SpeculativeArchInput {
    SpeculativeArchInput { draft_tokens, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, ..Default::default() }
}

/// As [`batches`], with width rows per decode request, plus verify requests shortened by max_model_len.
pub(super) fn speculative_batches(max_model_len: u32, width: u32) -> Vec<(&'static str, SpeculativeArchGroupInput)> {
    let decode = |count: u32| contexts(count, 3_000).into_iter().map(|context| (context.min(max_model_len - 1), width)).collect::<Vec<_>>();
    let mut batches = vec![
        ("verify ×1", speculative_group(&[], &decode(1))),
        ("verify ×32", speculative_group(&[], &decode(32))),
        ("verify ×100", speculative_group(&[], &decode(100))),
        ("prefill 1024", speculative_group(&[(0, 1024)], &[])),
        ("prefill 带前缀 ×2", speculative_group(&[(4_096, 2_048), (100, 700)], &[])),
        ("prefill 8192", speculative_group(&[(0, 8_192.min(max_model_len))], &[])),
        ("混合", speculative_group(&[(2_000, 3_000), (0, 77)], &decode(40))),
        ("短 append", speculative_group(&[(5_000, 1), (0, 1)], &decode(7))),
        ("只有短 append", speculative_group(&[(5_000, 1)], &[])),
        ("上下文到顶", speculative_group(&[(max_model_len - 9, 9)], &[(max_model_len, width), (width, width)])),
    ];
    if width > 1 {
        batches.push(("verify 被裁短", speculative_group(&[(10, 20)], &[(max_model_len - 1, width - 1), (4_000, width)])));
        batches.push(("只有裁短的 verify", speculative_group(&[], &[(max_model_len - 1, 1)])));
    }
    batches
}

pub(super) fn evaluate_speculative(model: &dyn SpeculativeUnifiedModel, tree: crate::timing::CostTree, batch: &SpeculativeArchInput) -> Evaluated {
    assert_eq!(model.check_input(batch), Ok(()));
    Evaluated::new(tree, |slots, scratch, inputs| {
        inputs.clear();
        model.eval_speculative_iter_with_inputs(batch, slots, scratch, inputs)
    })
}

#[test]
fn mtp_structure_matches_original() {
    let mut golden = Golden::open("glm52/mtp_structure_matches_original");
    for mode in [Glm52MtpMode::FullIndex, Glm52MtpMode::IndexShare] {
        for (rank_count, draft_tokens) in [(4, 1), (4, 2), (4, 5), (8, 5)] {
            let (before, after) = build_speculative(rank_count, 131_072, draft_tokens, mode, Routing::Uniform, &PerfApiBridge::structure_only());
            let context = format!("tp{rank_count} k={draft_tokens} {mode:?}");
            golden.original_kernels(&context, &before.cost_tree());
            golden.check_kernels(&context, after.forward.tree());
            golden.original_answer(&context, speculative_answers(&before));
            golden.check_answer(&context, speculative_answers(&after));
        }
    }
    golden.finish();
}

#[test]
#[ignore = "要 profile.db"]
fn mtp_metrics_match_original() {
    let mut golden = Golden::open("glm52/mtp_metrics_match_original");
    let full = Glm52MtpMode::FullIndex;
    let popularity = Routing::Popularity(MTP_POPULARITY);
    let mut deployments = vec![(4, 8_192, 5, Glm52MtpMode::IndexShare, popularity), (8, 131_072, 5, full, popularity), (4, 8_192, 1, full, popularity), (4, 8_192, 2, full, popularity),
        (4, 131_072, 5, full, Routing::Popularity(MTP_POPULARITY_EARLIER))];
    for max_model_len in [8_192, 65_536, 131_072, 262_144, 524_288, 1_048_576] {
        deployments.push((4, max_model_len, 5, full, popularity));
        deployments.push((4, max_model_len, 5, full, Routing::Corpus(MTP_CORPUS)));
    }
    for (rank_count, max_model_len, draft_tokens, mode, routing) in deployments {
        let evidence = match routing { Routing::Corpus(_) => "corpus", Routing::Popularity(MTP_POPULARITY_EARLIER) => "popularity (earlier)", _ => "popularity" };
        let deployment = format!("tp{rank_count} max_model_len={max_model_len} k={draft_tokens} {mode:?} {evidence}");
        let bridge = comparison_bridge(&deployment, |bridge| drop(build_speculative(rank_count, max_model_len, draft_tokens, mode, routing, bridge)));
        let (before, after) = build_speculative(rank_count, max_model_len, draft_tokens, mode, routing, &bridge);
        for (batch_name, group) in speculative_batches(max_model_len, draft_tokens + 1) {
            let batch = speculative_iteration(draft_tokens, vec![group]);
            let context = format!("{deployment} {batch_name}");
            golden.original(&context, &evaluate_speculative(&before, before.cost_tree(), &batch));
            golden.check(&context, &evaluate_speculative(&after, after.forward.tree().clone(), &batch));
        }
    }
    golden.finish();
}

// ───────────────────────── Input checks and timing ─────────────────────────

#[test]
fn rejects_the_same_inputs() {
    let max_model_len = 8_192;
    let (before, after) = build_speculative(4, max_model_len, 5, Glm52MtpMode::FullIndex, Routing::Uniform, &PerfApiBridge::structure_only());
    let good = speculative_group(&[(10, 5)], &[(100, 6)]);
    let inputs = [
        speculative_iteration(5, vec![good.clone()]),
        speculative_iteration(4, vec![good.clone()]),
        speculative_iteration(5, vec![good.clone(), good.clone()]),
        speculative_iteration(5, vec![speculative_group(&[(3, 0)], &[])]),
        speculative_iteration(5, vec![speculative_group(&[(max_model_len, 1)], &[])]),
        speculative_iteration(5, vec![speculative_group(&[], &[(100, 3)])]),
        speculative_iteration(5, vec![speculative_group(&[], &[(max_model_len + 1, 6)])]),
        speculative_iteration(5, vec![SpeculativeArchGroupInput { batch_tokens: 9, ..good }]),
    ];
    let mut golden = Golden::open("glm52/rejects_the_same_inputs");
    golden.original_answer("check_input", accepted(&inputs, |input| SpeculativeUnifiedModel::check_input(&before, input)));
    golden.check_answer("check_input", accepted(&inputs, |input| SpeculativeUnifiedModel::check_input(&after, input)));
    golden.finish();
    // An empty iteration is rejected: TP has a single group, so no empty rank has to run along.
    assert!(SpeculativeUnifiedModel::check_input(&after, &speculative_iteration(5, vec![speculative_group(&[], &[])])).is_err());
}

// ───────────────────────── GLM-5.3 + DFlash2 ─────────────────────────

pub(super) const DFLASH2_CORPUS: &str = "glm53_nvfp4/vllm_dflash2_k7/diverse_100/capture/20260922/manifest.json";

pub(super) fn draft_chains() -> [Dflash2DraftChain; 3] {
    [
        Dflash2DraftChain::default(),
        Dflash2DraftChain { attention: DraftAttention::Fa4Fp8NosplitFrom16, topk: DraftTopk::ThresholdSmallRows, ..Default::default() },
        Dflash2DraftChain { attention: DraftAttention::Fa4Fp8Split32, topk: DraftTopk::Flashinfer, context_kv_store: true, qk_norm_rope_kv_write: true, conv_residual_norm: true },
    ]
}

fn build_dflash2(rank_count: u16, max_model_len: u32, dflash2: &Dflash2Deployment, routing: Routing, bridge: &PerfApiBridge)
    -> (Glm53VllmNvfp4DsaMoeDflash2Model, UnisonGlm52TpModel) {
    let (model, parallel) = (model_cfg(), parallel(rank_count, max_model_len));
    let demand = routing.demand(0..BODY_LAYERS, dflash2.draft_tokens + 1, rank_count);
    let configs = original::build_verify_configs(&model, &parallel, &demand, false, dflash2.draft_tokens).unwrap();
    let draft = dflash2_draft_resolved(&GLM53_DFLASH2, rank_count, GPU, dflash2.draft_tokens, dflash2.sliding_window, &dflash2.chain).unwrap();
    let before = original_dflash2::build_dflash2("glm".to_string(), original::resolve_configs(&configs), draft, bridge).unwrap();
    (before, tensor_parallel::build_dflash2("glm".to_string(), &model, &parallel, &demand, dflash2, LayerFolding::AllIdentical, bridge).unwrap())
}

#[test]
fn dflash2_structure_matches_original() {
    let mut golden = Golden::open("glm52/dflash2_structure_matches_original");
    for chain in draft_chains() {
        for (rank_count, draft_tokens, sliding_window) in [(4, 7, 2048), (8, 7, 2048), (4, 3, 1024)] {
            let (before, after) = build_dflash2(rank_count, 131_072, &Dflash2Deployment { draft_tokens, sliding_window, chain }, Routing::Uniform, &PerfApiBridge::structure_only());
            let context = format!("tp{rank_count} dflash2 k={draft_tokens} {chain:?}");
            golden.original_kernels(&context, &before.cost_tree());
            golden.check_kernels(&context, after.forward.tree());
            golden.original_answer(&context, speculative_answers(&before));
            golden.check_answer(&context, speculative_answers(&after));
        }
    }
    golden.finish();
}

#[test]
#[ignore = "要 profile.db"]
fn dflash2_metrics_match_original() {
    let mut golden = Golden::open("glm52/dflash2_metrics_match_original");
    let mut deployments: Vec<_> = [8_192, 16_384, 131_072, 1_048_576].map(|max_model_len| (max_model_len, Dflash2DraftChain::default())).to_vec();
    deployments.extend(draft_chains()[1..].iter().map(|&chain| (131_072, chain)));
    for (max_model_len, chain) in deployments {
        let dflash2 = Dflash2Deployment { draft_tokens: 7, sliding_window: 2048, chain };
        let routing = Routing::Corpus(DFLASH2_CORPUS);
        let deployment = format!("tp4 dflash2 max_model_len={max_model_len} {chain:?}");
        let bridge = comparison_bridge(&deployment, |bridge| drop(build_dflash2(4, max_model_len, &dflash2, routing, bridge)));
        let (before, after) = build_dflash2(4, max_model_len, &dflash2, routing, &bridge);
        for (batch_name, group) in speculative_batches(max_model_len, 8) {
            let batch = speculative_iteration(7, vec![group]);
            let context = format!("{deployment} {batch_name}");
            golden.original(&context, &evaluate_speculative(&before, before.cost_tree(), &batch));
            golden.check(&context, &evaluate_speculative(&after, after.forward.tree().clone(), &batch));
        }
    }
    golden.finish();
}

#[test]
#[ignore = "要 profile.db，用 --release 跑"]
fn eval_time() {
    let bridge = PerfApiBridge::new().unwrap();
    let (before, after) = build_iterwise(4, 131_072, Routing::Popularity(POPULARITY_LONG), &bridge);
    for (batch_name, group) in [batches(131_072).swap_remove(1), batches(131_072).swap_remove(7)] {
        let batch = iteration(1, &[group]);
        println!("tp4 {batch_name}: 原 {:.2} us，DSL {:.2} us", median_eval_us(&before, &batch), median_eval_us(&after, &batch));
    }
    let print = |name: &str, before: &dyn SpeculativeUnifiedModel, after: &dyn SpeculativeUnifiedModel, draft_tokens: u32| {
        for (batch_name, group) in [speculative_batches(131_072, draft_tokens + 1).swap_remove(1), speculative_batches(131_072, draft_tokens + 1).swap_remove(6)] {
            let batch = speculative_iteration(draft_tokens, vec![group]);
            let time = |model: &dyn SpeculativeUnifiedModel| median_us(|slots, scratch| model.eval_speculative_iter(&batch, slots, scratch));
            println!("{name} {batch_name}: 原 {:.2} us，DSL {:.2} us", time(before), time(after));
        }
    };
    let (before, after) = build_speculative(4, 131_072, 5, Glm52MtpMode::FullIndex, Routing::Popularity(MTP_POPULARITY), &bridge);
    print("tp4 MTP k=5", &before, &after, 5);
    let dflash2 = Dflash2Deployment { draft_tokens: 7, sliding_window: 2048, chain: Dflash2DraftChain::default() };
    let (before, after) = build_dflash2(4, 131_072, &dflash2, Routing::Corpus(DFLASH2_CORPUS), &bridge);
    print("tp4 dflash2", &before, &after, 7);
}
