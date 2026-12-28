//! The DP attention deployments against their golden, by the rules in [`super::tests`].

use crate::arch::build::dflash2_draft_resolved;
use crate::contract::{ArchGroupInput, SpeculativeArchGroupInput, SpeculativeUnifiedModel};
use crate::unison::model::expert_exchange::ExpertExchange;
use crate::arch::glm52_vllm_nvfp4_dp_attn_dsa_moe as original;
use crate::unison::model::glm52::data_parallel_rules::{DsaTopkDecode, Glm52VllmNvfp4DpAttnParallel};
use crate::arch::glm52_vllm_nvfp4_dp_attn_dsa_moe::Glm52VllmNvfp4DpAttnDsaMoeModel;
use crate::arch::glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2::{self as original_dflash2, Glm53VllmNvfp4DpAttnDflash2Model};
use crate::unison::op::hisparse::{HisparseConfig, HisparsePrefill};
use crate::timing::PerfApiBridge;
use crate::unison::compile::LayerFolding;
use crate::unison::model::arch_comparison::{comparison_bridge, contexts, group, iteration, iterwise_answers, median_eval_us, median_us, speculative_answers, Evaluated};
use crate::unison::model::golden::Golden;
use crate::unison::model::dflash2_draft::checkpoint::GLM53_DFLASH2;

use super::data_parallel::{self, DataParallelOptions, UnisonGlm52DpModel};
use super::tensor_parallel::Dflash2Deployment;
use super::tests::{
    draft_chains, evaluate_speculative, model_cfg, speculative_group, speculative_iteration, Routing, BODY_LAYERS, DFLASH2_CORPUS, GPU,
    indexer_split_prefills, POPULARITY_DIVERSE, POPULARITY_LONG,
};

/// vLLM's default capture sizes.
pub(super) fn capture_sizes() -> Vec<u32> {
    [1, 2, 4].into_iter().chain((8..256).step_by(8)).chain((256..=2048).step_by(16)).collect()
}

fn parallel(rank_count: u16) -> Glm52VllmNvfp4DpAttnParallel {
    Glm52VllmNvfp4DpAttnParallel {
        ep_size: rank_count,
        nvl_num_gpu: rank_count,
        max_model_len: 131_072,
        gpu_name: GPU.to_string(),
        cudagraph_capture_sizes: capture_sizes(),
        expert_exchange: ExpertExchange::MeasuredAllgather,
        dsa_topk_decode: DsaTopkDecode::VllmCuda,
        indexer_shard_min_context: None,
        indexer_shard_candidates: 2_048,
    }
}

/// Each switch on its own, then a few together.
fn deployments() -> Vec<(&'static str, Glm52VllmNvfp4DpAttnParallel, Option<HisparseConfig>)> {
    let base = parallel(8);
    let with = |change: &dyn Fn(&mut Glm52VllmNvfp4DpAttnParallel)| {
        let mut parallel = base.clone();
        change(&mut parallel);
        parallel
    };
    let load_once = HisparseConfig { prefill: HisparsePrefill::LoadOnce, ..Default::default() };
    vec![
        ("vLLM dp8", base.clone(), None),
        ("vLLM dp4", parallel(4), None),
        ("vLLM dp8 不补齐", with(&|parallel| parallel.cudagraph_capture_sizes.clear()), None),
        ("vLLM dp8 1M", with(&|parallel| parallel.max_model_len = 1_048_576), None),
        ("fixed_pattern", with(&|parallel| parallel.expert_exchange = ExpertExchange::FixedPattern), None),
        ("mega_moe", with(&|parallel| parallel.expert_exchange = ExpertExchange::MegaMoe), None),
        ("mega_moe 不补齐", with(&|parallel| { parallel.expert_exchange = ExpertExchange::MegaMoe; parallel.cudagraph_capture_sizes.clear() }), None),
        ("best_of_deep_select", with(&|parallel| parallel.dsa_topk_decode = DsaTopkDecode::BestOfDeepSelect), None),
        ("vllm_cuda_measured", with(&|parallel| parallel.dsa_topk_decode = DsaTopkDecode::VllmCudaMeasured), None),
        ("best_of_deep_select_measured", with(&|parallel| parallel.dsa_topk_decode = DsaTopkDecode::BestOfDeepSelectMeasured), None),
        ("indexer 分片", with(&|parallel| parallel.indexer_shard_min_context = Some(32_768)), None),
        ("indexer 分片 1024 候选 mega_moe", with(&|parallel| {
            parallel.indexer_shard_min_context = Some(8_192);
            parallel.indexer_shard_candidates = 1_024;
            parallel.expert_exchange = ExpertExchange::MegaMoe;
        }), None),
        ("hisparse", base.clone(), Some(HisparseConfig::default())),
        ("hisparse load_once fixed_pattern", with(&|parallel| parallel.expert_exchange = ExpertExchange::FixedPattern), Some(load_once)),
    ]
}

fn build_pair(parallel: &Glm52VllmNvfp4DpAttnParallel, hisparse: &Option<HisparseConfig>, routing: Routing, bridge: &PerfApiBridge)
    -> (Glm52VllmNvfp4DpAttnDsaMoeModel, UnisonGlm52DpModel) {
    let model = model_cfg();
    let demand = routing.demand(0..BODY_LAYERS, 1, parallel.ep_size);
    let configs = original::build_configs(&model, parallel, &demand, false).unwrap();
    let before = original::build("glm".to_string(), original::resolve_configs(&configs), bridge).unwrap();
    let before = match hisparse {
        Some(config) => before.with_hisparse(config.clone(), parallel.nvl_num_gpu).unwrap(),
        None => before,
    };
    let options = DataParallelOptions { hisparse: hisparse.clone(), dflash2: None };
    (before, data_parallel::build("glm".to_string(), &model, parallel, &demand, &options, LayerFolding::AllIdentical, bridge).unwrap())
}

#[test]
fn data_parallel_structure_matches_original() {
    let mut golden = Golden::open("glm52/data_parallel_structure_matches_original");
    for (name, parallel, hisparse) in deployments() {
        let (before, after) = build_pair(&parallel, &hisparse, Routing::Uniform, &PerfApiBridge::structure_only());
        golden.original_kernels(name, &before.cost_tree());
        golden.check_kernels(name, after.forward.tree());
        golden.original_answer(name, iterwise_answers(&before));
        golden.check_answer(name, iterwise_answers(&after));
    }
    golden.finish();
}

/// The prefills vLLM's logits budget packs or slices, on one busy rank and spread over the ranks; with the sharded indexer the budget
/// applies to each rank's shard.
fn indexer_split_batches(rank_count: u16, max_model_len: u32) -> Vec<(&'static str, Vec<ArchGroupInput>)> {
    let cases = indexer_split_prefills(max_model_len);
    let spread = (0..rank_count.into()).map(|rank| group(&cases[rank % cases.len()].1, &[2_000])).collect();
    let mut batches: Vec<_> = cases.iter().map(|(name, prefills)| {
        let mut groups = vec![group(&[], &[]); rank_count.into()];
        groups[1] = group(prefills, &[]);
        (*name, groups)
    }).collect();
    batches.push(("indexer splits on every rank", spread));
    batches
}

#[test]
fn data_parallel_indexer_launches_match_original() {
    let mut golden = Golden::open("glm52/data_parallel_indexer_launches_match_original");
    for (name, parallel, hisparse) in deployments() {
        let (before, after) = build_pair(&parallel, &hisparse, Routing::Uniform, &PerfApiBridge::structure_only());
        for (batch_name, groups) in indexer_split_batches(parallel.ep_size, parallel.max_model_len) {
            let batch = iteration(parallel.ep_size.into(), &groups);
            let context = format!("{name} {batch_name}");
            golden.original(&context, &Evaluated::iterwise(&before, before.cost_tree(), &batch));
            golden.check(&context, &Evaluated::iterwise(&after, after.forward.tree().clone(), &batch));
        }
    }
    golden.finish();
}

/// The groups repeat until every rank has one. Covers idle ranks, both sides of the padding and shared-expert thresholds, rows above the
/// largest capture size, and long prefixes (both sides of the indexer sharding condition).
fn batches(rank_count: u16) -> Vec<(&'static str, Vec<ArchGroupInput>)> {
    let fill = |groups: Vec<ArchGroupInput>| groups.into_iter().cycle().take(rank_count.into()).collect::<Vec<_>>();
    let idle = || group(&[], &[]);
    let mut one_busy = vec![idle(); rank_count.into()];
    one_busy[1] = group(&[(0, 1_500)], &[]);
    let mut long_prefix = vec![idle(); rank_count.into()];
    long_prefix[0] = group(&[(90_000, 2_000), (70_000, 12_000)], &contexts(3, 5_000));
    long_prefix[2] = group(&[(40_000, 300), (1_000, 200)], &[]);
    vec![
        ("decode 各 rank 不同", fill(vec![group(&[], &contexts(7, 3_000)), group(&[], &contexts(30, 9_000)), group(&[], &[2_000])])),
        ("decode 有空 rank", fill(vec![group(&[], &contexts(9, 60_000)), idle()])),
        ("decode ×256", fill(vec![group(&[], &contexts(256, 3_000))])),
        ("decode 256 / 257", fill(vec![group(&[], &contexts(256, 3_000)), group(&[], &contexts(257, 3_000))])),
        ("只有一个 rank prefill", one_busy),
        ("prefill 超过捕获尺寸", fill(vec![group(&[(0, 5_000)], &[]), group(&[(4_096, 2_048)], &contexts(5, 8_000)), idle(), group(&[], &contexts(40, 8_000))])),
        ("混合", fill(vec![group(&[(2_000, 900), (0, 77)], &contexts(40, 3_000)), group(&[], &contexts(12, 20_000))])),
        ("短 append", fill(vec![group(&[(5_000, 1), (0, 1)], &contexts(7, 3_000)), group(&[(5_000, 1)], &[])])),
        ("长前缀", long_prefix),
        ("8192 满预算", fill(vec![group(&[(0, 8_192)], &[])])),
    ]
}

#[test]
#[ignore = "要 profile.db"]
fn data_parallel_metrics_match_original() {
    let mut golden = Golden::open("glm52/data_parallel_metrics_match_original");
    let mut cases: Vec<_> = deployments().into_iter().map(|(name, parallel, hisparse)| (name, parallel, hisparse, POPULARITY_LONG)).collect();
    cases.push(("vLLM dp8", parallel(8), None, POPULARITY_DIVERSE));
    for (name, parallel, hisparse, popularity) in cases {
        let routing = Routing::Popularity(popularity);
        let deployment = format!("{name} {}", popularity.split('/').nth(2).unwrap());
        let bridge = comparison_bridge(&deployment, |bridge| drop(build_pair(&parallel, &hisparse, routing, bridge)));
        let (before, after) = build_pair(&parallel, &hisparse, routing, &bridge);
        for (batch_name, groups) in batches(parallel.ep_size).into_iter().chain(indexer_split_batches(parallel.ep_size, parallel.max_model_len)) {
            let batch = iteration(parallel.ep_size.into(), &groups);
            let context = format!("{deployment} {batch_name}");
            golden.original(&context, &Evaluated::iterwise(&before, before.cost_tree(), &batch));
            golden.check(&context, &Evaluated::iterwise(&after, after.forward.tree().clone(), &batch));
        }
    }
    golden.finish();
}

// ───────────────────────── GLM-5.3 + DFlash2 ─────────────────────────

fn build_dflash2(parallel: &Glm52VllmNvfp4DpAttnParallel, hisparse: &Option<HisparseConfig>, dflash2: &Dflash2Deployment, routing: Routing, bridge: &PerfApiBridge)
    -> (Glm53VllmNvfp4DpAttnDflash2Model, UnisonGlm52DpModel) {
    let model = model_cfg();
    let demand = routing.demand(0..BODY_LAYERS, dflash2.draft_tokens + 1, parallel.ep_size);
    let configs = original::build_verify_configs(&model, parallel, &demand, false, dflash2.draft_tokens).unwrap();
    let target = original::build("glm".to_string(), original::resolve_configs(&configs), bridge).unwrap();
    let target = match hisparse {
        Some(config) => target.with_hisparse(config.clone(), parallel.nvl_num_gpu).unwrap(),
        None => target,
    };
    let draft = dflash2_draft_resolved(&GLM53_DFLASH2, 1, GPU, dflash2.draft_tokens, dflash2.sliding_window, &dflash2.chain).unwrap();
    let before = original_dflash2::build("glm", target, dflash2.draft_tokens, &draft, bridge).unwrap();
    let options = DataParallelOptions { hisparse: hisparse.clone(), dflash2: Some(dflash2.clone()) };
    (before, data_parallel::build("glm".to_string(), &model, parallel, &demand, &options, LayerFolding::AllIdentical, bridge).unwrap())
}

#[test]
fn data_parallel_dflash2_structure_matches_original() {
    let mut golden = Golden::open("glm52/data_parallel_dflash2_structure_matches_original");
    for (name, parallel, hisparse) in deployments() {
        for chain in draft_chains() {
            let dflash2 = Dflash2Deployment { draft_tokens: 7, sliding_window: 2_048, chain };
            let (before, after) = build_dflash2(&parallel, &hisparse, &dflash2, Routing::Uniform, &PerfApiBridge::structure_only());
            let context = format!("dflash2 {name} {chain:?}");
            golden.original_kernels(&context, &before.cost_tree());
            golden.check_kernels(&context, after.forward.tree());
            golden.original_answer(&context, speculative_answers(&before));
            golden.check_answer(&context, speculative_answers(&after));
        }
    }
    golden.finish();
}

fn speculative_batches(rank_count: u16) -> Vec<(&'static str, Vec<SpeculativeArchGroupInput>)> {
    let verify = |count: u32, first: u32| contexts(count, first).into_iter().map(|context| (context, 8)).collect::<Vec<_>>();
    let fill = |groups: Vec<SpeculativeArchGroupInput>| groups.into_iter().cycle().take(rank_count.into()).collect::<Vec<_>>();
    let idle = || speculative_group(&[], &[]);
    let mut long_prefix = vec![idle(); rank_count.into()];
    long_prefix[0] = speculative_group(&[(90_000, 2_000), (70_000, 12_000)], &verify(3, 5_000));
    vec![
        ("verify 各 rank 不同", fill(vec![speculative_group(&[], &verify(7, 3_000)), speculative_group(&[], &verify(33, 9_000)), speculative_group(&[], &[(8, 8)])])),
        ("verify 有空 rank", fill(vec![speculative_group(&[], &verify(20, 60_000)), idle()])),
        ("prefill 和空 rank", fill(vec![speculative_group(&[(0, 5_000)], &[]), idle()])),
        ("混合", fill(vec![speculative_group(&[(2_000, 900), (0, 77)], &verify(20, 3_000)), speculative_group(&[], &verify(12, 20_000))])),
        ("短 append", fill(vec![speculative_group(&[(5_000, 1), (0, 1)], &verify(7, 3_000)), speculative_group(&[(5_000, 1)], &[])])),
        ("长前缀", long_prefix),
    ]
}

#[test]
#[ignore = "要 profile.db"]
fn data_parallel_dflash2_metrics_match_original() {
    let mut golden = Golden::open("glm52/data_parallel_dflash2_metrics_match_original");
    let mut cases: Vec<_> = deployments().into_iter().map(|(name, parallel, hisparse)| (name, parallel, hisparse, draft_chains()[0])).collect();
    cases.extend(draft_chains()[1..].iter().map(|&chain| ("vLLM dp8", parallel(8), None, chain)));
    for (name, parallel, hisparse, chain) in cases {
        let dflash2 = Dflash2Deployment { draft_tokens: 7, sliding_window: 2_048, chain };
        let routing = Routing::Corpus(DFLASH2_CORPUS);
        let deployment = format!("dflash2 {name}{}", if chain == Default::default() { String::new() } else { format!(" {chain:?}") });
        let bridge = comparison_bridge(&deployment, |bridge| drop(build_dflash2(&parallel, &hisparse, &dflash2, routing, bridge)));
        let (before, after) = build_dflash2(&parallel, &hisparse, &dflash2, routing, &bridge);
        for (batch_name, groups) in speculative_batches(parallel.ep_size) {
            let batch = speculative_iteration(7, groups);
            let context = format!("{deployment} {batch_name}");
            golden.original(&context, &evaluate_speculative(&before, before.cost_tree(), &batch));
            golden.check(&context, &evaluate_speculative(&after, after.forward.tree().clone(), &batch));
        }
    }
    golden.finish();
}

#[test]
#[ignore = "要 profile.db，用 --release 跑"]
fn data_parallel_eval_time() {
    let bridge = PerfApiBridge::new().unwrap();
    let (before, after) = build_pair(&parallel(8), &None, Routing::Popularity(POPULARITY_LONG), &bridge);
    for (batch_name, groups) in [batches(8).swap_remove(0), batches(8).swap_remove(6)] {
        let batch = iteration(8, &groups);
        println!("dp8 {batch_name}: 原 {:.2} us，DSL {:.2} us", median_eval_us(&before, &batch), median_eval_us(&after, &batch));
    }
    let dflash2 = Dflash2Deployment { draft_tokens: 7, sliding_window: 2_048, chain: Default::default() };
    let (before, after) = build_dflash2(&parallel(8), &None, &dflash2, Routing::Corpus(DFLASH2_CORPUS), &bridge);
    let (batch_name, groups) = speculative_batches(8).swap_remove(0);
    let batch = speculative_iteration(7, groups);
    println!("dp8 dflash2 {batch_name}: 原 {:.2} us，DSL {:.2} us", median_us(|slots, scratch| before.eval_speculative_iter(&batch, slots, scratch)),
        median_us(|slots, scratch| after.eval_speculative_iter(&batch, slots, scratch)));
}
