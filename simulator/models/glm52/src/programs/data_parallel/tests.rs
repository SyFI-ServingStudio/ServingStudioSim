//! Evaluation time of the DP attention deployments. Their rules are in [`crate::programs::data_parallel::program_tests`].

use engine::contract::SpeculativeUnifiedModel;
use engine::model::expert_exchange::ExpertExchange;
use crate::programs::data_parallel::rules::{DsaTopkDecode, Glm52VllmNvfp4DpAttnParallel};
use engine::timing::PerfApiBridge;
use engine::unison::compile::LayerFolding;
use model_testing::test_support::{contexts, iteration, median_eval_us, median_us};

use crate::programs::data_parallel::{self, DataParallelOptions, UnisonGlm52DpModel};
use crate::dflash2::Dflash2Deployment;
use crate::tests::{model_cfg, speculative_group, speculative_iteration, timed_batches, Routing, BODY_LAYERS, DFLASH2_CORPUS, GPU, POPULARITY_LONG};

fn parallel(rank_count: u16) -> Glm52VllmNvfp4DpAttnParallel {
    Glm52VllmNvfp4DpAttnParallel {
        ep_size: rank_count,
        nvl_num_gpu: rank_count,
        max_model_len: 131_072,
        gpu_name: GPU.to_string(),
        cudagraph_capture_sizes: [1, 2, 4].into_iter().chain((8..256).step_by(8)).chain((256..=2048).step_by(16)).collect(),
        expert_exchange: ExpertExchange::MeasuredAllgather,
        dsa_topk_decode: DsaTopkDecode::VllmCuda,
        indexer_shard_min_context: None,
        indexer_shard_candidates: 2_048,
    }
}

fn build(dflash2: Option<Dflash2Deployment>, routing: Routing, bridge: &PerfApiBridge) -> UnisonGlm52DpModel {
    let parallel = parallel(8);
    let demand = routing.demand(0..BODY_LAYERS, dflash2.as_ref().map_or(1, |draft| draft.draft_tokens + 1), parallel.ep_size);
    let options = DataParallelOptions { hisparse: None, dflash2 };
    data_parallel::build("glm".to_string(), &model_cfg(), &parallel, &demand, &options, LayerFolding::AllIdentical, bridge).unwrap()
}

#[test]
#[ignore = "needs profile.db; run with --release"]
fn data_parallel_eval_time() {
    let bridge = PerfApiBridge::new().unwrap();
    let model = build(None, Routing::Popularity(POPULARITY_LONG), &bridge);
    for (batch_name, group) in timed_batches() {
        println!("dp8 {batch_name}: {:.2} us", median_eval_us(&model, &iteration(8, &[group])));
    }
    let model = build(Some(Dflash2Deployment { draft_tokens: 7, sliding_window: 2_048, chain: Default::default() }), Routing::Corpus(DFLASH2_CORPUS), &bridge);
    let verifies: Vec<_> = contexts(32, 3_000).into_iter().map(|context| (context, 8)).collect();
    let batch = speculative_iteration(7, vec![speculative_group(&[], &verifies); 8]);
    println!("dp8 dflash2 verify x32: {:.2} us", median_us(|slots, scratch| model.eval_speculative_iter(&batch, slots, scratch)));
}
