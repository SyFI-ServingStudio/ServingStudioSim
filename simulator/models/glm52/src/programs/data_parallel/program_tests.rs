//! [`crate::programs::tensor_parallel::program_tests`] for the data-parallel attention deployment.

use serde_json::json;

use engine::contract::{IterwiseUnifiedModel, SpeculativeUnifiedModel};
use engine::timing::{BuildError, PerfApiBridge};
use engine::unison::compile::LayerFolding;
use model_testing::test_support::{group, iteration, Evaluated};
use engine::model::expert_exchange::ExpertExchange;
use engine::op::hisparse::HisparseConfig;

use crate::programs::data_parallel::{self, DataParallelOptions, UnisonGlm52DpModel};
use crate::programs::data_parallel::rules::{DsaTopkDecode, Glm52VllmNvfp4DpAttnParallel};
use crate::dflash2::Dflash2Deployment;
use crate::programs::tensor_parallel::program_tests::launches;
use crate::tests::{evaluate_speculative, model_cfg, speculative_group, speculative_iteration, Routing, BODY_LAYERS, GPU};
use crate::kv_layout::{indexer_bytes_per_layer_token, mla_bytes_per_layer_token};
use crate::vllm_rules::NUM_LAYERS;

/// With vLLM's default capture sizes.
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

fn unison(parallel: &Glm52VllmNvfp4DpAttnParallel, options: &DataParallelOptions) -> Result<UnisonGlm52DpModel, BuildError> {
    let rows_per_request = options.dflash2.as_ref().map_or(1, |dflash2| dflash2.draft_tokens + 1);
    let demand = Routing::Uniform.demand(0..BODY_LAYERS, rows_per_request, 4);
    data_parallel::build("glm".to_string(), &model_cfg(), parallel, &demand, options, LayerFolding::AllIdentical, &PerfApiBridge::structure_only().answering_misses())
}

const PLAIN: DataParallelOptions = DataParallelOptions { hisparse: None, dflash2: None };

#[test]
fn each_rank_holds_whole_tokens_of_kv_in_its_own_partition() {
    // Every layer's 576 B latent; the 21 full-index layers' 132 B key.
    assert_eq!((mla_bytes_per_layer_token(), indexer_bytes_per_layer_token()), (576, 132));
    for ep_size in [4_u16, 8] {
        let model = unison(&parallel(ep_size), &PLAIN).unwrap();
        let model: &dyn IterwiseUnifiedModel = &model;
        let bytes_per_token = model.kv_cache_layout().per_token_bytes();
        assert_eq!(bytes_per_token, u64::from(NUM_LAYERS) * 576 + 21 * 132);
        assert_eq!(bytes_per_token, 47_700);
        assert_eq!(model.gpus_per_replica(), ep_size);
        assert_eq!(model.num_attn_dp_groups(), ep_size);
        assert_eq!(model.num_attn_shards(), 1);
        // The chunked-prefill worker sizes each partition as attn_kv_bytes * num_attn_shards / bytes per token.
        let attn_kv_bytes: u64 = 45_140_539_392;
        let per_partition = attn_kv_bytes * u64::from(model.num_attn_shards()) / bytes_per_token;
        assert_eq!(per_partition, 946_342);
    }
}

#[test]
fn input_needs_one_consistent_group_per_rank() {
    let model = unison(&parallel(4), &PLAIN).unwrap();
    let model: &dyn IterwiseUnifiedModel = &model;
    let four = iteration(4, &[group(&[(0, 8)], &[])]);
    assert!(model.check_input(&four).is_ok());
    assert!(model.check_input(&iteration(1, &[group(&[(0, 8)], &[])])).is_err());
    let mut skewed = four.clone();
    skewed.tokens_per_source_rank = vec![8, 8, 8, 9];
    assert!(model.check_input(&skewed).is_err());
    assert!(model.check_input(&iteration(4, &[group(&[(131_000, 4_096)], &[])])).is_err());
}

#[test]
fn refuses_groups_contexts_and_capture_sizes() {
    let refused = |change: &dyn Fn(&mut Glm52VllmNvfp4DpAttnParallel)| {
        let mut parallel = parallel(4);
        change(&mut parallel);
        assert!(unison(&parallel, &PLAIN).is_err(), "{parallel:?}");
    };
    // 2, 4 or 8 ranks, all in one NVLink node.
    for (ep_size, nvl_num_gpu) in [(1, 1), (3, 3), (16, 16), (4, 8), (8, 4)] {
        refused(&|parallel| (parallel.ep_size, parallel.nvl_num_gpu) = (ep_size, nvl_num_gpu));
    }
    for max_model_len in [0, 1_048_577] {
        refused(&|parallel| parallel.max_model_len = max_model_len);
    }
    for sizes in [[0, 8], [16, 8], [8, 8]] {
        refused(&|parallel| parallel.cudagraph_capture_sizes = sizes.to_vec());
    }
    // An idle rank follows a busy one with a dummy token; with no busy rank there is no iteration.
    let model = unison(&parallel(4), &PLAIN).unwrap();
    assert!(IterwiseUnifiedModel::check_input(&model, &iteration(4, &[group(&[], &[])])).is_err());
}

/// HiSparse moves the MLA latent to host memory; the 21 layers' index keys stay on the GPU, and each rank has one copy call.
#[test]
fn hisparse_moves_only_the_latent_to_the_host() {
    let model = unison(&parallel(8), &DataParallelOptions { hisparse: Some(HisparseConfig::default()), dflash2: None }).unwrap();
    assert_eq!(launches(model.forward.tree(), |kind, _| kind == "hisparse_h2d_io"), 8);
    let model: &dyn IterwiseUnifiedModel = &model;
    assert_eq!(model.kv_cache_layout().per_token_bytes(), 21 * 132);
    let offload = model.kv_host_offload().unwrap();
    // 78 layers x 576 B = 44_928 B a token; the default config buffers 4096 tokens a request and gives a node's 8 ranks 2 TB.
    assert_eq!(offload.host_bytes_per_token, 78 * 576);
    assert_eq!(offload.device_bytes_per_request, 4_096 * 44_928);
    assert_eq!(offload.host_bytes_per_partition, 250_000_000_000);
    assert!(IterwiseUnifiedModel::kv_host_offload(&unison(&parallel(8), &PLAIN).unwrap()).is_none());
}

/// MegaMoE is one launch per sparse layer that holds the exchange, the routed experts and the shared expert.
#[test]
fn mega_moe_leaves_no_other_expert_launch() {
    let mega_moe = |rank_count: u16| unison(&Glm52VllmNvfp4DpAttnParallel { expert_exchange: ExpertExchange::MegaMoe, ..parallel(rank_count) }, &PLAIN).unwrap();
    let model = mega_moe(8);
    let tree = model.forward.tree();
    assert_eq!(launches(tree, |kind, _| kind == "mega_moe"), 75);
    assert_eq!(launches(tree, |kind, _| kind.starts_with("moe_ep_") || kind == "nvfp4_fused_moe"), 0);
    assert!(!tree.slots.iter().any(|slot| slot.name.contains("shared_expert")));

    // Every rank enters the graph padded to 8 rows, vLLM's smallest capture size for 5; 5 + 1 real tokens are routed.
    let model = mega_moe(4);
    let batch = iteration(4, &[group(&[], &[100; 5]), group(&[], &[]), group(&[], &[200]), group(&[], &[])]);
    let evaluated = Evaluated::iterwise(&model, model.forward.tree().clone(), &batch);
    let inputs: Vec<_> = evaluated.tree.slots.iter().zip(&evaluated.inputs).filter(|(slot, _)| slot.kind == "mega_moe").map(|(_, input)| input).collect();
    assert!(!inputs.is_empty());
    for input in inputs {
        assert_eq!((&input["num_tokens"], &input["group_tokens"], &input["min_tokens"]), (&json!(8), &json!(6), &json!(8)), "{input}");
    }
}

/// With 7 draft tokens a decode request verifies 8 rows; one plain decode row is not a verify.
#[test]
fn dflash2_accepts_only_full_width_verifies() {
    let dflash2 = Dflash2Deployment { draft_tokens: 7, sliding_window: 2_048, chain: Default::default() };
    let model = unison(&parallel(4), &DataParallelOptions { hisparse: None, dflash2: Some(dflash2) }).unwrap();
    let batch = |width: u32| {
        let idle = || speculative_group(&[], &[]);
        speculative_iteration(7, vec![speculative_group(&[], &[(4_096, width)]), idle(), idle(), idle()])
    };
    assert_eq!(SpeculativeUnifiedModel::check_input(&model, &batch(8)), Ok(()));
    assert!(SpeculativeUnifiedModel::check_input(&model, &batch(1)).is_err());
    let evaluated = evaluate_speculative(&model, model.forward.tree().clone(), &batch(8));
    assert_eq!(evaluated.slots.len(), SpeculativeUnifiedModel::cost_log_manifest(&model).slots.len());
}
