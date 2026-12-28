//! The DSpark draft's kernels beside a TP4 target.

use crate::programs::whole_model::{DeepseekV41SpeculativeModel, Deployment};
use crate::programs::whole_model::launch_tests::{Parallel, launches, model_cfg, tensor, uniform_demand};
use crate::rules::batch::DRAFT;
use crate::rules::dspark::DsparkCfg;
use engine::contract::{SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput};
use engine::timing::expert_demand::ExpertDemand;
use engine::timing::routing::RoutingDistribution;
use engine::timing::PerfApiBridge;
use engine::unison::batch::BatchStep;
use model_testing::test_support::config_file;

/// The draft's context KV on TP4: `main_proj` takes the three target layers' states (3 x 5120), `wkv_proj` makes one K = V row of 512
/// for each of the three draft layers, and each layer inserts a full 64-head row. Draft layers are not compressed, so they never take
/// the swap-AB decode, not even at the few rows where the target does.
#[test]
fn draft_context_kv_shapes_and_no_swapab() {
    let dspark = DsparkCfg::from_json(&config_file("deepseek_v41_flash.json")).unwrap();
    let draft_demand = ExpertDemand::popularity(&RoutingDistribution::uniform(dspark.num_experts), 1);
    let Parallel::Tensor(parallel) = tensor(false, true, 131_072) else { unreachable!() };
    let deployment = Deployment::tensor_parallel_dspark(&model_cfg(), &parallel, &uniform_demand(), &dspark, &draft_demand, 5).unwrap();
    let model = DeepseekV41SpeculativeModel::build("v41", deployment, &PerfApiBridge::structure_only()).unwrap();
    // Two requests verifying 6 rows each.
    let request = SpeculativeDecodeInput { kv_len: 900, query_len: 6, committed_rows: 1 };
    let group = SpeculativeArchGroupInput { batch_tokens: 12, decode_tokens: 12, total_kv_len: 1800, decode_requests: vec![request; 2], ..Default::default() };
    let step = SpeculativeArchInput { draft_tokens: 5, tokens_per_source_rank: vec![12], groups: vec![group], dsa_cp: Vec::new() };
    let batch = model.rules().speculative_batch(&step).unwrap();
    assert!(batch.step(BatchStep::Named(DRAFT)).padded_token_count <= 16);
    let run = launches(&model.compiled, &batch);
    let named = |part: &str| run.iter().filter(|launch| launch.name.contains(part)).collect::<Vec<_>>();
    for (name, shape) in [("context_kv.main_proj", (15_360, 5120)), ("context_kv.wkv_proj", (5120, 1536))] {
        let launched = named(name);
        assert!(!launched.is_empty(), "{name}");
        assert!(launched.iter().all(|launch| (launch.config["k"].as_u64().unwrap(), launch.config["n"].as_u64().unwrap()) == shape), "{name}");
    }
    let inserts = named("context_kv.layer.kv_insert");
    assert_eq!(inserts.iter().map(|launch| launch.count).sum::<u64>(), 3);
    assert!(inserts.iter().all(|launch| launch.config["num_heads"] == 64 && launch.config["padded_heads"] == 0));
    assert!(named("decode_swapab").iter().all(|launch| !launch.name.contains("draft")) && !named("decode_swapab").is_empty());
    assert!(model.compiled.tree().slots.iter().all(|slot| !(slot.name.contains("draft") && slot.name.contains("swapab"))));
}
