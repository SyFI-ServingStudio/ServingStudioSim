use contract::SpeculativeUnifiedModel;
use kernel::expert_demand::ExpertDemand;
use kernel::PerfApiBridge;
use model_shared::dflash2_draft::Dflash2DraftChain;

use crate::models::glm54::config::Glm54ModelCfg;
use crate::models::glm54::programs::data_parallel::{self, Dflash2Deployment, Glm54DataParallel};
use crate::models::test_support::config_file;
use crate::worker::kv::{KvAccounting, KvAccountingOptions};

/// vLLM c314ea5e at DP8, 131_072 tokens and 2_048-token steps: "Extended KV cache to 44411 blocks (80.13 GiB)" and "21.00x", then with
/// seven DFlash2 drafts "41368 blocks (74.64 GiB)" and "18.69x". The draft keeps its window only.
#[test]
fn glm54_kv_capacity_matches_the_engine_log() {
    let model = Glm54ModelCfg::from_json(&config_file("glm54_nvfp4.json")).unwrap();
    let parallel = Glm54DataParallel { ep_size: 8, max_model_len: 131_072, gpu_name: "NVIDIA B200".to_string(), cudagraph_capture_sizes: Vec::new() };
    let dflash2 = Dflash2Deployment { draft_tokens: 7, sliding_window: 2_048, chain: Dflash2DraftChain::default() };
    for (dflash2, gib_per_rank, logged) in [(None, 80.13, 21.00), (Some(&dflash2), 74.64, 18.69)] {
        let bridge = PerfApiBridge::structure_only().answering_misses();
        let built = data_parallel::build("glm54".to_string(), &model, &parallel, &ExpertDemand::uniform(256), dflash2, &bridge).unwrap();
        let options = KvAccountingOptions { prefix_caching: true, max_in_flight_tokens: Some(2 * 2_048), ..Default::default() };
        let budget = (gib_per_rank * f64::from(1_u32 << 30)) as u64;
        let concurrency = KvAccounting::resolve(&SpeculativeUnifiedModel::kv_cache_layout(&built), options, budget).unwrap().concurrency_at(131_072);
        assert!((concurrency / logged - 1.0).abs() < 0.005, "{concurrency} vs {logged}");
    }
}
