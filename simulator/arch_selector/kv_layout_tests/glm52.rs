use contract::kv_layout::KvCacheLayout;
use contract::SpeculativeUnifiedModel;
use model_shared::dflash2_draft::Dflash2DraftChain;
use crate::models::glm52::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::models::glm52::dflash2::Dflash2Deployment;
use crate::models::glm52::loop_config::LoopedModelCfg;
use crate::models::glm52::programs::looped_data_parallel::{self, LoopedDataParallel};
use crate::models::glm52::programs::tensor_parallel::{self, UnisonGlm52TpModel};
use crate::models::glm52::vllm_rules::{kv_cache_layout, Glm52VllmNvfp4DsaMoeParallel};
use crate::models::test_support::config_file;
use kernel::expert_demand::ExpertDemand;
use kernel::routing::RoutingDistribution;
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use crate::worker::kv::{KvAccounting, KvAccountingOptions};

fn dflash2_tp4(sliding_window: u32) -> UnisonGlm52TpModel {
    let config = Glm52ModelCfg::from_json(&config_file("glm52_nvfp4.json")).unwrap();
    let parallel = Glm52VllmNvfp4DsaMoeParallel { ep_size: 4, nvl_num_gpu: 4, max_model_len: 131_072, gpu_name: "NVIDIA B200".to_string(), cudagraph_capture_sizes: Vec::new() };
    let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(256), 75);
    let dflash2 = Dflash2Deployment { draft_tokens: 7, sliding_window, chain: Dflash2DraftChain::default() };
    tensor_parallel::build_dflash2("glm".to_string(), &config, &parallel, &demand, &dflash2, LayerFolding::AllIdentical, &PerfApiBridge::structure_only().answering_misses()).unwrap()
}

/// The fork's (892da082) "GPU KV cache size" and "Maximum concurrency for
/// N tokens per request" at TP4, without and with five MTP drafts. An
/// older vLLM gave every layer an index key (55,224 B per rank and token);
/// this one gives it only to the layers that compute top-k.
#[test]
fn glm52_kv_cache_layout_reproduces_vllms_logged_concurrency() {
    for (gib_per_rank, max_model_len, mtp_mode, logged_tokens, logged) in [
        (41.58, 131_072, Glm52MtpMode::Off, 935_872, 7.14),
        (35.26, 131_072, Glm52MtpMode::Off, 793_600, 6.05),
        (34.49, 131_072, Glm52MtpMode::FullIndex, 764_992, 5.84),
        (11.89, 8192, Glm52MtpMode::FullIndex, 263_616, 32.18),
    ] {
        let layout = kv_cache_layout(4, mtp_mode);
        let budget = (gib_per_rank * f64::from(1u32 << 30)) as u64 * 4;
        let tokens = budget / layout.per_token_bytes();
        assert!(
            (tokens as f64 / f64::from(logged_tokens) - 1.0).abs() < 0.005,
            "{gib_per_rank} GiB {mtp_mode:?}: {tokens} vs {logged_tokens} tokens"
        );
        let options = KvAccountingOptions {
            prefix_caching: true,
            ..Default::default()
        };
        let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
        let concurrency = accounting.concurrency_at(max_model_len);
        assert!(
            (concurrency / logged - 1.0).abs() < 0.005,
            "{gib_per_rank} GiB {mtp_mode:?}: {concurrency} vs {logged}"
        );
        // `kv_cache.json` reports the same two numbers.
        let report = crate::worker::kv::kv_cache_report(&accounting, Some(max_model_len as u32)).result;
        assert_eq!(report.capacity_tokens, Some(tokens));
        assert_eq!(report.max_concurrency_at_max_model_len, Some(concurrency));
    }
}

/// The window bounds what the draft attends to, not what it stores: vLLM cannot unify the draft's page size with the MLA latent's, so
/// it allocates the draft layers "as full attention for cache allocation". At 131_072 tokens a 2048 window would hide 64x of it.
#[test]
fn glm52_dflash2_kv_capacity_matches_the_engine_log() {
    for sliding_window in [512, 131_072] {
        let layout = SpeculativeUnifiedModel::kv_cache_layout(&dflash2_tp4(sliding_window));
        // Six layers x 8 KV heads x 128 x (K and V), FP8, over the four ranks.
        let draft_bytes = 6 * 8 * 128 * 2;
        let draft = KvCacheLayout { parts: layout.parts.iter().filter(|part| part.name == "dflash2_draft").cloned().collect(), ..layout.clone() };
        assert_eq!(draft.per_token_bytes(), draft_bytes);
        // Each rank stores the 78 latents and the 21 index keys whole.
        assert_eq!(layout.per_token_bytes(), 4 * (78 * 576 + 21 * 132) + draft_bytes);
        // vLLM's GLM-5.3 DFlash2 logs at 131_072 tokens: "GPU KV cache size: 779,136 tokens ... 5.94x" with 36.84 GiB a rank.
        for (gib_per_rank, logged_tokens, logged_concurrency) in [(36.84, 779_136.0, 5.94), (43.17, 912_832.0, 6.96)] {
            let budget = (gib_per_rank * f64::from(1_u32 << 30)) as u64 * 4;
            let tokens = (budget / layout.per_token_bytes()) as f64;
            assert!((tokens / logged_tokens - 1.0).abs() < 0.005, "{tokens} vs {logged_tokens}");
            let accounting = KvAccounting::resolve(&layout, KvAccountingOptions { prefix_caching: true, ..Default::default() }, budget).unwrap();
            let concurrency = accounting.concurrency_at(131_072);
            assert!((concurrency / logged_concurrency - 1.0).abs() < 0.005, "{concurrency} vs {logged_concurrency}");
        }
    }
}

/// GLM-5.4 on vLLM c314ea5e at DP8, 131_072 tokens and 2_048-token steps: "Extended KV cache to 44411 blocks (80.13 GiB)" and
/// "21.00x", then with seven DFlash2 drafts "41368 blocks (74.64 GiB)" and "18.69x". The draft keeps its window only.
#[test]
fn glm54_kv_capacity_matches_the_engine_log() {
    let looped = LoopedModelCfg::from_json(&config_file("glm54_nvfp4.json")).unwrap();
    let parallel = LoopedDataParallel { ep_size: 8, max_model_len: 131_072, gpu_name: "NVIDIA B200".to_string(), cudagraph_capture_sizes: Vec::new() };
    let dflash2 = Dflash2Deployment { draft_tokens: 7, sliding_window: 2_048, chain: Dflash2DraftChain::default() };
    for (dflash2, gib_per_rank, logged) in [(None, 80.13, 21.00), (Some(&dflash2), 74.64, 18.69)] {
        let bridge = PerfApiBridge::structure_only().answering_misses();
        let model = looped_data_parallel::build("glm54".to_string(), &looped, &parallel, &ExpertDemand::uniform(256), dflash2, &bridge).unwrap();
        let options = KvAccountingOptions { prefix_caching: true, max_in_flight_tokens: Some(2 * 2_048), ..Default::default() };
        let budget = (gib_per_rank * f64::from(1_u32 << 30)) as u64;
        let concurrency = KvAccounting::resolve(&SpeculativeUnifiedModel::kv_cache_layout(&model), options, budget).unwrap().concurrency_at(131_072);
        assert!((concurrency / logged - 1.0).abs() < 0.005, "{concurrency} vs {logged}");
    }
}
