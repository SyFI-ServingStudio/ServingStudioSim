use crate::contract::IterwiseUnifiedModel;
use crate::model::glm53_flash::config::{Glm53FlashModelCfg, Glm53FlashVllmParallel};
use crate::model::glm53_flash::programs::tensor_parallel::{self, UnisonGlm53FlashTpModel};
use crate::model::test_support::config_file;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::routing::RoutingDistribution;
use crate::timing::PerfApiBridge;
use crate::unison::compile::LayerFolding;
use crate::unison::config_constants::ConfigConstants;
use crate::worker::kv::{KvAccounting, KvAccountingOptions};

/// Eager, no graph padding.
fn built_tp4() -> UnisonGlm53FlashTpModel {
    let model = Glm53FlashModelCfg::from_json(&config_file("glm53_flash.json")).unwrap();
    let parallel = Glm53FlashVllmParallel {
        tp_size: 4,
        enable_expert_parallel: true,
        max_model_len: 8192,
        gpu_name: "NVIDIA B200".into(),
        cudagraph_capture_sizes: Vec::new(),
        kernel_path: Default::default(),
    };
    let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
    tensor_parallel::build("unified".into(), &model, &parallel, &demand, &ConfigConstants::default(), LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).unwrap()
}

/// The fork's "Maximum concurrency for N tokens per request" at TP4 with
/// prefix caching on, so the KDA state runs in align mode (the estimate
/// counts one more state block per request).
#[test]
fn glm53_flash_kv_cache_layout_reproduces_vllms_logged_concurrency() {
    let layout = built_tp4().kv_cache_layout();
    for (gib_per_rank, max_model_len, max_batch_tokens, logged) in [
        (64.11, 8192, 2048, 405.85),
        (58.42, 524_288, 2048, 19.23),
        (63.9, 131_072, 8192, 75.13),
        (6_871_947_673.0 / f64::from(1u32 << 30), 65_536, 2048, 13.15),
        (5_315_022_028.0 / f64::from(1u32 << 30), 262_144, 2048, 3.13),
    ] {
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * max_batch_tokens),
            prefix_caching: true,
            ..Default::default()
        };
        let budget = (gib_per_rank * f64::from(1u32 << 30)) as u64 * 4;
        let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
        let concurrency = accounting.concurrency_at(max_model_len);
        assert!(
            (concurrency / logged - 1.0).abs() < 0.005,
            "{gib_per_rank} GiB at {max_model_len}: {concurrency} vs {logged}"
        );
    }
}
