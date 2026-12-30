//! The hyper-connection mixer's launches and their widths.

use std::collections::BTreeSet;

use super::config::{PleTableResidency, Qwen4ExpCacheDtype, Qwen4ExpDemand, Qwen4ExpModelCfg, Qwen4ExpVllmParallel};
use super::*;
use kernel::expert_demand::ExpertDemand;
use kernel::routing::RoutingDistribution;
use kernel::PerfApiBridge;
use model_testing::test_support::config_file;

/// A mixer with a sublayer after it runs both projections fused; the last one injects nothing, so only its up projection is.
#[test]
fn only_the_last_mixer_projects_down_alone() {
    let config = Qwen4ExpModelCfg::from_json(&config_file("qwen3_8_flash_next_nvfp4.json")).unwrap();
    let parallel = Qwen4ExpVllmParallel {
        max_model_len: 131_072,
        gpu_name: "NVIDIA B200".into(),
        cudagraph_capture_sizes: vec![],
        draft_tokens: 3,
        kv_cache_dtype: Qwen4ExpCacheDtype::Fp8,
        indexer_kv_dtype: Qwen4ExpCacheDtype::Fp8,
        ple_table_residency: PleTableResidency::HostUva,
    };
    let demand = || ExpertDemand::popularity(&RoutingDistribution::uniform(config.num_experts), 1);
    let demand = Qwen4ExpDemand { body: demand(), mtp: demand(), mtp_recurrent: demand() };
    let model = build("qwen4".into(), &config, &parallel, &demand, &PerfApiBridge::structure_only()).unwrap();
    let slots = model.forward_program().tree().slots.iter().filter(|slot| slot.name.contains("_hc.") || slot.name.contains("final_mixer"));
    let mut widths = BTreeSet::new();
    for slot in slots {
        let field = |name: &str| slot.kernel_config[name]["value"].as_u64().unwrap();
        let step = slot.name.rsplit('.').next().unwrap();
        match step {
            "down" => widths.insert((slot.name.contains("final_mixer"), step, field("k"), field("n"))),
            "down_silu" | "up_gate_mix" => widths.insert((slot.name.contains("final_mixer"), step, field("hidden_size"), field("low_rank"))),
            _ => false,
        };
    }
    let expected = [(false, "down_silu", 2_560, 320), (false, "up_gate_mix", 2_560, 320), (true, "down", 10_240, 320), (true, "up_gate_mix", 2_560, 320)];
    assert_eq!(widths, BTreeSet::from(expected));
}
