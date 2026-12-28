//! The hyper-connection mixer's projection widths.

use std::collections::BTreeSet;

use super::config::{PleTableResidency, Qwen4ExpCacheDtype, Qwen4ExpDemand, Qwen4ExpModelCfg, Qwen4ExpVllmParallel};
use super::*;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::routing::RoutingDistribution;
use crate::timing::PerfApiBridge;
use crate::unison::model::arch_comparison::config_file;

/// The mixer's down projection makes the 320 low-rank columns and, when a sublayer output is still to be injected, one logit per
/// stream (4) padded to 16; the last mixer has nothing to inject.
#[test]
fn mixer_down_width_pads_only_the_injection() {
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
    let shapes = |mixer: &dyn Fn(&str) -> bool, step: &str| {
        let slots = model.forward_program().tree().slots.iter().filter(|slot| slot.name.ends_with(step) && mixer(&slot.name));
        slots.map(|slot| (slot.kernel_config["k"]["value"].as_u64().unwrap(), slot.kernel_config["n"]["value"].as_u64().unwrap())).collect::<BTreeSet<_>>()
    };
    let is_final = |name: &str| name.contains("final_mixer");
    let injects = |name: &str| name.contains("attn_hc") || name.contains("mlp_hc");
    assert_eq!(shapes(&injects, ".down"), BTreeSet::from([(10_240, 336)]));
    assert_eq!(shapes(&is_final, ".down"), BTreeSet::from([(10_240, 320)]));
    assert_eq!(shapes(&|name| injects(name) || is_final(name), ".up"), BTreeSet::from([(320, 10_240)]));
}
