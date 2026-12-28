//! The SGLang TP deployment against its golden, by the rules in [`super::tests`].

use crate::contract::{ArchGroupInput, IterwiseUnifiedModel};
use crate::unison::model::glm52::config::Glm52MtpMode;
use crate::arch::glm52_sglang_nvfp4_tp_dsa_moe as original;
use crate::unison::model::glm52::sglang_rules::Glm52SglangNvfp4TpDsaMoeParallel;
use crate::timing::PerfApiBridge;
use crate::unison::compile::LayerFolding;
use crate::unison::model::arch_comparison::{contexts, group, comparison_bridge, ComparedDeployment};
use crate::unison::model::golden::Golden;

use super::sglang_tensor_parallel;
use super::tests::{batches, indexer_split_prefills, model_cfg, Routing, BODY_LAYERS, GPU};

const POPULARITY: &str = "glm52_nvfp4/sglang/diverse_100/capture/20260829/popularity.json";
const MTP_MODES: [Glm52MtpMode; 3] = [Glm52MtpMode::Off, Glm52MtpMode::FullIndex, Glm52MtpMode::IndexShare];

fn compared(tp_size: u16, max_model_len: u32, mtp_mode: Glm52MtpMode, routing: Routing, bridge: &PerfApiBridge) -> ComparedDeployment {
    let model = model_cfg();
    let demand = routing.demand(0..BODY_LAYERS, 1, 1);
    let parallel = Glm52SglangNvfp4TpDsaMoeParallel { tp_size, max_model_len, gpu_name: GPU.to_string() };
    let configs = original::build_configs(&model, &parallel, &demand, false, mtp_mode).unwrap();
    let before = original::build("glm".to_string(), original::resolve_configs(&configs), bridge).unwrap();
    let after = sglang_tensor_parallel::build("glm".to_string(), &model, &parallel, &demand, mtp_mode, LayerFolding::AllIdentical, bridge).unwrap();
    let tree = before.cost_tree();
    ComparedDeployment::new(&format!("sglang tp{tp_size} max_model_len={max_model_len} mtp={mtp_mode:?}"), before, tree, after)
}

#[test]
fn sglang_structure_matches_original() {
    let mut golden = Golden::open("glm52/sglang_structure_matches_original");
    for (tp_size, max_model_len) in [(2, 65_536), (4, 8_192), (4, 1_048_576), (8, 131_072)] {
        MTP_MODES.iter().for_each(|&mode| compared(tp_size, max_model_len, mode, Routing::Uniform, &PerfApiBridge::structure_only()).assert_same_structure(&mut golden));
    }
    golden.finish();
}

/// SGLang launches once per request: vLLM's logits budget does not apply.
#[test]
fn sglang_indexer_launches_match_original() {
    let mut golden = Golden::open("glm52/sglang_indexer_launches_match_original");
    let deployment = compared(4, 1_048_576, Glm52MtpMode::Off, Routing::Uniform, &PerfApiBridge::structure_only());
    let batches: Vec<_> = indexer_split_prefills(1_048_576).into_iter().map(|(name, prefills)| (name, vec![group(&prefills, &[2_000])])).collect();
    deployment.assert_same_metrics(&mut golden, &batches);
    golden.finish();
}

#[test]
fn sglang_rejects_the_same_inputs() {
    let max_model_len = 131_072;
    let deployment = compared(4, max_model_len, Glm52MtpMode::Off, Routing::Uniform, &PerfApiBridge::structure_only());
    let good = group(&[(0, 5)], &[9]);
    let groups = [good.clone(), group(&[(3, 0)], &[]), group(&[], &[0]), group(&[], &[max_model_len + 1]), group(&[(max_model_len, 1)], &[]),
        ArchGroupInput { batch_tokens: 7, ..good.clone() }, ArchGroupInput { prefill_tokens: 6, ..good.clone() }, ArchGroupInput { decode_tokens: 2, ..good }];
    let mut golden = Golden::open("glm52/sglang_rejects_the_same_inputs");
    deployment.assert_same_acceptance(&mut golden, &groups.map(|group| deployment.batch(&[group])));
    golden.finish();
    // An empty iteration is rejected, as in tensor_parallel.
    assert!(deployment.after.check_input(&deployment.batch(&[group(&[], &[])])).is_err());
}

#[test]
#[ignore = "要 profile.db"]
fn sglang_metrics_match_original() {
    let mut golden = Golden::open("glm52/sglang_metrics_match_original");
    let deployments = [4_u16, 8].into_iter().flat_map(|tp_size| [8_192_u32, 65_536, 131_072, 262_144, 524_288, 1_048_576].map(|max_model_len| (tp_size, max_model_len)));
    for (tp_size, max_model_len) in deployments {
        for mode in MTP_MODES {
            let build = |bridge: &PerfApiBridge| compared(tp_size, max_model_len, mode, Routing::Popularity(POPULARITY), bridge);
            let name = format!("sglang tp{tp_size} max_model_len={max_model_len} mtp={mode:?}");
            let bridge = comparison_bridge(&name, |bridge| drop(build(bridge)));
            let deployment = build(&bridge);
            deployment.assert_same_metrics(&mut golden, &all_batches(max_model_len));
        }
    }
    golden.finish();
}

/// The shared batches, plus both sides of the fusion limit (2048 rows), and mixed batches where the body is split while the MTP layer is
/// fused and where both are split.
fn all_batches(max_model_len: u32) -> Vec<(&'static str, Vec<ArchGroupInput>)> {
    let decodes = |count: u32| -> Vec<u32> { contexts(count, 3_000).into_iter().map(|context| context.min(max_model_len)).collect() };
    let limits = [("prefill 2048", group(&[(0, 2_048)], &[])), ("prefill 2049", group(&[(0, 2_049)], &[])), ("混合 2049", group(&[(0, 2_009)], &decodes(40))),
        ("decode ×2049", group(&[], &decodes(2_049)))];
    batches(max_model_len).into_iter().chain(limits).map(|(name, group)| (name, vec![group])).collect()
}

#[test]
#[ignore = "要 profile.db，用 --release 跑"]
fn sglang_eval_time() {
    let batches = all_batches(131_072);
    compared(4, 131_072, Glm52MtpMode::Off, Routing::Popularity(POPULARITY), &PerfApiBridge::new().unwrap()).print_eval_time(&[&batches[1], &batches[7]]);
}
