//! The all-to-all deployment (H200) against its golden, by the rules in [`super::tests`].

use crate::arch_selector::routing::resolve_routing_source;
use crate::arch_selector::config::RoutingKind;
use crate::contract::ArchGroupInput;
use crate::unison::model::glm52::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::arch::glm52_vllm_dsa_moe as original;
use crate::unison::model::glm52::all_to_all_rules::Glm52VllmDsaMoeParallel;
use crate::timing::PerfApiBridge;
use crate::unison::compile::LayerFolding;
use crate::unison::model::arch_comparison::{config_file, contexts, group, hub_file, comparison_bridge, ComparedDeployment};
use crate::unison::model::golden::Golden;

use super::all_to_all;
use super::tests::{indexer_split_prefills, BODY_LAYERS};

const POPULARITY: &str = "c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/glm52_fp8/vllm/ctx8k_out1k/capture/20260803/popularity.json";
const MTP_MODES: [Glm52MtpMode; 3] = [Glm52MtpMode::Off, Glm52MtpMode::FullIndex, Glm52MtpMode::IndexShare];

fn compared(ep_size: u16, fp8: bool, mtp_mode: Glm52MtpMode, popularity: Option<&str>, bridge: &PerfApiBridge) -> ComparedDeployment {
    let model = Glm52ModelCfg::from_json(&config_file(if fp8 { "glm52_fp8.json" } else { "glm52.json" })).unwrap();
    let kind = if popularity.is_some() { RoutingKind::Popularity } else { RoutingKind::Uniform };
    let path = popularity.map(hub_file);
    let routing = resolve_routing_source(kind, None, 256, ep_size, BODY_LAYERS as u32, 8, path.as_deref()).unwrap();
    let parallel = Glm52VllmDsaMoeParallel { ep_size, nvl_num_gpu: ep_size.min(8), gpu_name: "NVIDIA H200".to_string() };
    let configs = original::build_configs(&model, &parallel, &routing, fp8, mtp_mode).unwrap();
    let before = original::build("glm".to_string(), original::resolve_configs(&configs), bridge).unwrap();
    let after = all_to_all::build("glm".to_string(), &model, &parallel, &routing, fp8, mtp_mode, LayerFolding::AllIdentical, bridge).unwrap();
    let tree = before.cost_tree();
    ComparedDeployment::new(&format!("a2a ep{ep_size} fp8={fp8} mtp={mtp_mode:?} popularity={}", popularity.is_some()), before, tree, after)
}

#[test]
fn all_to_all_structure_matches_original() {
    let mut golden = Golden::open("glm52/all_to_all_structure_matches_original");
    for ep_size in [2, 4, 8, 16] {
        for fp8 in [true, false] {
            MTP_MODES.iter().for_each(|&mode| compared(ep_size, fp8, mode, None, &PerfApiBridge::structure_only()).assert_same_structure(&mut golden));
        }
    }
    MTP_MODES.iter().for_each(|&mode| compared(8, true, mode, Some(POPULARITY), &PerfApiBridge::structure_only()).assert_same_structure(&mut golden));
    golden.finish();
}

#[test]
fn all_to_all_indexer_launches_match_original() {
    let mut golden = Golden::open("glm52/all_to_all_indexer_launches_match_original");
    let deployment = compared(8, true, Glm52MtpMode::Off, None, &PerfApiBridge::structure_only());
    let batches: Vec<_> = indexer_split_prefills(1_048_576).into_iter().map(|(name, prefills)| (name, vec![group(&prefills, &[2_000]); 8])).collect();
    deployment.assert_same_metrics(&mut golden, &batches);
    golden.finish();
}

/// Ranks that differ, idle ranks, prefill only, mixed, short appends, contexts at the limit, an empty iteration.
fn batches(rank_count: usize) -> Vec<(&'static str, Vec<ArchGroupInput>)> {
    let fill = |groups: Vec<ArchGroupInput>| groups.into_iter().cycle().take(rank_count).collect::<Vec<_>>();
    let idle = || group(&[], &[]);
    let one_busy = |busy: ArchGroupInput| {
        let mut groups = vec![idle(); rank_count];
        groups[1] = busy;
        groups
    };
    vec![
        ("decode 各 rank 不同", fill(vec![group(&[], &contexts(7, 3_000)), group(&[], &contexts(30, 9_000)), group(&[], &[2_000])])),
        ("decode ×64 一样忙", fill(vec![group(&[], &contexts(64, 9_000))])),
        ("只有一个 rank 一个 decode", one_busy(group(&[], &[2_000]))),
        ("只有一个 rank prefill", one_busy(group(&[(0, 8_192)], &[]))),
        ("prefill 带前缀，有空 rank", fill(vec![group(&[(4_096, 2_048), (100, 700)], &[]), idle(), group(&[(0, 900)], &[])])),
        ("混合", fill(vec![group(&[(2_000, 900), (0, 77)], &contexts(40, 3_000)), group(&[], &contexts(12, 20_000))])),
        ("短 append", fill(vec![group(&[(5_000, 1), (0, 1)], &contexts(7, 3_000)), group(&[(5_000, 1)], &[])])),
        ("上下文到顶", fill(vec![group(&[(1_048_567, 9)], &[1_048_576, 1])])),
        ("空迭代", vec![idle(); rank_count]),
    ]
}

#[test]
#[ignore = "要 profile.db"]
fn all_to_all_metrics_match_original() {
    let mut golden = Golden::open("glm52/all_to_all_metrics_match_original");
    for (fp8, popularity) in [(true, Some(POPULARITY)), (true, None), (false, Some(POPULARITY)), (false, None)] {
        for mode in MTP_MODES {
            let name = format!("a2a ep8 fp8={fp8} mtp={mode:?} popularity={}", popularity.is_some());
            let bridge = comparison_bridge(&name, |bridge| drop(compared(8, fp8, mode, popularity, bridge)));
            let deployment = compared(8, fp8, mode, popularity, &bridge);
            deployment.assert_same_metrics(&mut golden, &batches(8));
        }
    }
    golden.finish();
}

#[test]
#[ignore = "要 profile.db，用 --release 跑"]
fn all_to_all_eval_time() {
    let batches = batches(8);
    let batch = |name: &str| batches.iter().find(|(batch_name, _)| batch_name.starts_with(name)).unwrap();
    compared(8, true, Glm52MtpMode::Off, Some(POPULARITY), &PerfApiBridge::new().unwrap()).print_eval_time(&[batch("decode 各"), batch("混合")]);
}
