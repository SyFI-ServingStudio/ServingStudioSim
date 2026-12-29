use crate::arch_selector::config::IterArchSel;
use contract::kv_layout::{KvGrowth, ModelRole};
use contract::SpeculativeUnifiedModel;
use model_shared::dspark_draft::DsparkConfig;
use crate::models::minimax_m4::config::{AttentionPlacement, AttentionPrologue, IndexerSplit, MinimaxM4Backends, MinimaxM4ModelCfg, MinimaxM4Parallel};
use crate::models::minimax_m4::programs::ep_moe::{self, UnisonMinimaxM4Model};
use crate::models::test_support::config_file;
use kernel::expert_demand::ExpertDemand;
use kernel::expert_placement::SlotPlacement;
use kernel::routing::RoutingDistribution;
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use crate::worker::kv::check_handoff_layouts;

/// 1M context, 7 draft tokens.
fn build_dspark(tp_size: u16, dp_size: u16) -> UnisonMinimaxM4Model {
    let model = MinimaxM4ModelCfg::from_json(&config_file("minimax_m4.json")).unwrap();
    let draft = DsparkConfig::from_json(&config_file("minimax_m4_dspark.json")).unwrap();
    let parallel = MinimaxM4Parallel {
        tp_size,
        dp_size,
        gpu_name: "NVIDIA B300".to_string(),
        max_model_len: 1 << 20,
        max_batch_tokens: 8192,
        cudagraph_capture_sizes: vec![],
        draft_tokens: 7,
        fused_ag_min_rows: u32::MAX,
        fused_rs_min_rows: u32::MAX,
        attention_prologue: AttentionPrologue::Fused,
        indexer_split: IndexerSplit::Replicated,
        attention: AttentionPlacement::HeadParallel,
        draft_nccl_all_reduce: false,
        expert_placement: SlotPlacement::Contiguous,
        backends: MinimaxM4Backends::default(),
    };
    let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(model.n_routed_experts), model.num_moe_layers());
    ep_moe::build("m4".into(), &model, &draft, parallel, &demand, None, LayerFolding::AllIdentical, &PerfApiBridge::structure_only().answering_misses()).unwrap()
}

/// Catches the draft window blocking a hand-off no prefill sends it in, the decode's own accounting changing with it, or the exception
/// widening to a target part.
#[test]
fn a_minimax_m4_handoff_takes_the_draft_window_as_state_the_decode_builds() {
    for (tensor_parallel_size, data_parallel_size) in [(1, 8), (8, 1), (1, 64)] {
        let model = build_dspark(tensor_parallel_size, data_parallel_size);
        let own = SpeculativeUnifiedModel::kv_cache_layout(&model);
        assert_eq!(own.parts.iter().find(|part| part.name == "dspark_draft").unwrap().growth, KvGrowth::SlidingWindow { window_tokens: 2048 });
        // The prefill caches the target alone.
        let mut sent = own.clone();
        sent.parts.retain(|part| part.model == ModelRole::Target);
        let receiver = model.handoff_receiver_layout();
        let check = check_handoff_layouts(&[sent.clone()], &receiver).unwrap();
        assert_eq!(check.receiver_only_parts, ["dspark_draft"]);
        // 5 layers x K and V x 256 BF16 columns = 5120 B per token of the window.
        assert_eq!((check.sent_state_bytes, check.received_state_bytes), (0, 2048 * 5120));
        assert!(check_handoff_layouts(&[sent.clone()], &own).is_err());
        // Every target part must still match.
        for name in ["msa2_kv", "msa2_index"] {
            let (mut missing, mut resized) = (sent.clone(), sent.clone());
            missing.parts.retain(|part| part.name != name);
            assert!(check_handoff_layouts(&[missing], &receiver).is_err(), "{name}");
            resized.parts.iter_mut().find(|part| part.name == name).unwrap().bytes_per_entry *= 2;
            assert!(check_handoff_layouts(&[resized], &receiver).is_err(), "{name}");
        }
    }
}

/// Catches the selector params not reaching the config, or the GLM
/// reader picking up an M4 tag.
#[test]
fn the_m4_tags_parse_their_hisparse_params() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m4_miss.json");
    std::fs::write(
        &path,
        serde_json::json!({
            "source": "unit test", "top_k": 2048, "widths": [1, 8],
            "ctx_points": [10000.0, 100000.0],
            "buffers": [{"buffer_tokens": 8192,
                "misses_per_layer": [[160.0, 320.0], [800.0, 1600.0]],
                "prefetchable_fraction": [[0.0, 0.0], [0.0, 0.0]]}]
        })
        .to_string(),
    )
    .unwrap();
    let hisparse = |sel: &IterArchSel| match sel {
        IterArchSel::MinimaxM4DpAttnEpMoeDspark(arch) => arch.hisparse().unwrap(),
        IterArchSel::MinimaxM4TpAttnEpMoeDspark(arch) => arch.hisparse().unwrap(),
        IterArchSel::MinimaxM4OwnerAttnEpMoeDspark(arch) => arch.hisparse().unwrap(),
        other => panic!("{other:?} takes no MiniMax-M4 HiSparse"),
    };
    for tag in [
        "minimax_m4_dp_attn_ep_moe_dspark",
        "minimax_m4_tp_attn_ep_moe_dspark",
        "minimax_m4_owner_attn_ep_moe_dspark",
    ] {
        let sel: IterArchSel =
            serde_json::from_value(serde_json::json!({
                "type": tag,
                "model_config": "model/config/minimax_m4.json",
                "fp8": true,
                "routing": "uniform",
                "hisparse_buffer_tokens": 8192,
                "hisparse_gpus_per_node": 8,
                "hisparse_h2d_gb_per_s": 64.0,
                "hisparse_exposed_io_fraction": 1.0,
                "hisparse_miss_table": path.to_string_lossy(),
                "hisparse_prefill": "load_once",
            }))
            .unwrap();
        let c = hisparse(&sel).unwrap();
        assert_eq!(c.buffer_tokens, 8192);
        assert_eq!(c.gpus_per_node, Some(8));
        assert_eq!(c.h2d_gb_per_s, 64.0);
        assert_eq!(c.exposed_io_fraction, 1.0);
        assert_eq!(
            c.prefill,
            op::hisparse::HisparsePrefill::LoadOnce
        );
        assert!(c.miss_table.is_some());
        let plain: IterArchSel =
            serde_json::from_value(serde_json::json!({
                "type": tag,
                "model_config": "model/config/minimax_m4.json",
                "fp8": true,
                "routing": "uniform",
            }))
            .unwrap();
        assert!(hisparse(&plain).is_none());
    }
}
