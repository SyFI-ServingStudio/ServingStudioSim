//! The config and what the tests of several programs share: checkpoints, deployments, demand and batches. The numbers of every deployment
//! are in `tests/golden/arch/deployments/minimax_m4_*`.

use engine::contract::{ArchGroupInput, IterwiseUnifiedModel, SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel, UnifiedArchInput};
use engine::model::dspark_draft::DsparkConfig;
use engine::model::spec::RoutingKind;
use engine::timing::bridge::DType;
use engine::timing::expert_demand::ExpertDemand;
use engine::timing::expert_placement::SlotPlacement;
use engine::timing::routing::RoutingDistribution;
use model_testing::test_support::{config_file, repository_root, tree_from, Evaluated};

use crate::config::{
    expert_placement, index_key_bytes, nvfp4_expert_bytes, AttentionPlacement, AttentionPrologue, DcpExchange, IndexerSplit, MinimaxM4Backends, MinimaxM4ModelCfg,
    MinimaxM4Parallel,
};

// ───────────────────────── Deployments ─────────────────────────

pub(crate) fn load_target() -> MinimaxM4ModelCfg {
    MinimaxM4ModelCfg::from_json(&config_file("minimax_m4.json")).unwrap()
}

pub(crate) fn load_draft() -> DsparkConfig {
    DsparkConfig::from_json(&config_file("minimax_m4_dspark.json")).unwrap()
}

pub(crate) fn parallel(tp: u16, dp: u16) -> MinimaxM4Parallel {
    MinimaxM4Parallel {
        tp_size: tp,
        dp_size: dp,
        gpu_name: "NVIDIA B300".to_string(),
        max_model_len: 262_144,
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
    }
}

pub(crate) fn demand(m: &MinimaxM4ModelCfg) -> ExpertDemand {
    ExpertDemand::popularity(
        &RoutingDistribution::uniform(m.n_routed_experts),
        m.num_moe_layers(),
    )
}

/// The expert popularity used in the report (the same file as the smoke preset).
pub(crate) fn report_demand(model: &MinimaxM4ModelCfg, ranks: u16) -> ExpertDemand {
    let path = repository_root().join("model/expert_popularity/minimax_m4_borrowed_dsv41flash_dspark_k5.popularity.json");
    let routing = engine::model::routing::resolve_routing_source(RoutingKind::Popularity, None, model.n_routed_experts, ranks, model.num_moe_layers(),
        model.num_experts_per_tok, path.to_str()).unwrap();
    ExpertDemand::popularity(&routing, model.num_moe_layers())
}

/// Common part of the report's smoke presets: 1M context, 8192 rows per step, fused communication always a candidate.
pub(crate) fn report(tp: u16, dp: u16, draft_tokens: u32) -> MinimaxM4Parallel {
    MinimaxM4Parallel { max_model_len: 1 << 20, draft_tokens, expert_placement: expert_placement(0, false), ..parallel(tp, dp) }
}

// ───────────────────────── Config and KV layout ─────────────────────────

#[test]
fn config_reproduces_the_reports_parameter_counts() {
    let m = load_target();
    assert_eq!((m.num_dense_layers(), m.num_moe_layers()), (4, 64));
    // Report: 2.74T total, 66B active (dense intermediate 20480 as released).
    let total = m.total_params() as f64 / 1e12;
    let active = m.active_params() as f64 / 1e9;
    assert!((total - 2.74).abs() < 0.01, "total {total:.3}T");
    assert!((active - 66.0).abs() < 0.5, "active {active:.2}B");
    let d = load_draft();
    assert_eq!(
        (d.num_hidden_layers, d.block_size, d.num_aux_layers),
        (5, 7, 5)
    );
    assert_eq!(d.layer_dtype, DType::Mxfp8E4m3);
}

/// EPLB: each rank holds `(E + R) / ep` whole NVFP4 expert slots.
#[test]
fn redundant_experts_add_whole_slots_to_each_ranks_weights() {
    let m = load_target();
    let slot = u64::from(m.num_moe_layers()) * nvfp4_expert_bytes(m.expert_params());
    for ep in [8u32, 32, 64] {
        let base = m.per_gpu_weight_bytes(1, ep, 0);
        for r in [ep, 2 * ep] {
            assert_eq!(
                m.per_gpu_weight_bytes(1, ep, r) - base,
                u64::from(r / ep) * slot,
                "ep {ep} r {r}"
            );
        }
    }
    assert_eq!(
        m.per_gpu_weight_bytes(1, 32, 0) - m.per_gpu_weight_bytes(1, 64, 0),
        (384 / 32 - 384 / 64) * slot
    );
}

#[test]
fn expert_placement_follows_the_dsv41_keys() {
    assert_eq!(expert_placement(0, false), SlotPlacement::Contiguous);
    assert_eq!(
        expert_placement(32, false),
        SlotPlacement::Eplb { num_redundant: 32 }
    );
    assert_eq!(
        expert_placement(64, true),
        SlotPlacement::ForcedBalance { num_redundant: 64 }
    );
}

#[test]
fn exchange_modes_parse_and_fused_needs_its_wait() {
    assert_eq!(
        DcpExchange::parse("fused", 26.5).unwrap(),
        DcpExchange::Fused { sync_ns: 26_500 }
    );
    assert_eq!(DcpExchange::parse("nccl", 0.0).unwrap(), DcpExchange::Nccl);
    assert_eq!(DcpExchange::parse("none", 0.0).unwrap(), DcpExchange::Off);
    assert!(DcpExchange::parse("fused", 0.0).is_err());
    assert!(DcpExchange::parse("nccl", 3.0).is_err());
    assert!(DcpExchange::parse("ring", 0.0).is_err());
}

#[test]
fn index_key_is_fp4_values_plus_e4m3_scales() {
    assert_eq!(index_key_bytes(128), 72);
}

// ───────────────────────── Batches ─────────────────────────

/// One attention DP group: prefill chunks, and decode requests as (context, verify rows).
#[derive(Clone, Default)]
pub(crate) struct Group {
    pub prefills: Vec<(u32, u32)>,
    pub decodes: Vec<(u32, u32)>,
}

impl Group {
    pub fn speculative(&self) -> SpeculativeArchGroupInput {
        let prefill_tokens = self.prefills.iter().map(|chunk| chunk.1).sum();
        let decode_tokens = self.decodes.iter().map(|decode| decode.1).sum();
        SpeculativeArchGroupInput {
            batch_tokens: prefill_tokens + decode_tokens,
            prefill_tokens,
            decode_tokens,
            prefill_chunk_pairs: self.prefills.clone(),
            decode_requests: self.decodes.iter().map(|&(kv_len, query_len)| SpeculativeDecodeInput { kv_len, query_len, committed_rows: 1 }).collect(),
            total_kv_len: self.decodes.iter().map(|decode| decode.0).sum(),
        }
    }
    pub fn iterwise(&self) -> ArchGroupInput {
        let group = self.speculative();
        ArchGroupInput {
            batch_tokens: group.batch_tokens,
            prefill_tokens: group.prefill_tokens,
            decode_tokens: group.decode_tokens,
            prefill_chunk_pairs: group.prefill_chunk_pairs,
            decode_kv_lens: self.decodes.iter().map(|decode| decode.0).collect(),
            total_kv_len: group.total_kv_len,
        }
    }
}

pub(crate) fn decodes(count: u32, first_context: u32, rows: u32) -> Vec<(u32, u32)> {
    (0..count).map(|index| (first_context + 1009 * index, rows)).collect()
}

pub(crate) fn groups_of(pattern: &[Group], count: u16) -> Vec<Group> {
    (0..usize::from(count)).map(|index| pattern[index % pattern.len()].clone()).collect()
}

pub(crate) fn speculative_input(groups: &[Group], draft_tokens: u32) -> SpeculativeArchInput {
    SpeculativeArchInput { draft_tokens, groups: groups.iter().map(Group::speculative).collect(), tokens_per_source_rank: vec![], dsa_cp: Vec::new() }
}

pub(crate) fn iterwise_input(groups: Vec<ArchGroupInput>, broadcasts: Vec<u32>) -> UnifiedArchInput {
    UnifiedArchInput { redistributed_prefix_tokens: broadcasts, back_pass: None, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups }
}

pub(crate) fn evaluate_iterwise(model: &dyn IterwiseUnifiedModel, input: &UnifiedArchInput) -> Evaluated {
    let evaluated = Evaluated::iterwise(model, tree_from(model.cost_log_manifest()), input);
    // Evaluating without logging Inputs gives the same metrics.
    let (mut plain_slots, mut plain_scratch) = (Vec::new(), Vec::new());
    assert_eq!(format!("{:?}", model.eval_iter(input, &mut plain_slots, &mut plain_scratch)), format!("{:?}", evaluated.total));
    evaluated
}

pub(crate) fn evaluate_speculative(model: &dyn SpeculativeUnifiedModel, input: &SpeculativeArchInput) -> Evaluated {
    model.check_input(input).unwrap();
    let evaluated = Evaluated::new(tree_from(model.cost_log_manifest()), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(input, slots, scratch, inputs));
    let (mut plain_slots, mut plain_scratch) = (Vec::new(), Vec::new());
    assert_eq!(format!("{:?}", model.eval_speculative_iter(input, &mut plain_slots, &mut plain_scratch)), format!("{:?}", evaluated.total));
    evaluated
}

pub(crate) fn chunk_input(chunks: &[(u32, u32)], redistributed_prefixes: &[u32]) -> UnifiedArchInput {
    iterwise_input(vec![Group { prefills: chunks.to_vec(), decodes: vec![] }.iterwise()], redistributed_prefixes.to_vec())
}
