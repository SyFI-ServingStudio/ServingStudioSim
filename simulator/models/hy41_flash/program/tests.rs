//! What each kind of step launches, at which rows, and what the deployment refuses. No prices: the kernels have no rows here. The counts are
//! those of the B200 capture of the two-GPU deployment (SGLang's Hy4.1-flash image, `diverse_100`).

use std::collections::BTreeMap;

use common::Fabric;
use contract::{SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel};
use kernel::expert_demand::ExpertDemand;
use kernel::routing::RoutingDistribution;
use kernel::PerfApiBridge;
use language::config_constants::ConfigConstants;
use model_shared::spec::ModelSpec;
use model_testing::test_support::{config_file, config_values, slot_multipliers};
use serde_json::Value;

use super::{Deployment, Hy41FlashModel};
use crate::config::Hy41FlashCfg;
use crate::rules::{verify_graph_sizes, Engine};

const DRAFT_TOKENS: u32 = 7;

fn config() -> Hy41FlashCfg {
    Hy41FlashCfg::from_json(&ModelSpec { model_config: config_file("hy41_flash_nvfp4.json").display().to_string(), num_layers: None, fp8: false }).unwrap()
}

fn engine(tp_size: u32) -> Engine {
    Engine {
        gpu_name: "NVIDIA B200".into(),
        fabric: Fabric::Nvlink,
        tp_size,
        max_model_len: 131_136,
        max_running_requests: 128,
        chunked_prefill_size: 8192,
        verify_graph_sizes: verify_graph_sizes(128),
        draft_tokens: DRAFT_TOKENS,
    }
}

fn build(tp_size: u32) -> Hy41FlashModel {
    let model = config();
    let engine = engine(tp_size);
    engine.check(&model).unwrap();
    // Even routing is enough here: no test reads a price.
    let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(model.num_experts), 1);
    let constants = ConfigConstants::from_json(&config_file("hy41_flash_nvfp4.json")).unwrap();
    Hy41FlashModel::build("hy41", Deployment { engine, model, constants, demand }, &PerfApiBridge::structure_only()).unwrap()
}

/// Requests whose contexts before the step are `contexts`, and prefill chunks.
fn step(contexts: &[u32], chunks: &[(u32, u32)]) -> SpeculativeArchInput {
    let rows = DRAFT_TOKENS + 1;
    let decode_tokens = contexts.len() as u32 * rows;
    let prefill_tokens: u32 = chunks.iter().map(|&(_, append)| append).sum();
    let group = SpeculativeArchGroupInput {
        batch_tokens: decode_tokens + prefill_tokens,
        decode_tokens,
        prefill_tokens,
        total_kv_len: contexts.iter().map(|context| context + rows).sum::<u32>() + chunks.iter().map(|&(prefix, append)| prefix + append).sum::<u32>(),
        prefill_chunk_pairs: chunks.to_vec(),
        decode_requests: contexts.iter().map(|&context| SpeculativeDecodeInput { kv_len: context + rows, query_len: rows, committed_rows: 1 }).collect(),
        ..Default::default()
    };
    SpeculativeArchInput { draft_tokens: DRAFT_TOKENS, tokens_per_source_rank: vec![group.batch_tokens], groups: vec![group], drafts_unused: false, dsa_cp: Vec::new() }
}

struct Launch {
    name: String,
    kind: String,
    config: Value,
    count: u64,
    input: Value,
}

fn run(model: &Hy41FlashModel, contexts: &[u32], chunks: &[(u32, u32)]) -> Vec<Launch> {
    let batch = model.deployment.engine.iteration_batch(&step(contexts, chunks)).unwrap();
    let tree = model.compiled.tree();
    tree.slots.iter().zip(slot_multipliers(tree)).zip(model.compiled.slot_launches(&batch)).filter_map(|((slot, times), launched)| {
        let launched = launched?;
        Some(Launch {
            name: slot.name.strip_prefix("hy41.").unwrap().to_string(),
            kind: slot.kind.to_string(),
            config: config_values(&slot.kernel_config),
            count: times * u64::from(launched.repeat) * launched.inputs.len() as u64,
            input: serde_json::to_value(&launched.inputs[0]).unwrap(),
        })
    }).collect()
}

/// Launches per kernel kind, without the glue.
fn kinds(launches: &[Launch]) -> BTreeMap<&str, u64> {
    let mut kinds = BTreeMap::new();
    for launch in launches.iter().filter(|launch| launch.kind != "elementwise") {
        *kinds.entry(launch.kind.as_str()).or_default() += launch.count;
    }
    kinds
}

fn count(launches: &[Launch], name: &str) -> u64 {
    launches.iter().filter(|launch| launch.name == name).map(|launch| launch.count).sum()
}

/// One field of the kernel Input of every launch of a call; they must agree.
fn input(launches: &[Launch], name: &str, field: &str) -> Value {
    let values: Vec<&Value> = launches.iter().filter(|launch| launch.name == name).map(|launch| &launch.input[field]).collect();
    assert!(!values.is_empty() && values.iter().all(|value| *value == values[0]), "{name} {field}: {values:?}");
    values[0].clone()
}

#[test]
fn a_verification_launches_what_the_capture_did() {
    let run = run(&build(2), &[88_506, 70_113, 20_860, 125_283], &[]);
    assert_eq!(kinds(&run), BTreeMap::from([
        // 42 attention and 42 MLP sublayers, four Engram layers, the embedding and the best tokens; then the draft's 2 per layer, its
        // embedding and two per correction step.
        ("all_reduce", 42 * 2 + 4 + 2 + 5 * 2 + 1 + 7 * 2),
        ("batched_gemm", (42 + 5) * 2),
        ("dsa_indexer_q_rope_quant", 12),
        ("dsa_persistent_topk_decode", 12),
        ("dsa_pooled_index_cache_update", 12),
        ("dsa_pooled_logits_decode", 12),
        ("dsa_pooled_topk_page_table", 12),
        ("dsa_sparse_mla_attention", 42 + 5),
        ("embedding_row_gather", 1 + 1 + 7),
        // 41 routers, the head's gates and the lm_head.
        ("gemm_fp32_output", 41 + 2),
        ("hc_combine", 5),
        ("hc_fused_post_pre_rms_norm", 84),
        ("mla_rope_cache_write_query_concat", 42 + 5),
        ("nvfp4_fused_moe", 41),
        ("nvfp4_quant", 41),
        ("q_kv_rms_norm", 42 + 5),
        // Before the five standalone write-backs and the lm_head; three per draft layer, the draft's fusion and head, two per correction.
        ("rms_norm", 5 + 1 + 5 * 3 + 2 + 1 + 7 * 2),
        ("silu_and_mul", 42 + 5 + 7),
        // Four per layer, two per index layer, the dense MLP, four per MoE and the Engram projections; the draft's six per layer, fusion,
        // lm_head and three per correction.
        ("single_gemm", 42 * 4 + 12 * 2 + 2 + 41 * 4 + 4 + 5 * 6 + 2 + 7 * 3),
    ]));
    assert!(run.iter().all(|launch| !launch.name.starts_with("prefill.")));
}

#[test]
fn a_prefill_launches_what_the_capture_did() {
    let run = run(&build(2), &[], &[(32_768, 8192)]);
    assert_eq!(kinds(&run), BTreeMap::from([
        ("all_reduce", 42 * 2 + 4 + 1 + 1),
        ("batched_gemm", 42 * 2),
        ("dsa_indexer_q_rope_quant", 12),
        ("dsa_pooled_index_cache_write", 12),
        ("dsa_pooled_logits_prefill", 12),
        ("dsa_pooled_topk_page_table", 12),
        ("dsa_sparse_mla_attention", 42),
        ("embedding_row_gather", 1),
        ("gemm_fp32_output", 41 + 2),
        ("hc_combine", 5),
        ("hc_fused_post_pre_rms_norm", 84),
        ("logits_topk_by_width", 12),
        ("mla_cache_append", 42),
        ("nvfp4_fused_moe", 41),
        ("nvfp4_quant", 41),
        ("q_kv_rms_norm", 42),
        ("rms_norm", 5 + 1),
        ("rope_rotate", 42),
        ("silu_and_mul", 42),
        ("single_gemm", 42 * 4 + 12 * 2 + 2 + 41 * 4 + 4),
    ]));
    assert!(run.iter().all(|launch| launch.name.starts_with("prefill.")));
    assert_eq!(input(&run, "prefill.head.lm_head", "m"), 1);
}

/// Most boundaries write one output back and mix the next input in one launch.
#[test]
fn only_the_boundaries_around_engram_and_the_ends_are_split() {
    let run = run(&build(2), &[900], &[]);
    let fused = |fused: bool| run.iter().filter(|launch| launch.kind == "hc_fused_post_pre_rms_norm" && launch.config["fused_post"] == fused).map(|launch| launch.count).sum::<u64>();
    assert_eq!((fused(true), fused(false)), (79, 5));
    assert_eq!((count(&run, "verify.engram.hc_post"), count(&run, "verify.head.hc_post")), (4, 1));
}

#[test]
fn index_layers_and_the_draft_have_half_the_window_layers_heads() {
    let run = run(&build(2), &[900], &[]);
    let heads = |call: &str| run.iter().find(|launch| launch.name == call).unwrap().config["num_heads"].clone();
    assert_eq!([heads("verify.attn.sparse_mla"), heads("draft.attn.sparse_mla"), heads("verify.attn.window_mla")], [16, 16, 32]);
}

/// Linears, norms and experts run the graph's rows; the index and the attention only those of the requests it holds.
#[test]
fn a_graph_pads_the_rows_but_not_the_contexts() {
    let run = run(&build(2), &[900; 9], &[]);
    assert_eq!((input(&run, "verify.attn.wo", "m"), input(&run, "verify.ffn.experts", "num_tokens"), input(&run, "draft.attn.wo", "m")), (80.into(), 80.into(), 70.into()));
    assert_eq!((input(&run, "draft.correction.step6.output", "m"), input(&run, "verify.attn.index.key_update", "num_requests")), (10.into(), 10.into()));
    assert_eq!((input(&run, "verify.attn.sparse_mla", "num_queries"), input(&run, "draft.attn.sparse_mla", "num_queries")), (72.into(), 63.into()));
    assert_eq!(input(&run, "verify.attn.index.logits", "prefix_lens").as_array().unwrap().len(), 9);
}

#[test]
fn other_gpu_counts_build() {
    for tp_size in [1, 4] {
        build(tp_size);
    }
    assert!(engine(3).check(&config()).unwrap_err().to_string().contains("do not split over 3 GPUs"));
    let unknown = Engine { gpu_name: "NVIDIA GB200 Superchip".into(), ..engine(2) };
    assert!(unknown.check(&config()).unwrap_err().to_string().contains("no sm_count"));
}

#[test]
fn steps_the_engine_never_runs_are_refused() {
    let model = build(2);
    let refusal = |contexts: &[u32], chunks: &[(u32, u32)]| model.check_input(&step(contexts, chunks)).unwrap_err();
    assert!(refusal(&[900], &[(0, 100)]).contains("never mixes"));
    assert!(refusal(&[900; 129], &[]).contains("max_running_requests"));
    assert!(refusal(&[], &[(0, 8193)]).contains("chunked_prefill_size"));
    assert!(refusal(&[], &[]).contains("at least one request"));
}

#[test]
fn graph_sizes_end_at_the_request_limit() {
    let sizes = verify_graph_sizes(128);
    assert_eq!((sizes.len(), &sizes[7..11], &sizes[20..23], *sizes.last().unwrap()), (35, &[8, 10, 12, 14][..], &[40, 44, 48][..], 128));
    assert_eq!(verify_graph_sizes(19)[11..], [16, 18, 19]);
}

/// The server log: `KV Cache is allocated. ... #tokens: 843328, KV size: 42.37 GB`, in a budget of 45.48 GB on each GPU.
#[test]
fn the_kv_cache_holds_as_many_tokens_as_the_engine_says() {
    let layout = build(2).kv_cache_layout();
    layout.validate().unwrap();
    layout.check_placement(2).unwrap();
    let bytes_per_token: f64 = layout.parts.iter().map(|part| {
        let contract::kv_layout::KvGrowth::PerToken { tokens_per_entry } = part.growth else { panic!("{} does not grow with every token", part.name) };
        part.overhead.padded_bytes_per_entry.unwrap_or(part.bytes_per_entry) as f64 / f64::from(tokens_per_entry) / 2.0
    }).sum();
    assert_eq!(bytes_per_token, 53_928.0);
    let pages = (45.48e9 / bytes_per_token / 64.0) as u64;
    assert_eq!(pages * 64, 843_328);
    assert!((843_328.0 * bytes_per_token / f64::from(1 << 30) - 42.37).abs() < 0.02);
}
