//! What each kind of step launches, at which rows, and what the deployment refuses. No prices: the kernels have no rows here.

use common::Fabric;
use contract::{SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel};
use kernel::expert_demand::ExpertDemand;
use kernel::routing::RoutingDistribution;
use kernel::PerfApiBridge;
use language::config_constants::ConfigConstants;
use model_testing::test_support::config_file;

use super::{DeepseekV41SglangModel, Deployment};
use crate::programs::whole_model::launch_tests::{launches, model_cfg, uniform_demand, Launch};
use crate::rules::dspark::DsparkCfg;
use crate::rules::sglang::{default_decode_graph_sizes, EngramPlacement, SglangEngine, TAIL_GRAPH_MAX_ROWS};

const DRAFT_TOKENS: u32 = 6;

fn engine(max_running_requests: u32) -> SglangEngine {
    SglangEngine {
        gpu_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
        fabric: Fabric::PcieP2p,
        max_model_len: 1_048_576,
        max_running_requests,
        chunked_prefill_size: 2048,
        decode_graph_sizes: default_decode_graph_sizes(max_running_requests),
        draft_tokens: DRAFT_TOKENS,
        decoder_swa_bounded_replay: true,
        tail_graph_max_rows: TAIL_GRAPH_MAX_ROWS,
        engram: EngramPlacement::HostShared,
    }
}

fn build(engine: SglangEngine) -> DeepseekV41SglangModel {
    let config = config_file("deepseek_v41_flash.json");
    let dspark = DsparkCfg::from_json(&config).unwrap();
    // Even routing is enough here: no test reads a price.
    let draft_demand = ExpertDemand::popularity(&RoutingDistribution::uniform(dspark.num_experts), 1);
    let deployment = Deployment::new(engine, model_cfg(), dspark, ConfigConstants::from_json(&config).unwrap(), uniform_demand(), draft_demand).unwrap();
    DeepseekV41SglangModel::build("v41", deployment, &PerfApiBridge::structure_only()).unwrap()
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

fn run(model: &DeepseekV41SglangModel, contexts: &[u32], chunks: &[(u32, u32)]) -> Vec<Launch> {
    launches(&model.compiled, &model.iteration_batch(&step(contexts, chunks)).unwrap())
}

/// Launches whose name, without the model's, matches `pattern`: one `*` stands for any text.
fn count(launches: &[Launch], pattern: &str) -> u64 {
    named(launches, pattern).iter().map(|launch| launch.count).sum()
}

fn named<'a>(launches: &'a [Launch], pattern: &str) -> Vec<&'a Launch> {
    let matches = |name: &str| match pattern.split_once('*') {
        Some((start, end)) => name.len() >= start.len() + end.len() && name.starts_with(start) && name.ends_with(end),
        None => name == pattern,
    };
    launches.iter().filter(|launch| matches(launch.name.strip_prefix("v41.").unwrap())).collect()
}

/// One field of the kernel Input of every launch that matches; they must agree.
fn rows(launches: &[Launch], pattern: &str, field: &str) -> u64 {
    let values: Vec<u64> = named(launches, pattern).iter().map(|launch| launch.input[field].as_u64().unwrap()).collect();
    assert!(!values.is_empty() && values.iter().all(|value| *value == values[0]), "{pattern} {field}: {values:?}");
    values[0]
}

/// The counts of a decode step with 16 requests in PR #128's capture (SGLang v0.5.23 with patches), where 9d547e19 launches the same.
#[test]
fn a_decode_step_launches_what_the_capture_did() {
    let run = run(&build(engine(16)), &[900; 16], &[]);
    let of_kind = |kind: &str| run.iter().filter(|launch| launch.kind == kind).map(|launch| launch.count).sum::<u64>();
    let fp8_gemms: u64 = run.iter().filter(|launch| launch.kind == "single_gemm" && launch.config["dtype"] == "fp8_e4m3").map(|launch| launch.count).sum();
    // 40 layers of five, eight index queries, two Engram layers, three draft layers of six, and the draft's KV.
    assert_eq!(fp8_gemms, 40 * 5 + 8 + 2 + 3 * 6 + 2);
    // Two per layer and one per embedding: the Engram table is shared.
    assert_eq!(of_kind("all_reduce"), 43 * 2 + 2);
    assert_eq!(of_kind("fixed_collective"), 6 + 1);
    assert_eq!(count(&run, "draft.markov.*add_bias") + count(&run, "draft.markov.*select"), 12);
    assert_eq!(count(&run, "draft.markov.*w2"), 6);
    assert_eq!(of_kind("mhc_mix_stats_sinkhorn"), 86);
    assert_eq!((of_kind("moe_topk_softplus_sqrt"), of_kind("nvfp4_fused_moe")), (43, 43));
    assert_eq!(of_kind("layered_kv_norm_rope_cache_write"), 43 + 3);
    assert_eq!(of_kind("rope_rotate"), 86);
    assert_eq!(count(&run, "verify.draft_kv.mean_of_streams"), 3);
    assert_eq!((of_kind("paged_sparse_mla"), of_kind("kv_compress_store"), of_kind("dsa_index_cache_append")), (43, 4, 4));
}

/// 9d547e19 fuses the seams of the target except before the Engram layers and at the end, and none of the draft's.
#[test]
fn seams_are_fused_only_between_plain_target_sublayers() {
    let run = run(&build(engine(16)), &[900; 16], &[]);
    assert_eq!((count(&run, "verify.*post_combine_norm"), count(&run, "verify.*.post"), count(&run, "verify.attn.combine_norm")), (77, 3, 2));
    assert_eq!((count(&run, "draft.*post_combine_norm"), count(&run, "draft.*.post"), count(&run, "draft.*combine_norm")), (0, 6, 6));
}

/// With fewer requests than the graph, everything but the experts runs the graph's rows; padding rows are masked out of the routing.
#[test]
fn a_graph_runs_its_padding_everywhere_but_in_the_experts() {
    let run = run(&build(engine(16)), &[900; 9], &[]);
    // Nine requests replay the graph of ten. A rank sends a quarter of 129,280 columns.
    assert_eq!(rows(&run, "draft.markov.*logits_all_gather", "bytes_per_peer"), 10 * 32_320 * 4);
    assert_eq!(rows(&run, "verify.head.logits_all_gather", "bytes_per_peer"), 10 * 7 * 32_320 * 2);
    assert_eq!((rows(&run, "draft.markov.*select", "num_rows"), rows(&run, "verify.accept", "num_requests")), (10, 10));
    assert_eq!((rows(&run, "draft.ffn.router", "m"), rows(&run, "verify.ffn.router", "m")), (10 * 6, 10 * 7));
    assert_eq!((rows(&run, "draft.ffn.experts", "num_tokens"), rows(&run, "verify.ffn.experts", "num_tokens")), (9 * 6, 9 * 7));
    let attention = named(&run, "verify.attn.window")[0].input["rows_context_pairs"].as_array().unwrap().clone();
    assert_eq!(attention.len(), 10);
}

/// The longest context decides for the whole step whether the later index layers search only the published blocks.
#[test]
fn a_long_context_switches_the_index_to_candidate_blocks() {
    let model = build(engine(16));
    let selections = |longest: u32| {
        let run = run(&model, &[900, longest], &[]);
        ["select_all", "select_all_short", "select_and_publish", "select_within"].map(|call| count(&run, &format!("verify.attn.index.{call}")))
    };
    // 2,048 blocks of 8 tokens hold 16,384, the seven rows of the step included.
    assert_eq!(selections(16_384 - 7), [3, 5, 0, 0]);
    assert_eq!(selections(16_384 - 6), [3, 0, 1, 4]);
}

/// Up to 128 rows a decode graph writes the window KV beside the query, in the layers that have the stream.
#[test]
fn the_window_kv_leaves_its_stream_in_a_large_graph() {
    let model = build(engine(64));
    let stores = |requests: usize| {
        let run = run(&model, &vec![900; requests], &[]);
        ["verify.attn.window_kv_store.serial", "draft.attn.window_kv_store.serial"].map(|call| count(&run, call))
    };
    assert_eq!(stores(18), [0, 0]);
    // 20 requests: 140 rows verified, 120 drafted.
    assert_eq!(stores(20), [2, 0]);
    assert_eq!(stores(24), [2, 3]);
}

#[test]
fn a_prefill_cuts_its_rows_at_the_last_source_layer() {
    let run = run(&build(engine(16)), &[], &[(0, 300), (512, 50)]);
    assert!(named(&run, "draft.*").is_empty() && named(&run, "verify.*").is_empty());
    assert_eq!((count(&run, "prefill.attn.wqkv_a"), count(&run, "tail.attn.wqkv_a")), (20, 20));
    // The last source stores the keys of all rows, and only once.
    assert_eq!((count(&run, "prefill.attn.source.store"), rows(&run, "prefill.attn.source.wkv", "m"), count(&run, "tail.attn.source*")), (1, 350, 0));
    // 128 and 50 rows stay; the graph pads them, but the caches, the index and the experts take only those.
    assert_eq!((rows(&run, "tail.attn.wqkv_a", "m"), rows(&run, "tail.attn.wo_b", "m"), rows(&run, "tail.ffn.router", "m")), (256, 256, 256));
    assert_eq!((rows(&run, "tail.attn.window_kv_store", "num_tokens"), rows(&run, "tail.attn.index.wq_b", "m"), rows(&run, "tail.ffn.experts", "num_tokens")), (178, 178, 178));
    assert_eq!((rows(&run, "tail.head.lm_head", "m"), rows(&run, "tail.draft_kv.main_proj", "m"), count(&run, "tail.draft_kv.store")), (2, 178, 3));
}

/// Kept rows are gathered only when they are not contiguous, and a graph takes them in its own buffers.
#[test]
fn the_tail_copies_rows_only_where_it_must() {
    let graph = build(engine(16));
    let eager = build(SglangEngine { tail_graph_max_rows: 0, ..engine(16) });
    let copies = |model: &DeepseekV41SglangModel, chunks: &[(u32, u32)]| {
        let run = run(model, &[], chunks);
        ["streams.gather", "streams.copy_into_graph", "combine_norm", "input.gather"].map(|call| count(&run, &format!("tail.cut.{call}")))
    };
    assert_eq!(copies(&graph, &[(0, 300)]), [0, 1, 1, 0]);
    assert_eq!(copies(&graph, &[(0, 300), (0, 40)]), [1, 1, 1, 0]);
    assert_eq!(copies(&eager, &[(0, 300)]), [0, 0, 0, 0]);
    assert_eq!(copies(&eager, &[(0, 300), (0, 40)]), [1, 0, 0, 1]);
    assert_eq!(rows(&run(&eager, &[], &[(0, 40)]), "tail.attn.wqkv_a", "m"), 40);
}

#[test]
fn without_bounded_replay_every_layer_prefills_all_rows() {
    let model = build(SglangEngine { decoder_swa_bounded_replay: false, tail_graph_max_rows: 0, ..engine(16) });
    let run = run(&model, &[], &[(0, 300)]);
    assert!(named(&run, "tail.*").is_empty());
    assert_eq!((count(&run, "prefill.attn.wqkv_a"), rows(&run, "prefill.attn.wqkv_a", "m")), (40, 300));
    assert_eq!((count(&run, "prefill.attn.source.store"), count(&run, "prefill.draft_kv.store")), (1, 3));
}

#[test]
fn a_private_engram_table_adds_an_all_reduce() {
    let run = run(&build(SglangEngine { engram: EngramPlacement::HostPrivate, ..engine(16) }), &[900; 2], &[]);
    // 24 entries of 256 BF16 values a row.
    assert_eq!((count(&run, "verify.engram.all_reduce"), rows(&run, "verify.engram.all_reduce", "message_size_bytes")), (2, 14 * 12_288));
    let lookups: Vec<_> = named(&run, "verify.engram.lookup").iter().map(|launch| ["local_heads", "hash_heads", "table_rows"].map(|field| launch.config[field].as_u64().unwrap())).collect();
    assert_eq!(lookups, [[6, 24, 96_001_542], [6, 24, 96_004_170]]);
}

/// The stand-in for a shared table differs only in the rows it is priced on.
#[test]
fn a_whole_anonymous_table_launches_as_a_shared_one() {
    let lookups = |engram: EngramPlacement| {
        let run = run(&build(SglangEngine { engram, ..engine(16) }), &[900; 2], &[]);
        assert_eq!(count(&run, "verify.engram.all_reduce"), 0);
        named(&run, "verify.engram.lookup").iter().map(|launch| (launch.config["local_heads"].clone(), launch.config["table_rows"].clone(), launch.config["residency"].clone())).collect::<Vec<_>>()
    };
    let (shared, anonymous) = (lookups(EngramPlacement::HostShared), lookups(EngramPlacement::HostWholeAnonymous));
    assert_eq!(shared.len(), 2);
    for (shared, anonymous) in shared.iter().zip(&anonymous) {
        assert_eq!((&shared.0, &shared.1), (&anonymous.0, &anonymous.1));
        assert_eq!((shared.2.as_str(), anonymous.2.as_str()), (Some("host_shared"), Some("host_whole_anonymous")));
    }
}

#[test]
fn steps_the_engine_never_runs_are_refused() {
    let model = build(engine(16));
    let refusal = |contexts: &[u32], chunks: &[(u32, u32)]| model.check_input(&step(contexts, chunks)).unwrap_err();
    assert!(refusal(&[900], &[(0, 100)]).contains("never mixes"));
    assert!(refusal(&[900; 17], &[]).contains("max_running_requests"));
    assert!(refusal(&[], &[(0, 2049)]).contains("chunked_prefill_size"));
    assert!(refusal(&[], &[]).contains("at least one request"));
}

#[test]
fn default_graphs_follow_the_engine() {
    assert_eq!(default_decode_graph_sizes(16), [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]);
    assert_eq!(default_decode_graph_sizes(19)[11..], [16, 18, 19]);
}

/// Sizes read from the engine's source at 9d547e19; no server log to compare with.
#[test]
fn kv_cache_sizes() {
    let model = build(engine(16));
    assert_eq!(model.deployment.engine.window_pool_tokens(128), 49_664);
    let layout = model.kv_cache_layout();
    // A page of 256 rows takes 149,760 bytes in each of 43 layers; a request keeps eight rows of pairs in each ratio-2 source.
    assert_eq!(layout.engine.fixed_device_bytes, 4 * (43 * (49_664 / 256) * 149_760 + 16 * 3 * 32_768));
}
