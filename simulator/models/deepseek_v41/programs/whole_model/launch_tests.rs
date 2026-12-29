//! Kernel launches, shapes and thresholds of an iteration, and the inputs a deployment takes, against counts known from the engines.

use std::collections::{BTreeMap, BTreeSet};

use crate::config::DeepseekV41ModelCfg;
use crate::programs::whole_model::{DeepseekV41Model, Deployment};
use crate::rules::batch::AUX_STREAM;
use crate::rules::data_parallel::{DeepInferEngine, DeepseekV41VllmDpParallel};
use crate::rules::engram_fetch::EngramFetch;
use crate::rules::vllm::{DeepseekV41VllmParallel, vllm_default_cudagraph_capture_sizes};
use model_shared::spec::ModelSpec;
use contract::{ArchGroupInput, IterwiseUnifiedModel, UnifiedArchInput};
use kernel::expert_demand::ExpertDemand;
use kernel::PerfApiBridge;
use language::batch::IterationBatch;
use language::compile::CompiledProgram;
use model_testing::test_support::{config_file, config_values, slot_multipliers};

pub(crate) const GPU: &str = "NVIDIA B200";

pub(crate) fn model_cfg() -> DeepseekV41ModelCfg {
    let config = config_file("deepseek_v41_flash.json");
    let spec = ModelSpec { model_config: config.to_str().unwrap().into(), num_layers: None, sim_num_layers: None, fp8: true };
    DeepseekV41ModelCfg::from_json(&config, &spec).unwrap()
}

pub(crate) fn uniform_demand() -> ExpertDemand {
    ExpertDemand::Popularity { layerwise_global_ppm: vec![vec![1_000_000 / 384; 384]; 40] }
}

#[derive(Clone)]
pub(crate) enum Parallel {
    Tensor(DeepseekV41VllmParallel),
    Data(DeepseekV41VllmDpParallel, EngramFetch),
}

pub(crate) fn tensor(serialize_streams: bool, replay: bool, max_model_len: u32) -> Parallel {
    Parallel::Tensor(DeepseekV41VllmParallel {
        tp_size: 4,
        ep_size: 4,
        gpu_name: GPU.into(),
        serialize_streams,
        decoder_swa_bounded_replay: replay,
        max_model_len,
        max_num_batched_tokens: 2048,
        max_num_seqs: 64,
        cudagraph_capture_sizes: vllm_default_cudagraph_capture_sizes(2048),
    })
}

fn data(replay: bool, deepinfer: Option<DeepInferEngine>, fetch: EngramFetch) -> Parallel {
    let is_deepinfer = deepinfer.is_some();
    Parallel::Data(DeepseekV41VllmDpParallel {
        gpu_name: GPU.into(),
        max_model_len: if is_deepinfer { 1_048_576 } else { 131_072 },
        decoder_swa_bounded_replay: replay,
        max_num_batched_tokens: if is_deepinfer { 16_384 } else { 2048 },
        max_num_seqs: 64,
        cudagraph_capture_sizes: vllm_default_cudagraph_capture_sizes(2048),
        deepinfer,
        dp_size: 4,
    }, fetch)
}

fn deepinfer_engine(yoco_keep_tokens: Option<u32>, engram_fetch: bool, force_load_balance: bool) -> DeepInferEngine {
    DeepInferEngine { num_redundant_experts: 32, yoco_keep_tokens, engram_fetch, force_load_balance, prefill_chunk_tokens: None, max_num_seqs: 64 }
}

fn build(parallel: &Parallel) -> DeepseekV41Model {
    let (model, demand) = (model_cfg(), uniform_demand());
    let deployment = match parallel {
        Parallel::Tensor(parallel) => Deployment::tensor_parallel(&model, parallel, &demand),
        Parallel::Data(parallel, fetch) => Deployment::data_parallel(&model, parallel, &demand, *fetch),
    };
    DeepseekV41Model::build("v41", deployment.unwrap(), &PerfApiBridge::structure_only()).unwrap()
}

pub(crate) fn group(prefill: &[(u32, u32)], decode: &[u32]) -> ArchGroupInput {
    let prefill_tokens: u32 = prefill.iter().map(|&(_, append)| append).sum();
    ArchGroupInput {
        prefill_chunk_pairs: prefill.to_vec(),
        decode_kv_lens: decode.to_vec(),
        prefill_tokens,
        decode_tokens: decode.len() as u32,
        batch_tokens: prefill_tokens + decode.len() as u32,
        ..Default::default()
    }
}

fn contexts(count: u32, first: u32) -> Vec<u32> {
    (0..count).map(|index| first + 397 * index % 40_000).collect()
}

pub(crate) fn input(groups: Vec<ArchGroupInput>, back_pass: Option<Vec<Vec<(u32, u32)>>>) -> UnifiedArchInput {
    UnifiedArchInput { groups, back_pass, ..Default::default() }
}

/// One slot's launches in an iteration.
pub(crate) struct Launch {
    pub name: String,
    pub kind: String,
    pub config: serde_json::Value,
    pub count: u64,
    pub input: serde_json::Value,
}

pub(crate) fn launches(compiled: &CompiledProgram, batch: &IterationBatch) -> Vec<Launch> {
    let tree = compiled.tree();
    tree.slots.iter().zip(slot_multipliers(tree)).zip(compiled.slot_launches(batch)).filter_map(|((slot, times), launched)| {
        let launched = launched?;
        Some(Launch {
            name: slot.name.clone(),
            kind: slot.kind.clone(),
            config: config_values(&slot.kernel_config),
            count: times * u64::from(launched.repeat) * launched.inputs.len() as u64,
            input: serde_json::to_value(&launched.inputs[0]).unwrap(),
        })
    }).collect()
}

/// Launches of the call `name` (without `.serial` copies, which have their own name).
fn count(launches: &[Launch], name: &str) -> u64 {
    launches.iter().filter(|launch| launch.name == format!("v41.{name}")).map(|launch| launch.count).sum()
}

fn launched_step(parallel: Parallel, groups: Vec<ArchGroupInput>) -> (IterationBatch, Vec<Launch>) {
    let model = build(&parallel);
    let batch = model.rules().iteration_batch(&input(groups, None)).unwrap();
    let launches = launches(&model.compiled, &batch);
    (batch, launches)
}

/// One TP4 iteration against the vLLM capture's launch counts and its kernels' shapes
/// (checkpoint sizes over 4 ranks). A mixed step: a FULL graph of at most 16 rows takes the mHC overlap instead of the 77 fused
/// boundaries (2 x 40 sublayers - layer 0's pre - the two Engram layers').
#[test]
fn captured_launch_counts_and_shapes() {
    let mixed = || group(&[(0, 200)], &contexts(6, 7000));
    let (_, run) = launched_step(tensor(false, false, 131_072), vec![mixed()]);
    let of_kind = |kind: &str| run.iter().filter(|launch| launch.kind == kind).map(|launch| launch.count).sum::<u64>();
    for (kind, times) in [
        ("mhc_fused_post_pre_rms_norm", 77), ("mhc_post", 3), ("all_reduce_fusion", 81), ("all_reduce", 3), ("dsa_paged_mqa_logits_decode", 8), ("dsa_mqa_logits_prefill", 8),
        ("engram_lookup", 2), ("q_pad_kv_rope_mxfp8_insert", 40), ("nvfp4_fused_moe", 40), ("batched_gemm", 40),
    ] {
        assert_eq!(of_kind(kind), times, "{kind}");
    }
    let either = |name: &str| count(&run, name) + count(&run, &format!("{name}.serial"));
    for (name, times) in [
        ("attn.indexer.decode_topk", 8), ("attn.indexer.prefill_topk", 8), ("attn.compressor.kv_score_proj", 4), ("attn.compressor.norm", 4),
        ("attn.compressor.insert", 4), ("attn.prefill", 40),
        // Six decode rows: the 38 compressed layers take the swap-AB kernel, layers 0 and 1 do not.
        ("attn.decode", 2), ("attn.decode_swapab", 38), ("attn.global_topk_remap", 38),
    ] {
        assert_eq!(either(name), times, "{name}");
    }

    // GEMM launches by (k, n).
    let gemms = |kind: &str, dtype: Option<&str>| {
        let mut shapes = BTreeMap::new();
        for launch in run.iter().filter(|launch| launch.kind == kind && dtype.is_none_or(|dtype| launch.config["dtype"] == dtype)) {
            *shapes.entry((launch.config["k"].as_u64().unwrap(), launch.config["n"].as_u64().unwrap())).or_insert(0) += launch.count;
        }
        shapes
    };
    assert_eq!(gemms("gemm_fp32_output", None), BTreeMap::from([((5120, 384), 40), ((5120, 512), 1), ((5120, 1024), 3)]));
    assert_eq!(gemms("single_gemm", Some("mxfp8_e4m3")), BTreeMap::from([
        ((5120, 1792), 40), ((1280, 8192), 40), ((2048, 5120), 40), ((576, 5120), 40), ((5120, 1152), 40), ((1280, 4096), 8), ((6144, 25_600), 2),
    ]));
    // The vocabulary over 4 ranks: 129,280 / 4.
    assert_eq!(gemms("single_gemm", Some("bf16")), BTreeMap::from([((5120, 32_320), 1)]));

    let config = |name: &str| &run.iter().find(|launch| launch.name == format!("v41.{name}")).unwrap_or_else(|| panic!("{name} did not launch")).config;
    let fields = |name: &str, fields: &[&str]| fields.iter().map(|&field| config(name)[field].as_u64().unwrap()).collect::<Vec<_>>();
    assert_eq!(fields("attn.wo_a", &["num_batches", "k", "n"]), [2, 4096, 1024]);
    assert_eq!(fields("attn.kv_insert", &["num_heads", "padded_heads"]), [16, 64]);
    // Producers that already write MXFP8 leave these linears the GEMM alone.
    for name in ["attn.wq_b", "attn.indexer.wq_b", "attn.wo_b"] {
        assert_eq!(config(name)["backends"], serde_json::json!(["flashinfer_mxfp8_prequantized"]), "{name}");
    }
    assert_eq!(config("attn.fused_wqa_wkv")["backends"], serde_json::json!(["flashinfer_mxfp8"]));
    for (name, bytes) in [
        ("attn.global_topk_remap", [4096, 2052]), ("ffn.routed.input_quant", [10_240, 5280]), ("engram.gather_copy", [12_288, 12_288]),
        ("head.hc_collapse", [40_976, 10_240]),
    ] {
        assert_eq!(fields(name, &["input_bytes_per_token", "output_bytes_per_token"]), bytes, "{name}");
    }
    assert_eq!(fields("ffn.routed.experts", &["num_local_experts"]), [96]);
    // Rank 0's slice of layer 1's table: 96,000,564 rows (TP4 server log, `engram.py:269`).
    assert_eq!(fields("engram.lookup.layer1", &["local_heads", "head_dim", "quant_block_size", "table_rows"]), [6, 256, 32, 96_000_564]);

    // Under DP every rank has all 64 heads and hash heads: nothing to pad, reduce or gather around them.
    let (_, run) = launched_step(data(false, None, EngramFetch::Uva), vec![mixed(); 4]);
    let inserts: Vec<_> = run.iter().filter(|launch| launch.kind == "q_pad_kv_rope_mxfp8_insert").collect();
    assert_eq!(inserts.iter().map(|launch| launch.count).sum::<u64>(), 4 * 40);
    assert!(inserts.iter().all(|launch| launch.config["num_heads"] == 64 && launch.config["padded_heads"] == 0));
    assert!(run.iter().all(|launch| launch.kind != "all_reduce_fusion" && !["v41.engram.all_gather", "v41.engram.gather_copy"].contains(&launch.name.as_str())));
}

/// The engine's row limits: the aux stream runs in FULL graphs, input projections go beside the main path up to 1024 rows
/// (`VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD`), the
/// shared expert up to 256 (vLLM `shared_experts.py:111-116`), and swap-AB decodes up to 16 rows of a compressed layer
/// (`_swapab_decode_supported`).
#[test]
fn stream_gates_and_swapab_follow_the_engine_thresholds() {
    let concurrent = tensor(false, false, 131_072);
    // (beside, after) the main path.
    let streams = |run: &[Launch], name: &str| (count(run, name) > 0, count(run, &format!("{name}.serial")) > 0);
    let (beside, after) = ((true, false), (false, true));
    for (what, step, aux_stream, projections, shared) in [
        ("48 decodes, FULL", group(&[], &contexts(48, 7000)), true, beside, beside),
        ("174 rows", group(&[(0, 126)], &contexts(48, 7000)), false, beside, beside),
        ("256 rows", group(&[(0, 256)], &[]), false, beside, beside),
        ("257 rows", group(&[(0, 257)], &[]), false, beside, after),
        ("1024 rows", group(&[(0, 1024)], &[]), false, beside, after),
        ("2048 rows", group(&[(0, 2000)], &contexts(48, 7000)), false, after, after),
    ] {
        let (batch, run) = launched_step(concurrent.clone(), vec![step]);
        assert_eq!(batch.flag(AUX_STREAM), aux_stream, "{what}");
        assert_eq!(streams(&run, "attn.compressor.kv_score_proj"), projections, "{what}");
        assert_eq!(streams(&run, "ffn.shared.gate_up"), shared, "{what}");
    }
    // Serialized streams keep the one copy, on the main path.
    let serial = build(&tensor(true, false, 131_072));
    let names: Vec<_> = serial.compiled.tree().slots.iter().map(|slot| slot.name.as_str()).collect();
    assert!(names.contains(&"v41.ffn.shared.gate_up") && names.iter().all(|name| !name.ends_with(".serial")));

    let decodes = |run: &[Launch]| [count(run, "attn.decode"), count(run, "attn.decode_swapab")];
    let decode_step = |requests| vec![group(&[], &contexts(requests, 7000))];
    assert_eq!(decodes(&launched_step(concurrent.clone(), decode_step(16)).1), [2, 38]);
    assert_eq!(decodes(&launched_step(concurrent, decode_step(17)).1), [40, 0]);
    // The limit is on the graph's rows, not the requests: 12 requests run the 16-request graph, or the 24 one when 16 is not captured.
    for (captures, rows, kernels) in [(vllm_default_cudagraph_capture_sizes(2048), 16, [2, 38]), (vec![8, 24], 24, [40, 0])] {
        let Parallel::Tensor(parallel) = tensor(false, false, 131_072) else { unreachable!() };
        let (batch, run) = launched_step(Parallel::Tensor(DeepseekV41VllmParallel { cudagraph_capture_sizes: captures, ..parallel }), decode_step(12));
        assert_eq!((batch.token_count, batch.padded_token_count), (12, rows));
        assert_eq!(decodes(&run), kernels, "{rows} rows");
    }
    // All 64 heads on a rank: vLLM does not mark these layers `_use_swapab`.
    let dp = dp4_vllm();
    assert!(dp.compiled.tree().slots.iter().all(|slot| !slot.name.contains("swapab")));
}

/// The experts skip the graph's padding rows; the router runs them.
#[test]
fn experts_run_only_scheduled_rows() {
    let Parallel::Tensor(parallel) = tensor(false, false, 131_072) else { unreachable!() };
    let captured = Parallel::Tensor(DeepseekV41VllmParallel { cudagraph_capture_sizes: vec![8, 64, 576], ..parallel });
    let (batch, run) = launched_step(captured, vec![group(&[(0, 108)], &contexts(12, 7000))]);
    assert_eq!(batch.padded_token_count, 576);
    let rows = |name: &str, field: &str| run.iter().filter(|launch| launch.name == format!("v41.{name}")).map(|launch| launch.input[field].as_u64().unwrap()).collect::<BTreeSet<_>>();
    assert_eq!(rows("ffn.routed.experts", "num_tokens"), BTreeSet::from([120]));
    assert_eq!(rows("ffn.routed.gate", "m"), BTreeSet::from([576]));
}

/// DeepInfer builds the window index at layer 0 and again at the YoCo cut, and keeps each window in a ring of 134 rows (window 128 +
/// 6 backtracking tokens, `environ.py`).
#[test]
fn deepinfer_builds_the_window_index_twice() {
    let engine = deepinfer_engine(Some(140), false, true);
    let (_, run) = launched_step(data(true, Some(engine), EngramFetch::Off), vec![group(&[(0, 2000)], &[]); 4]);
    assert_eq!(count(&run, "attn.kv.window_index"), 4 * 2);
    let rings: Vec<_> = run.iter().filter(|launch| launch.name == "v41.attn.kv.window_ring_store").collect();
    assert!(!rings.is_empty() && rings.iter().all(|launch| launch.config["block_size"] == 134));
}

fn dp4_vllm() -> DeepseekV41Model {
    build(&data(true, None, EngramFetch::Uva))
}

#[test]
fn mixed_and_decode_steps_pass_the_input_check() {
    let model = dp4_vllm();
    for groups in [
        vec![group(&[(0, 2000)], &[100; 40]), group(&[], &[200; 5]), group(&[], &[]), group(&[(4096, 512)], &[])],
        vec![group(&[], &[100; 12]), group(&[], &[200; 11]), group(&[], &[50_000; 13]), group(&[], &[300; 12])],
    ] {
        model.check_input(&input(groups, None)).unwrap();
    }
    // An over-budget rank runs eager: every rank keeps its own rows.
    let eager = input(vec![group(&[(0, 2040)], &[100; 40]), group(&[], &[200; 5]), group(&[], &[]), group(&[], &[1])], None);
    let rows: Vec<u32> = model.rules().iteration_batch(&eager).unwrap().rank_batches.iter().map(|rank| rank.padded_token_count).collect();
    assert_eq!(rows, [2080, 5, 1, 1]);
}

/// vLLM splits the MXFP4 experts' rows past (65535 − 384) · 8 / 6 = 86,868 into calls of that many.
#[test]
fn the_experts_launch_again_past_the_engines_row_limit() {
    for (rows_per_rank, launches, first) in [(21_717, 1, 86_868), (21_718, 2, 86_868), (50_000, 3, 86_868)] {
        let (_, run) = launched_step(data(false, None, EngramFetch::Uva), vec![group(&[(0, rows_per_rank)], &[]); 4]);
        let experts: Vec<_> = run.iter().filter(|launch| launch.name == "v41.ffn.routed.experts").collect();
        assert_eq!(experts.iter().map(|launch| launch.count).sum::<u64>(), launches * 40, "{rows_per_rank} rows per rank");
        assert!(experts.iter().all(|launch| launch.input["num_tokens"] == first), "{rows_per_rank} rows per rank");
    }
}

#[test]
fn an_empty_step_passes_only_for_a_back_batching_caller() {
    // The stash's knee probe prices `probe(∅)`: no front, no back entries.
    let model = dp4_vllm();
    let empty = || vec![group(&[], &[]); 4];
    assert!(model.check_input(&input(empty(), None)).is_err());
    model.check_input(&input(empty(), Some(vec![Vec::new(); 4]))).unwrap();
}
