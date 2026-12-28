//! The K/V cache in host memory (`hisparse_*`) against the hand-written arch's `with_hisparse`: the same kernels, Inputs and results
//! (bit for bit), the same cache facts, and the same rejections, all held to golden files. The one intended difference is a TP prefill that read prefixes from
//! the host tiers ([`tier_reads_are_rejected`]), whose hand-written numbers are wrong and not recorded.

use std::sync::Arc;

use serde_json::Value;

use super::*;
use crate::arch_selector::config::IterArchSel;
use crate::unison::op::hisparse::{DEVICE_BUFFER_PART, HISPARSE_H2D_IO_KIND, HisparseConfig, HisparsePrefill, KernelModel, MissTable, MissTableBuffer};
use crate::contract::kv_layout::{KvCachePart, KvGrowth};
use crate::unison::listing;
use crate::unison::model::arch_comparison as comparison;
use crate::unison::op::workspace::WorkspaceParams;

/// Made-up misses: uneven in context, width and buffer, so that a wrong lookup gives another number.
fn miss_table(top_k: u32) -> MissTable {
    let grid = |scale: f64| vec![vec![161.3 * scale, 323.9 * scale, 401.7 * scale], vec![803.1 * scale, 1607.7 * scale, 1999.9 * scale]];
    MissTable {
        source: "synthetic, for tests".into(),
        top_k,
        widths: vec![1, 8],
        ctx_points: vec![10_000.0, 100_000.0, 600_000.0],
        buffers: [(4016, 1.0), (8192, 0.7)].map(|(buffer_tokens, scale)| MissTableBuffer { buffer_tokens, misses_per_layer: grid(scale), prefetchable_fraction: vec![vec![0.0; 3]; 2] }).into(),
    }
}

fn config() -> HisparseConfig {
    HisparseConfig { buffer_tokens: 8192, gpus_per_node: Some(8), miss_table: Some(Arc::new(miss_table(2048))), ..HisparseConfig::default() }
}

/// Every option away from its default at least once. 4001 rounds up to 4016 tokens.
fn configs() -> Vec<(&'static str, HisparseConfig)> {
    vec![
        ("defaults", config()),
        ("small_buffer", HisparseConfig { buffer_tokens: 4001, ..config() }),
        ("bandwidth_exposed", HisparseConfig { h2d_gb_per_s: 63.7, exposed_io_fraction: 1.0, ..config() }),
        ("hidden_copy", HisparseConfig { exposed_io_fraction: 0.0, ..config() }),
        ("dram_load_once", HisparseConfig { host_dram_gb_per_node: 1234.5, gpus_per_node: Some(4), prefill: HisparsePrefill::LoadOnce, ..config() }),
    ]
}

fn build_offloaded(name: &str, parallel: &MinimaxM4Parallel, config: &HisparseConfig, bridge: &PerfApiBridge) -> (original::MinimaxM4Model, UnisonMinimaxM4Model) {
    let (model, draft) = (load_target(), load_draft());
    let demand = report_demand(&model, parallel.ep_size());
    let before = original::build(name.to_string(), &model, &draft, parallel.clone(), &demand, bridge).unwrap().with_hisparse(&model, config.clone()).unwrap();
    let after = build(name.to_string(), &model, &draft, parallel.clone(), &demand, Some(config.clone()), LayerFolding::AllIdentical, bridge).unwrap();
    (before, after)
}

fn speculative(model: &dyn SpeculativeUnifiedModel, input: &SpeculativeArchInput) -> comparison::Evaluated {
    assert_eq!(model.check_input(input), Ok(()));
    comparison::Evaluated::new(comparison::tree_from(model.cost_log_manifest()), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(input, slots, scratch, inputs))
}

fn iterwise(model: &dyn IterwiseUnifiedModel, input: &UnifiedArchInput) -> comparison::Evaluated {
    comparison::Evaluated::iterwise(model, comparison::tree_from(model.cost_log_manifest()), input)
}

/// What the host copies of one step are priced at, one slot per attention DP group.
fn copies(evaluated: &comparison::Evaluated) -> Vec<LeafMetrics> {
    evaluated.tree.slots.iter().zip(&evaluated.slots).filter(|(slot, _)| slot.kind == HISPARSE_H2D_IO_KIND).map(|(_, metrics)| *metrics).collect()
}

fn compare(golden: &mut Golden, deployments: Vec<(String, MinimaxM4Parallel)>, configs: &[(&str, HisparseConfig)], bridge: &PerfApiBridge) {
    for (name, parallel) in deployments {
        let draft_tokens = parallel.draft_tokens;
        let rows = draft_tokens + 1;
        let mut batches = batches(draft_tokens, false);
        // The last context the buffer holds, the first it does not, and one past the table.
        batches.push(("buffer_edge", vec![Group { prefills: vec![], decodes: vec![(4016, rows), (4017, rows), (8192, rows), (8193, rows), (900_000, rows)] }, Group::default()]));
        batches.push(("prefill_beside_misses", vec![Group { prefills: vec![(200_000, 1), (50_000, 700)], decodes: vec![(300_000, rows)] }]));
        for (config_name, config) in configs {
            let context = format!("{name} k={draft_tokens} {config_name}");
            let (before, after) = build_offloaded(&name, &parallel, config, bridge);
            golden.original_answer(&context, speculative_answers(&before));
            golden.check_answer(&context, speculative_answers(&after));
            assert!(SpeculativeUnifiedModel::kv_host_offload(&after).is_some(), "{context}");
            let before_target = (draft_tokens == 0).then(|| MinimaxM4TargetModel(build_offloaded(&name, &parallel, config, bridge).0));
            if let Some(before) = &before_target {
                let context = format!("{context} iterwise");
                golden.original_answer(&context, iterwise_answers(before));
                golden.check_answer(&context, iterwise_answers(&after));
            }
            let mut copied = false;
            for (batch_name, pattern) in &batches {
                let context = format!("{context} {batch_name}");
                let groups = groups_of(pattern, parallel.attn_dp_groups());
                let input = speculative_input(&groups, draft_tokens);
                let actual = speculative(&after, &input);
                assert_eq!(copies(&actual).len(), usize::from(parallel.attn_dp_groups()));
                copied |= copies(&actual).iter().any(|copy| copy.m.bytes > 0.0);
                golden.original(&context, &speculative(&before, &input));
                golden.check(&context, &actual);
                if let Some(before) = &before_target {
                    let input = iterwise_input(groups.iter().map(Group::iterwise).collect(), vec![]);
                    let context = format!("{context} iterwise");
                    golden.original(&context, &iterwise(before, &input));
                    golden.check(&context, &iterwise(&after, &input));
                }
            }
            assert!(copied, "{context}: no batch misses");
        }
    }
}

#[test]
fn structure_matches_original() {
    let mut golden = Golden::open("minimax_m4/hisparse_structure_matches_original");
    let bridge = PerfApiBridge::structure_only();
    for draft_tokens in [0, 3, 7] {
        let deployments = [tensor_parallel_deployments(draft_tokens).remove(0), tensor_parallel_deployments(draft_tokens).remove(5),
            data_parallel_deployments(draft_tokens).remove(0), owner_deployments(draft_tokens).remove(0), owner_deployments(draft_tokens).remove(4)];
        compare(&mut golden, deployments.into(), &configs(), &bridge);
    }
    golden.finish();
}

fn compare_priced(name: &str, deployments: fn(u32) -> Vec<(String, MinimaxM4Parallel)>, draft_tokens: u32) {
    let mut golden = Golden::open(&format!("minimax_m4/{name}"));
    let (bridge, model, draft) = (PerfApiBridge::new().unwrap(), load_target(), load_draft());
    // A deployment with missing rows cannot be built on either side.
    let priced: Vec<_> = deployments(draft_tokens).into_iter().filter(|(name, parallel)| {
        let demand = report_demand(&model, parallel.ep_size());
        let missing = comparison::missing_profile_rows(|bridge| drop(build(name.clone(), &model, &draft, parallel.clone(), &demand, None, LayerFolding::AllIdentical, bridge).unwrap()));
        println!("{name} k={draft_tokens}: missing profile rows {missing:?}");
        missing.is_empty()
    }).collect();
    assert!(!priced.is_empty(), "profile.db has no deployment to compare");
    compare(&mut golden, priced, &configs()[..3], &bridge);
    golden.finish();
}

#[test]
#[ignore = "needs profile_db"]
fn tensor_parallel_metrics_match_original_without_draft() {
    compare_priced("hisparse_tensor_parallel_metrics_match_original_without_draft", tensor_parallel_deployments, 0);
}

#[test]
#[ignore = "needs profile_db"]
fn tensor_parallel_metrics_match_original_with_draft() {
    compare_priced("hisparse_tensor_parallel_metrics_match_original_with_draft", tensor_parallel_deployments, 7);
}

#[test]
#[ignore = "needs profile_db"]
fn data_parallel_metrics_match_original_without_draft() {
    compare_priced("hisparse_data_parallel_metrics_match_original_without_draft", data_parallel_deployments, 0);
}

#[test]
#[ignore = "needs profile_db"]
fn data_parallel_metrics_match_original_with_draft() {
    compare_priced("hisparse_data_parallel_metrics_match_original_with_draft", data_parallel_deployments, 7);
}

#[test]
#[ignore = "needs profile_db"]
fn owner_metrics_match_original_without_draft() {
    compare_priced("hisparse_owner_metrics_match_original_without_draft", owner_deployments, 0);
}

#[test]
#[ignore = "needs profile_db"]
fn owner_metrics_match_original_with_draft() {
    compare_priced("hisparse_owner_metrics_match_original_with_draft", owner_deployments, 7);
}

/// The `hisparse_*` params of the three tags reach the program: both sides built from the same selector.
#[test]
fn the_selector_params_reach_the_program() {
    let mut golden = Golden::open("minimax_m4/hisparse_the_selector_params_reach_the_program");
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("misses.json");
    let table = miss_table(2048);
    let buffers: Vec<Value> = table.buffers.iter()
        .map(|buffer| serde_json::json!({ "buffer_tokens": buffer.buffer_tokens, "misses_per_layer": buffer.misses_per_layer, "prefetchable_fraction": buffer.prefetchable_fraction })).collect();
    std::fs::write(&path, serde_json::json!({ "source": table.source, "top_k": table.top_k, "widths": table.widths, "ctx_points": table.ctx_points, "buffers": buffers }).to_string()).unwrap();
    let options = [
        serde_json::json!({}),
        serde_json::json!({ "hisparse_host_dram_gb_per_node": 1500.0, "hisparse_h2d_gb_per_s": 64.0, "hisparse_exposed_io_fraction": 0.25, "hisparse_prefill": "load_once" }),
    ];
    let bridge = PerfApiBridge::structure_only();
    let gpu = "NVIDIA B300";
    for (tag, tp, dp) in [("minimax_m4_tp_attn_ep_moe_dspark", 8, 1), ("minimax_m4_dp_attn_ep_moe_dspark", 1, 8), ("minimax_m4_owner_attn_ep_moe_dspark", 4, 2)] {
        for (draft_tokens, options) in [0, 7].into_iter().flat_map(|draft_tokens| options.iter().map(move |options| (draft_tokens, options))) {
            let mut arch = serde_json::json!({
                "type": tag, "model_config": "model/config/minimax_m4.json", "fp8": true, "dp_size": dp, "max_model_len": 1 << 20, "max_batch_tokens": 8192,
                "draft_tokens": draft_tokens, "routing": "uniform", "hisparse_buffer_tokens": 8192, "hisparse_gpus_per_node": 8, "hisparse_miss_table": path,
            });
            let fields = arch.as_object_mut().unwrap();
            if tp > 1 {
                fields.insert("tp_size".into(), tp.into());
            }
            fields.extend(options.as_object().unwrap().clone());
            let sel: IterArchSel = serde_json::from_value(arch).unwrap();
            let context = format!("{tag} k={draft_tokens} {options}");
            let before = crate::arch::build::minimax_m4_ep_moe_dspark(&sel, gpu, "m4", &bridge).unwrap();
            let groups = groups_of(&[Group { prefills: vec![(9000, 1)], decodes: decodes(3, 60_000, draft_tokens + 1) }, Group::default()], before.num_attn_dp_groups());
            if draft_tokens == 0 {
                let after = crate::unison::deployment::iterwise(&sel, None, gpu, "m4", &bridge).unwrap();
                let before = MinimaxM4TargetModel(before);
                golden.original_answer(&context, iterwise_answers(&before));
                golden.check_answer(&context, iterwise_answers(&*after));
                let input = iterwise_input(groups.iter().map(Group::iterwise).collect(), vec![]);
                golden.original(&context, &iterwise(&before, &input));
                golden.check(&context, &iterwise(&*after, &input));
            } else {
                let after = crate::unison::deployment::speculative(&sel, gpu, "m4", &bridge).unwrap();
                golden.original_answer(&context, speculative_answers(&before));
                golden.check_answer(&context, speculative_answers(&*after));
                let input = speculative_input(&groups, draft_tokens);
                golden.original(&context, &speculative(&before, &input));
                golden.check(&context, &speculative(&*after, &input));
            }
        }
    }
    golden.finish();
}

#[test]
fn rejects_the_configs_the_original_rejects() {
    let mut golden = Golden::open("minimax_m4/hisparse_rejects_the_configs_the_original_rejects");
    let bridge = PerfApiBridge::structure_only();
    let (model, draft) = (load_target(), load_draft());
    let demand = original::tests::demand(&model);
    let kernel_model = KernelModel { source: "glm".into(), anchors: 21.0, anchor_const_us: 0.0, anchor_per_request_us: 0.0, anchor_per_miss_row_us: 0.0, follower_alpha_us: 0.0, follower_knee: 0.0 };
    let data_parallel = report(1, 8, 7);
    let configs = [
        HisparseConfig { miss_table: None, ..config() },
        HisparseConfig { gpus_per_node: None, ..config() },
        HisparseConfig { kernel_model: Some(kernel_model), ..config() },
        HisparseConfig { miss_table: Some(Arc::new(miss_table(1024))), ..config() },
        // The table has no buffer of this size.
        HisparseConfig { buffer_tokens: 2048, ..config() },
        HisparseConfig { buffer_tokens: 0, ..config() },
        HisparseConfig { h2d_gb_per_s: 0.0, ..config() },
        HisparseConfig { host_dram_gb_per_node: 0.0, ..config() },
        HisparseConfig { exposed_io_fraction: 1.5, ..config() },
    ];
    let deployments = configs.into_iter().map(|config| (data_parallel.clone(), config))
        .chain([(decode_context_parallel(DcpExchange::Nccl), config()), (context_parallel(8), config())]);
    for (parallel, config) in deployments {
        let attention = parallel.attention;
        let before = original::build("m4".into(), &model, &draft, parallel.clone(), &demand, &bridge).unwrap().with_hisparse(&model, config.clone());
        let after = build("m4".into(), &model, &draft, parallel, &demand, Some(config.clone()), LayerFolding::AllIdentical, &bridge);
        assert!(after.is_err(), "{config:?}");
        let context = format!("{attention:?} {config:?} is refused");
        golden.original_answer(&context, before.is_err());
        golden.check_answer(&context, after.is_err());
    }
    golden.finish();
}

/// Under TP the ranks of a prefill read a prefix from the host tiers in shares and exchange them. The hand-written arch counts the
/// device buffer in that exchange, a fixed size whatever the prefix, and leaves out the K/V vectors; this program takes no such step.
#[test]
fn tier_reads_are_rejected() {
    let bridge = PerfApiBridge::structure_only();
    let (before, after) = build_offloaded("tp8", &tensor_parallel(8, 0, 8192), &HisparseConfig { prefill: HisparsePrefill::LoadOnce, ..config() }, &bridge);
    let before = MinimaxM4TargetModel(before);
    let step = |reads: &[u32]| iterwise_input(vec![Group { prefills: vec![(200_000, 4096)], decodes: vec![] }.iterwise()], reads.to_vec());
    let exchanged = |read: u32| {
        let evaluated = iterwise(&before, &step(&[read]));
        let slot = evaluated.tree.slots.iter().position(|slot| slot.name.contains("tier_read_all_gather")).unwrap();
        evaluated.inputs[slot]["bytes_per_peer"].as_u64().unwrap()
    };
    let buffer_share = 8192 * 68 * 256 / 8;
    // 1 token and 100_000: the buffer is in both, the K/V vectors in neither.
    assert!((buffer_share..2 * buffer_share).contains(&exchanged(1)));
    assert!(exchanged(100_000) < 100_000 * 68 * 256 / 8);
    assert!(IterwiseUnifiedModel::check_input(&after, &step(&[100_000])).unwrap_err().contains("hisparse"));
    assert_eq!(IterwiseUnifiedModel::check_input(&after, &step(&[])), Ok(()));
}

/// 68 layers x one 256-d FP8 vector.
const KV_BYTES_PER_TOKEN: u64 = 68 * 256;

/// A table whose grid points are the contexts the tests use; `scale` 0 is a cache that never misses.
fn round_miss_table(scale: f64) -> MissTable {
    let misses = |values: [f64; 2]| values.map(|misses| misses * scale).to_vec();
    MissTable {
        source: "unit test".into(),
        top_k: 2048,
        widths: vec![1, 8],
        ctx_points: vec![10_000.0, 100_000.0],
        buffers: vec![MissTableBuffer { buffer_tokens: 8192, misses_per_layer: vec![misses([160.0, 320.0]), misses([800.0, 1600.0])], prefetchable_fraction: vec![vec![0.0; 2]; 2] }],
    }
}

fn build_structure_offloaded(parallel: MinimaxM4Parallel, miss_scale: f64) -> UnisonMinimaxM4Model {
    let model = load_target();
    let config = HisparseConfig { h2d_gb_per_s: 50.0, exposed_io_fraction: 0.5, host_dram_gb_per_node: 2000.0, miss_table: Some(Arc::new(round_miss_table(miss_scale))), ..config() };
    build("m4".into(), &model, &load_draft(), parallel, &demand(&model), Some(config), LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).unwrap()
}

fn part<'a>(layout: &'a KvCacheLayout, name: &str) -> Option<&'a KvCachePart> {
    layout.parts.iter().find(|part| part.name == name)
}

/// Catches the shared KV left on the GPU, a buffer charged at another width or placement than `msa2_kv`, the index keys or the draft window
/// moved off the GPU, or a host tier sized off one copy under TP.
#[test]
fn hisparse_swaps_the_shared_kv_for_a_device_buffer() {
    for tensor_parallel_size in [1_u16, 8] {
        let ranks = u64::from(tensor_parallel_size);
        let plain = SpeculativeUnifiedModel::kv_cache_layout(&build_structure(report(tensor_parallel_size, 1, 7)));
        let model = build_structure_offloaded(report(tensor_parallel_size, 1, 7), 1.0);
        let layout = SpeculativeUnifiedModel::kv_cache_layout(&model);
        layout.check_placement(tensor_parallel_size).unwrap();
        layout.validate().unwrap();
        assert!(part(&layout, "msa2_kv").is_none());
        for kept in ["msa2_index", "dspark_draft"] {
            assert_eq!(part(&layout, kept), part(&plain, kept), "{kept}");
        }
        let buffer = part(&layout, DEVICE_BUFFER_PART).unwrap();
        assert_eq!((buffer.growth, buffer.prefix_reusable), (KvGrowth::PerRequest, false));
        assert_eq!(buffer.placement, part(&plain, "msa2_kv").unwrap().placement);
        assert_eq!(buffer.per_gpu_bytes_per_entry(), (8192 * KV_BYTES_PER_TOKEN) as f64);
        assert_eq!(layout.per_token_bytes(), plain.per_token_bytes() - KV_BYTES_PER_TOKEN * ranks);
        let offload = SpeculativeUnifiedModel::kv_host_offload(&model).unwrap();
        assert_eq!(offload.host_bytes_per_token, KV_BYTES_PER_TOKEN * ranks);
        assert_eq!(offload.device_bytes_per_request, buffer.bytes_per_entry);
        // 2000 GB over the node's 8 GPUs.
        assert_eq!(offload.host_bytes_per_partition, 250_000_000_000 * ranks);
        assert_eq!(offload.prefill_latent_bytes_per_token, 0);
        // A PD receiver takes the hand-off's shared KV into host DRAM.
        assert_eq!(part(&model.handoff_receiver_layout(), "msa2_kv"), part(&plain, "msa2_kv"));
    }
}

/// Catches an owner's buffer or host copy sized by its projection group instead of the one rank that holds the request.
#[test]
fn an_owner_keeps_one_buffer_and_one_host_copy_per_request() {
    for (tensor_parallel_size, data_parallel_size) in [(8, 1), (4, 2)] {
        let plain = SpeculativeUnifiedModel::kv_cache_layout(&build_structure(owner(tensor_parallel_size, data_parallel_size, 7)));
        let model = build_structure_offloaded(owner(tensor_parallel_size, data_parallel_size, 7), 1.0);
        let layout = SpeculativeUnifiedModel::kv_cache_layout(&model);
        layout.check_placement(1).unwrap();
        assert!(part(&layout, "msa2_kv").is_none());
        assert_eq!(part(&layout, "msa2_index"), part(&plain, "msa2_index"));
        assert_eq!(part(&layout, DEVICE_BUFFER_PART).unwrap().bytes_per_entry, 8192 * KV_BYTES_PER_TOKEN);
        let offload = SpeculativeUnifiedModel::kv_host_offload(&model).unwrap();
        assert_eq!((offload.host_bytes_per_token, offload.device_bytes_per_request, offload.host_bytes_per_partition), (KV_BYTES_PER_TOKEN, 8192 * KV_BYTES_PER_TOKEN, 250_000_000_000));
    }
}

/// Decode requests of these contexts, one list per attention DP group.
fn decode_input(contexts: &[Vec<u32>], draft_tokens: u32) -> SpeculativeArchInput {
    let groups: Vec<_> = contexts.iter().map(|contexts| Group { prefills: vec![], decodes: contexts.iter().map(|&context| (context, draft_tokens + 1)).collect() }).collect();
    speculative_input(&groups, draft_tokens)
}

/// Half of the time to copy this many missing K/V vectors in each of the 68 layers at 50 GB/s.
fn exposed_ms(misses_per_layer: f64) -> f64 {
    0.5 * misses_per_layer * 256.0 * 68.0 / 50e9 * 1e3
}

/// The copies of one step, and what they add to the step of the same deployment with the cache on the GPU.
fn assert_step_waits(parallel: MinimaxM4Parallel, input: &SpeculativeArchInput, group_misses: &[f64], longest: f64) {
    let (plain, offloaded) = (evaluate_speculative(&build_structure(parallel.clone()), input), evaluate_speculative(&build_structure_offloaded(parallel, 1.0), input));
    let copied: Vec<f64> = copies(&offloaded).iter().map(|copy| f64::from(copy.m.time_ms)).collect();
    assert_eq!(copied.len(), group_misses.len());
    assert!(copied.iter().zip(group_misses).all(|(copied, &misses)| (copied - exposed_ms(misses)).abs() < 1e-6), "{copied:?}");
    let added = f64::from(offloaded.total.m.time_ms) - f64::from(plain.total.m.time_ms);
    assert!((added - exposed_ms(longest)).abs() < 1e-3, "{added}");
}

/// Catches a DP group without its copy (or one per TP rank), a context the buffer holds billed, or misses read at another width.
#[test]
fn one_io_step_per_attention_dp_group_and_none_inside_the_buffer() {
    for (tensor_parallel_size, data_parallel_size) in [(1, 8), (8, 2), (8, 1)] {
        let groups = usize::from(data_parallel_size);
        // Group 0: one request inside the buffer, one at 100K that misses 1600 at 8 rows; the others idle.
        let mut contexts = vec![Vec::new(); groups];
        contexts[0] = vec![8192, 100_000];
        let mut misses = vec![0.0; groups];
        misses[0] = 1600.0;
        assert_step_waits(report(tensor_parallel_size, data_parallel_size, 7), &decode_input(&contexts, 7), &misses, 1600.0);
        assert_step_waits(report(tensor_parallel_size, data_parallel_size, 7), &decode_input(&vec![vec![8192]; groups], 7), &vec![0.0; groups], 0.0);
    }
    // Without a draft the table is read at one row.
    assert_step_waits(report(1, 1, 0), &decode_input(&[vec![100_000]], 0), &[320.0], 320.0);
}

/// Catches one copy billed for a whole projection group, ranks' copies summed instead of maxed, or a request billed to a rank not owning it.
#[test]
fn an_owner_step_waits_for_the_rank_with_the_most_misses() {
    // Rank 2 owns one missing request, rank 5 two; the rest hit or idle.
    let mut contexts = vec![vec![8192]; 8];
    contexts[0].clear();
    contexts[2] = vec![100_000];
    contexts[5] = vec![100_000, 8192, 100_000];
    for (tensor_parallel_size, data_parallel_size) in [(8, 1), (4, 2)] {
        assert_step_waits(owner(tensor_parallel_size, data_parallel_size, 7), &decode_input(&contexts, 7), &[0.0, 0.0, 1600.0, 0.0, 0.0, 3200.0, 0.0, 0.0], 3200.0);
    }
}

/// Catches HiSparse changing an owner step by anything but its copy.
#[test]
fn an_owner_step_without_misses_is_the_plain_step() {
    let input = decode_input(&vec![vec![100_000, 50_000]; 8], 7);
    let plain = evaluate_speculative(&build_structure(owner(8, 1, 7)), &input);
    let offloaded = evaluate_speculative(&build_structure_offloaded(owner(8, 1, 7), 0.0), &input);
    assert_eq!(offloaded.total.m.time_ms, plain.total.m.time_ms);
    let kernels = |evaluated: &comparison::Evaluated| -> Vec<(String, Value, f32)> {
        evaluated.tree.slots.iter().zip(&evaluated.inputs).zip(&evaluated.slots).filter(|((slot, _), _)| slot.kind != HISPARSE_H2D_IO_KIND)
            .map(|((slot, input), metrics)| (slot.name.clone(), input.clone(), metrics.m.time_ms)).collect()
    };
    assert_eq!(kernels(&offloaded), kernels(&plain));
}

/// Catches the draft window blocking a hand-off no prefill sends it in, the decode's own accounting changing with it, or the exception
/// widening to a target part.
#[test]
fn a_handoff_takes_the_draft_window_as_state_the_decode_builds() {
    use crate::worker::kv::check_handoff_layouts;
    for (tensor_parallel_size, data_parallel_size) in [(1, 8), (8, 1), (1, 64)] {
        let model = build_structure(report(tensor_parallel_size, data_parallel_size, 7));
        let own = SpeculativeUnifiedModel::kv_cache_layout(&model);
        assert_eq!(part(&own, "dspark_draft").unwrap().growth, KvGrowth::SlidingWindow { window_tokens: 2048 });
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

/// Every layer records its copy on the rank that attends, between the selection it reads and the attention, into that layer's own
/// buffer; the listing of one rank has the gaps of the same deployment with the cache on the GPU.
#[test]
fn each_layer_records_its_copy_on_the_rank_that_attends() {
    let bridge = PerfApiBridge::structure_only();
    let (model, draft) = (load_target(), load_draft());
    let deployments = [(report(1, 8, 7), vec![3]), (tensor_parallel(8, 7, 8192), vec![]), (owner(4, 2, 7), vec![1, 2]), (report(1, 8, 0), vec![0])];
    for (parallel, rank) in deployments {
        let demand = demand(&model);
        let list = |config: Option<HisparseConfig>, group: Group| {
            let input = speculative_input(&groups_of(&[group], parallel.attn_dp_groups()), parallel.draft_tokens);
            let ((), mut runs) = listing::collect(Some(rank.clone()), WorkspaceParams::default(), || {
                let built = build("m4".into(), &model, &draft, parallel.clone(), &demand, config, LayerFolding::AllIdentical, &bridge).unwrap();
                built.eval_speculative_iter(&input, &mut Vec::new(), &mut Vec::new());
            });
            runs.remove(0)
        };
        let decode = Group { prefills: vec![], decodes: decodes(5, 60_000, parallel.draft_tokens + 1) };
        let run = list(Some(config()), decode.clone());
        assert_eq!(run["gaps"], list(None, decode)["gaps"]);
        let calls = run["calls"].as_array().unwrap();
        let copies: Vec<usize> = (0..calls.len()).filter(|&index| calls[index]["name"] == "host_kv_miss_copy").collect();
        assert_eq!(copies.len(), 68);
        for (layer, &index) in copies.iter().enumerate() {
            let call = &calls[index];
            assert_eq!((&call["layer"], &call["row_mismatches"]), (&json_of(layer), &json_of(Vec::<u32>::new())));
            assert!(call["conditions"].as_array().unwrap().iter().all(|condition| condition["met"] == true));
            assert_eq!(call["writes"][0]["tensor"], format!("layers.{layer}.attention.kv_device_buffer"));
            assert_eq!(call["writes"][0]["shape"], json_of([5, 8192, 256]));
            assert!(calls[call["reads"][0]["written_by"].as_u64().unwrap() as usize]["name"].as_str().unwrap().starts_with("indexer"));
            assert!(calls[index + 1]["name"].as_str().unwrap().starts_with("attn_decode"));
        }
        // One priced slot for this rank; with nothing to copy the steps do not run.
        assert_eq!(calls.iter().filter(|call| call["name"] == "host_kv").count(), 1);
        let prefill = list(Some(config()), Group { prefills: vec![(50_000, 64)], decodes: vec![] });
        let idle = prefill["calls"].as_array().unwrap().iter().filter(|call| call["name"] == "host_kv_miss_copy");
        assert!(idle.flat_map(|call| call["conditions"].as_array().unwrap()).any(|condition| condition["met"] == false));
    }
}

fn json_of(value: impl serde::Serialize) -> Value {
    serde_json::to_value(value).unwrap()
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
    for tag in [
        "minimax_m4_dp_attn_ep_moe_dspark",
        "minimax_m4_tp_attn_ep_moe_dspark",
        "minimax_m4_owner_attn_ep_moe_dspark",
    ] {
        let sel: crate::arch_selector::config::IterArchSel =
            serde_json::from_value(serde_json::json!({
                "type": tag,
                "model_config": "model/config/minimax_m4.json",
                "fp8": true,
                "hisparse_buffer_tokens": 8192,
                "hisparse_gpus_per_node": 8,
                "hisparse_h2d_gb_per_s": 64.0,
                "hisparse_exposed_io_fraction": 1.0,
                "hisparse_miss_table": path.to_string_lossy(),
                "hisparse_prefill": "load_once",
            }))
            .unwrap();
        assert_eq!(sel.hisparse(), Ok(None));
        let c = sel.minimax_m4_hisparse().unwrap().unwrap();
        assert_eq!(c.buffer_tokens, 8192);
        assert_eq!(c.gpus_per_node, Some(8));
        assert_eq!(c.h2d_gb_per_s, 64.0);
        assert_eq!(c.exposed_io_fraction, 1.0);
        assert_eq!(
            c.prefill,
            crate::unison::op::hisparse::HisparsePrefill::LoadOnce
        );
        assert!(c.miss_table.is_some());
        let plain: crate::arch_selector::config::IterArchSel =
            serde_json::from_value(serde_json::json!({
                "type": tag,
                "model_config": "model/config/minimax_m4.json",
                "fp8": true,
            }))
            .unwrap();
        assert_eq!(plain.minimax_m4_hisparse(), Ok(None));
    }
}
