//! The K/V cache in host memory (`hisparse_*`) against the hand-written arch's `with_hisparse`: the same kernels, Inputs and results
//! (bit for bit), the same cache facts, and the same rejections. The one intended difference is a TP prefill that read prefixes from
//! the host tiers ([`tier_reads_are_rejected`]).

use std::sync::Arc;

use super::*;
use crate::arch::config::IterArchSel;
use crate::arch::hisparse::{HisparseConfig, HisparsePrefill, KernelModel, MissTable, MissTableBuffer, HISPARSE_H2D_IO_KIND};
use crate::arch::kv_layout::KvCacheLayout;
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

/// The cache facts of both contracts.
fn assert_same_cache(name: &str, before: &dyn SpeculativeUnifiedModel, after: &UnisonMinimaxM4Model) {
    let facts = |model: &dyn SpeculativeUnifiedModel| {
        let layout = |layout: KvCacheLayout| serde_json::to_value(layout).unwrap().to_string();
        (layout(model.kv_cache_layout()), layout(model.handoff_receiver_layout()), model.kv_host_offload(), format!("{:?}", model.weight_layout()),
            (model.max_model_len(), model.gpus_per_replica(), model.num_attn_dp_groups(), model.num_attn_shards()))
    };
    assert_eq!(facts(before), facts(after), "{name}");
    assert!(SpeculativeUnifiedModel::kv_host_offload(after).is_some(), "{name}");
}

fn speculative(model: &dyn SpeculativeUnifiedModel, input: &SpeculativeArchInput) -> comparison::Evaluated {
    assert_eq!(model.check_input(input), Ok(()));
    comparison::Evaluated::new(comparison::tree_from(model.cost_log_manifest()), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(input, slots, scratch, inputs))
}

fn iterwise(model: &dyn IterwiseUnifiedModel, input: &UnifiedArchInput) -> comparison::Evaluated {
    comparison::Evaluated::iterwise(model, comparison::tree_from(model.cost_log_manifest()), input)
}

fn assert_same_step(context: &str, before: &comparison::Evaluated, after: &comparison::Evaluated) {
    let idle = comparison::assert_same(context, before, after);
    assert!(idle.is_empty(), "{context}: the Inputs of slots that did not run differ: {idle:?}");
}

/// What the host copies of one step are priced at, one slot per attention DP group.
fn copies(evaluated: &comparison::Evaluated) -> Vec<LeafMetrics> {
    evaluated.tree.slots.iter().zip(&evaluated.slots).filter(|(slot, _)| slot.kind == HISPARSE_H2D_IO_KIND).map(|(_, metrics)| *metrics).collect()
}

fn compare(deployments: Vec<(String, MinimaxM4Parallel)>, configs: &[(&str, HisparseConfig)], bridge: &PerfApiBridge) {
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
            assert_same_cache(&context, &before, &after);
            let before_target = (draft_tokens == 0).then(|| MinimaxM4TargetModel(build_offloaded(&name, &parallel, config, bridge).0));
            if let Some(before) = &before_target {
                assert_eq!(IterwiseUnifiedModel::kv_host_offload(before), IterwiseUnifiedModel::kv_host_offload(&after), "{context}");
                assert_eq!(format!("{:?}", IterwiseUnifiedModel::kv_cache_layout(before)), format!("{:?}", IterwiseUnifiedModel::kv_cache_layout(&after)), "{context}");
                assert_eq!(before.prefix_redistribution(), after.prefix_redistribution(), "{context}");
            }
            let mut copied = false;
            for (batch_name, pattern) in &batches {
                let context = format!("{context} {batch_name}");
                let groups = groups_of(pattern, parallel.attn_dp_groups());
                let input = speculative_input(&groups, draft_tokens);
                let expected = speculative(&before, &input);
                assert_eq!(copies(&expected).len(), usize::from(parallel.attn_dp_groups()));
                copied |= copies(&expected).iter().any(|copy| copy.m.bytes > 0.0);
                assert_same_step(&context, &expected, &speculative(&after, &input));
                if let Some(before) = &before_target {
                    let input = iterwise_input(groups.iter().map(Group::iterwise).collect(), vec![]);
                    assert_same_step(&format!("{context} iterwise"), &iterwise(before, &input), &iterwise(&after, &input));
                }
            }
            assert!(copied, "{context}: no batch misses");
        }
    }
}

#[test]
fn structure_matches_original() {
    let bridge = PerfApiBridge::structure_only();
    for draft_tokens in [0, 3, 7] {
        let deployments = [tensor_parallel_deployments(draft_tokens).remove(0), tensor_parallel_deployments(draft_tokens).remove(5),
            data_parallel_deployments(draft_tokens).remove(0), owner_deployments(draft_tokens).remove(0), owner_deployments(draft_tokens).remove(4)];
        compare(deployments.into(), &configs(), &bridge);
    }
}

fn compare_priced(deployments: fn(u32) -> Vec<(String, MinimaxM4Parallel)>, draft_tokens: u32) {
    let (bridge, model, draft) = (PerfApiBridge::new().unwrap(), load_target(), load_draft());
    // A deployment with missing rows cannot be built on either side.
    let priced: Vec<_> = deployments(draft_tokens).into_iter().filter(|(name, parallel)| {
        let demand = report_demand(&model, parallel.ep_size());
        let missing = comparison::missing_profile_rows(|bridge| drop(original::build(name.clone(), &model, &draft, parallel.clone(), &demand, bridge).unwrap()));
        println!("{name} k={draft_tokens}: missing profile rows {missing:?}");
        missing.is_empty()
    }).collect();
    assert!(!priced.is_empty());
    compare(priced, &configs()[..3], &bridge);
}

#[test]
#[ignore = "needs profile_db"]
fn tensor_parallel_metrics_match_original_without_draft() {
    compare_priced(tensor_parallel_deployments, 0);
}

#[test]
#[ignore = "needs profile_db"]
fn tensor_parallel_metrics_match_original_with_draft() {
    compare_priced(tensor_parallel_deployments, 7);
}

#[test]
#[ignore = "needs profile_db"]
fn data_parallel_metrics_match_original_without_draft() {
    compare_priced(data_parallel_deployments, 0);
}

#[test]
#[ignore = "needs profile_db"]
fn data_parallel_metrics_match_original_with_draft() {
    compare_priced(data_parallel_deployments, 7);
}

#[test]
#[ignore = "needs profile_db"]
fn owner_metrics_match_original_without_draft() {
    compare_priced(owner_deployments, 0);
}

#[test]
#[ignore = "needs profile_db"]
fn owner_metrics_match_original_with_draft() {
    compare_priced(owner_deployments, 7);
}

/// The `hisparse_*` params of the three tags reach the program: both sides built from the same selector.
#[test]
fn the_selector_params_reach_the_program() {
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
                assert_eq!((format!("{:?}", IterwiseUnifiedModel::kv_cache_layout(&before)), IterwiseUnifiedModel::kv_host_offload(&before)),
                    (format!("{:?}", after.kv_cache_layout()), after.kv_host_offload()), "{context}");
                let input = iterwise_input(groups.iter().map(Group::iterwise).collect(), vec![]);
                assert_same_step(&context, &iterwise(&before, &input), &iterwise(&*after, &input));
            } else {
                let after = crate::unison::deployment::speculative(&sel, gpu, "m4", &bridge).unwrap();
                assert_eq!((format!("{:?}", before.kv_cache_layout()), SpeculativeUnifiedModel::kv_host_offload(&before)), (format!("{:?}", after.kv_cache_layout()), after.kv_host_offload()), "{context}");
                let input = speculative_input(&groups, draft_tokens);
                assert_same_step(&context, &speculative(&before, &input), &speculative(&*after, &input));
            }
        }
    }
}

#[test]
fn rejects_the_configs_the_original_rejects() {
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
        let before = original::build("m4".into(), &model, &draft, parallel.clone(), &demand, &bridge).unwrap().with_hisparse(&model, config.clone());
        let after = build("m4".into(), &model, &draft, parallel, &demand, Some(config.clone()), LayerFolding::AllIdentical, &bridge);
        assert!(before.is_err() && after.is_err(), "{config:?}");
    }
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

/// Every layer records its copy on the rank that attends, between the selection it reads and the attention, into that layer's own
/// buffer; the listing of one rank has the gaps of the same deployment with the cache on the GPU.
#[test]
fn each_layer_records_its_copy_on_the_rank_that_attends() {
    let bridge = PerfApiBridge::structure_only();
    let (model, draft) = (load_target(), load_draft());
    let deployments = [(report(1, 8, 7), vec![3]), (tensor_parallel(8, 7, 8192), vec![]), (owner(4, 2, 7), vec![1, 2]), (report(1, 8, 0), vec![0])];
    for (parallel, rank) in deployments {
        let demand = original::tests::demand(&model);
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
