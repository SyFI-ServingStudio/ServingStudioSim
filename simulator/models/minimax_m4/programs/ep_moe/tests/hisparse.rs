//! The K/V cache in host memory (`hisparse_*`): cache facts, the blocks each layer loads and rejections. No step has a price: the kernel
//! that loads missing rows is not compiled for this model's 4 KiB blocks ([`no_kernel_loads_this_models_blocks`]). A TP prefill that read prefixes from the host tiers is rejected
//! ([`tier_reads_are_rejected`]).

use std::sync::Arc;

use serde_json::Value;

use super::*;
use op::hisparse::{DEVICE_BUFFER_PART, HisparseConfig, HisparsePrefill, MissTable, MissTableBuffer};
use contract::kv_layout::{KvCachePart, KvGrowth};
use language::compile::listing;
use language::workspace::WorkspaceParams;

/// Misses per layer in tokens: at 100K context 320 for one row and 1600 for eight.
fn miss_table(top_k: u32) -> MissTable {
    let buffers = vec![MissTableBuffer { buffer_tokens: 8192, misses_per_layer: vec![vec![160.0, 320.0], vec![800.0, 1600.0]] }];
    MissTable { source: "synthetic, for tests".into(), top_k, widths: vec![1, 8], ctx_points: vec![10_000.0, 100_000.0], buffers }
}

fn config() -> HisparseConfig {
    HisparseConfig { buffer_tokens: 8192, host_dram_gb_per_node: 2000.0, gpus_per_node: Some(8), miss_table: Arc::new(miss_table(2048)), prefill: HisparsePrefill::None }
}

fn build_offloaded(name: &str, parallel: &MinimaxM4Parallel, config: &HisparseConfig, bridge: &PerfApiBridge) -> UnisonMinimaxM4Model {
    let (model, draft) = (load_target(), load_draft());
    let demand = report_demand(&model, parallel.ep_size());
    build(name.to_string(), &model, &draft, parallel.clone(), &demand, Some(config.clone()), LayerFolding::AllIdentical, bridge).unwrap()
}

/// Catches 4 KiB blocks priced from the rows of a kernel that copies 576 bytes.
#[test]
fn no_kernel_loads_this_models_blocks() {
    let bridge = PerfApiBridge::structure_only();
    bridge.enable_config_records();
    let (model, draft) = (load_target(), load_draft());
    for parallel in [report(1, 8, 7), report(8, 1, 7), owner(8, 1, 7), report(1, 8, 0)] {
        let built = build("m4".into(), &model, &draft, parallel, &demand(&model), Some(config()), LayerFolding::AllIdentical, &bridge);
        let error = format!("{:?}", built.err().expect("the kernel cannot run"));
        assert!(error.contains("not 4096"), "{error}");
    }
}

#[test]
fn rejects_bad_configs() {
    let bridge = PerfApiBridge::structure_only().answering_misses();
    let (model, draft) = (load_target(), load_draft());
    let demand = demand(&model);
    let data_parallel = report(1, 8, 7);
    let configs = [
        HisparseConfig { gpus_per_node: None, ..config() },
        HisparseConfig { miss_table: Arc::new(miss_table(1024)), ..config() },
        // The table has no buffer of this size.
        HisparseConfig { buffer_tokens: 2048, ..config() },
        HisparseConfig { buffer_tokens: 0, ..config() },
        HisparseConfig { host_dram_gb_per_node: 0.0, ..config() },
    ];
    let deployments = configs.into_iter().map(|config| (data_parallel.clone(), config))
        .chain([(decode_context_parallel(), config()), (context_parallel(8), config())]);
    for (parallel, config) in deployments {
        let built = build("m4".into(), &model, &draft, parallel, &demand, Some(config.clone()), LayerFolding::AllIdentical, &bridge);
        assert!(built.is_err(), "{config:?}");
    }
}

/// Under TP the ranks of a prefill read a prefix from the host tiers in shares and exchange them; the program does not model that
/// exchange with the K/V cache in host memory, and takes no such step.
#[test]
fn tier_reads_are_rejected() {
    let bridge = PerfApiBridge::structure_only().answering_misses();
    let model = build_offloaded("tp8", &tensor_parallel(8, 0, 8192), &HisparseConfig { prefill: HisparsePrefill::LoadOnce, ..config() }, &bridge);
    let step = |reads: &[u32]| iterwise_input(vec![Group { prefills: vec![(200_000, 4096)], decodes: vec![] }.iterwise()], reads.to_vec());
    assert!(IterwiseUnifiedModel::check_input(&model, &step(&[100_000])).unwrap_err().contains("hisparse"));
    assert_eq!(IterwiseUnifiedModel::check_input(&model, &step(&[])), Ok(()));
}

/// 68 layers x one 256-d FP8 vector.
const KV_BYTES_PER_TOKEN: u64 = 68 * 256;

fn build_structure_offloaded(parallel: MinimaxM4Parallel) -> UnisonMinimaxM4Model {
    build_offloaded("m4", &parallel, &config(), &PerfApiBridge::structure_only().answering_misses())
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
        let model = build_structure_offloaded(report(tensor_parallel_size, 1, 7));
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
        let model = build_structure_offloaded(owner(tensor_parallel_size, data_parallel_size, 7));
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

/// (requests, blocks) each rank loads in one layer.
fn loads(parallel: MinimaxM4Parallel, contexts: &[Vec<u32>]) -> Vec<(u64, u64)> {
    let input = decode_input(contexts, parallel.draft_tokens);
    let evaluated = evaluate_speculative(&build_structure_offloaded(parallel), &input);
    let loads: Vec<_> = evaluated.tree.slots.iter().zip(&evaluated.inputs).filter(|(slot, _)| slot.kind == "host_row_cache_admit")
        .map(|(_, input)| (input["requests"].as_u64().unwrap(), input["missing_rows"].as_u64().unwrap())).collect();
    // Identical layers share their slots; every distinct layer has one per rank.
    let mut layers = loads.chunks(contexts.len());
    let first = layers.next().expect("a slot").to_vec();
    assert!(layers.all(|layer| layer == first), "{loads:?}");
    first
}

/// Catches a DP group without its load, a context the buffer holds loaded, tokens counted as blocks, or misses read at another width.
#[test]
fn each_attention_dp_group_loads_its_own_missing_blocks() {
    for (tensor_parallel_size, data_parallel_size) in [(1, 8), (8, 2), (8, 1)] {
        // Group 0: one request inside the buffer, one at 100K that misses 1600 tokens at 8 rows; the others idle.
        let mut contexts = vec![Vec::new(); usize::from(data_parallel_size)];
        contexts[0] = vec![8192, 100_000];
        let mut expected = vec![(0, 0); contexts.len()];
        expected[0] = (1, 1600 / 16);
        assert_eq!(loads(report(tensor_parallel_size, data_parallel_size, 7), &contexts), expected);
    }
    // Without a draft the table is read at one row.
    assert_eq!(loads(report(1, 1, 0), &[vec![100_000]]), [(1, 320 / 16)]);
}

/// Catches one load for a whole projection group, or a request counted on a rank not owning it.
#[test]
fn each_owner_loads_its_own_requests_blocks() {
    // Rank 2 owns one missing request, rank 5 two; the rest hit or idle.
    let mut contexts = vec![vec![8192]; 8];
    contexts[0].clear();
    contexts[2] = vec![100_000];
    contexts[5] = vec![100_000, 8192, 100_000];
    for (tensor_parallel_size, data_parallel_size) in [(8, 1), (4, 2)] {
        assert_eq!(loads(owner(tensor_parallel_size, data_parallel_size, 7), &contexts), [(0, 0), (0, 0), (1, 100), (0, 0), (0, 0), (2, 200), (0, 0), (0, 0)]);
    }
}

/// Every layer records its load on the rank that attends, between the selection it reads and the attention, into that layer's own
/// buffer; the listing of one rank has the gaps of the same deployment with the cache on the GPU.
#[test]
fn each_layer_records_its_load_on_the_rank_that_attends() {
    let bridge = PerfApiBridge::structure_only().answering_misses();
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
        let loads: Vec<usize> = (0..calls.len()).filter(|&index| calls[index]["name"] == "host_kv_admit").collect();
        assert_eq!(loads.len(), 68);
        for (layer, &index) in loads.iter().enumerate() {
            let call = &calls[index];
            assert_eq!((&call["layer"], &call["row_mismatches"]), (&json_of(layer), &json_of(Vec::<u32>::new())));
            assert!(call["conditions"].as_array().unwrap().iter().all(|condition| condition["met"] == true));
            assert_eq!(call["writes"][1]["tensor"], format!("layers.{layer}.attention.kv_device_buffer"));
            assert_eq!(call["writes"][1]["shape"], json_of([5, 8192, 256]));
            assert!(calls[call["reads"][0]["written_by"].as_u64().unwrap() as usize]["name"].as_str().unwrap().starts_with("indexer"));
            assert!(calls[index + 1]["name"].as_str().unwrap().starts_with("attn_decode"));
        }
    }
}

fn json_of(value: impl serde::Serialize) -> Value {
    serde_json::to_value(value).unwrap()
}
