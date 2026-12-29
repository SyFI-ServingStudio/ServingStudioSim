use crate::models::deepseek_v41::config::DeepseekV41ModelCfg;
use crate::models::deepseek_v41::kv_layout::kv_cache_layout;
use crate::models::deepseek_v41::rules::data_parallel::{engine_rules, DeepseekV41VllmDpParallel, DP_SIZE};
use crate::models::deepseek_v41::rules::dspark::DsparkCfg;
use crate::models::deepseek_v41::rules::vllm::vllm_default_cudagraph_capture_sizes;
use crate::models::test_support::config_file;
use model_shared::spec::ModelSpec;
use kernel::expert_demand::ExpertDemand;
use crate::worker::kv::{KvAccounting, KvAccountingOptions};

const CONFIG: &str = "deepseek_v41_flash.json";

fn model_cfg() -> DeepseekV41ModelCfg {
    let spec = ModelSpec {
        model_config: config_file(CONFIG).display().to_string(),
        num_layers: None,
        sim_num_layers: None,
        fp8: true,
    };
    DeepseekV41ModelCfg::from_json(&config_file(CONFIG), &spec).unwrap()
}

fn dspark() -> DsparkCfg {
    DsparkCfg::from_json(&config_file(CONFIG)).unwrap()
}

fn parallel() -> DeepseekV41VllmDpParallel {
    DeepseekV41VllmDpParallel {
        gpu_name: "NVIDIA B200".into(),
        max_model_len: 131_072,
        decoder_swa_bounded_replay: true,
        max_num_batched_tokens: 2048,
        max_num_seqs: 64,
        cudagraph_capture_sizes: vllm_default_cudagraph_capture_sizes(2048),
        deepinfer: None,
        dp_size: DP_SIZE,
    }
}

fn uniform_demand() -> ExpertDemand {
    ExpertDemand::Popularity {
        layerwise_global_ppm: vec![vec![1_000_000 / 384; 384]; 40],
    }
}

#[test]
fn deepseek_v41_kv_cache_layout_reproduces_vllms_packed_groups() {
    let layout = kv_cache_layout(&model_cfg(), 4, 0);
    let part = |name: &str| {
        layout
            .parts
            .iter()
            .find(|part| part.name == name)
            .unwrap()
            .clone()
    };
    let padded = |name: &str| part(name).overhead.padded_bytes_per_entry.unwrap();
    // vLLM block of 128 tokens: 3 x (18432 + 8704) + (36864 + 16896)
    // = 135168 B per rank packs the groups; the MXFP8 stride alignment
    // lcm(528, 288, 512) = 50688 B rounds the block to 152064 B
    // (1188 B/token), replicated on 4 ranks.
    let (anchor, stride) = (135_168, 152_064);
    assert_eq!(layout.engine.fixed_device_bytes, 4 * stride);
    assert_eq!(
        padded("c2_kv") / 2 + padded("c2_indexer") / 2 + padded("c1_kv") + padded("c1_indexer"),
        4 * stride / 128
    );
    // Five SWA groups of eight layers (by the unaligned anchor), each
    // paying the aligned stride per 32-token block.
    assert_eq!(anchor / (32 * 528), 8);
    assert_eq!(padded("swa"), 4 * 5 * stride / 32);
    assert_eq!(part("swa").bytes_per_entry, 4 * 40 * 528);
    // Three compressor rings of 32 KiB share one block per request.
    assert_eq!(
        (
            part("compressor_ring").bytes_per_entry,
            padded("compressor_ring")
        ),
        (4 * 3 * 32_768, 4 * stride)
    );
    assert!(!part("swa").prefix_reusable && !part("compressor_ring").prefix_reusable);

    // The DSpark drafter's three SWA layers make 43: six SWA groups.
    let dspark = kv_cache_layout(&model_cfg(), 4, 3);
    let dspark_swa = dspark
        .parts
        .iter()
        .find(|part| part.name == "swa")
        .unwrap()
        .clone();
    assert_eq!(dspark_swa.bytes_per_entry, 4 * 43 * 528);
    assert_eq!(
        dspark_swa.overhead.padded_bytes_per_entry.unwrap(),
        4 * 6 * stride / 32
    );
    // TP4 + DSpark capture (fork 5629b26146, 1017 checkpoint): 566,723
    // blocks (80.26 GiB) per rank logged "GPU KV cache size: 40,746,855
    // tokens, Maximum concurrency for 131,072 tokens per request: 310.87x".
    let options = KvAccountingOptions {
        max_in_flight_tokens: Some(2 * 2048),
        ..Default::default()
    };
    let accounting = KvAccounting::resolve(&dspark, options, 4 * 566_723 * stride).unwrap();
    let concurrency = accounting.concurrency_at(131_072);
    assert!(
        (concurrency / 310.87 - 1.0).abs() < 0.005,
        "{concurrency} vs 310.87"
    );
}

/// The TP4 DSpark capture's KV pool: 566,723 blocks per rank of
/// 152,064 B logged "GPU KV cache size: 40,746,855 tokens, Maximum
/// concurrency for 131,072 tokens per request: 310.87x". The draft adds three SWA layers
/// to the target's 40 (six 32-token SWA groups instead of five).
#[test]
fn deepseek_v41_kv_cache_layout_reproduces_the_dspark_capture_pool() {
    let layout = kv_cache_layout(&model_cfg(), 4, dspark().num_draft_layers);
    let block = 152_064_u64;
    assert_eq!(layout.engine.fixed_device_bytes, 4 * block);
    let options = KvAccountingOptions {
        max_in_flight_tokens: Some(2 * 2048),
        ..Default::default()
    };
    let budget = 4 * 566_723 * block;
    let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
    let concurrency = accounting.concurrency_at(131_072);
    let logged = 310.87;
    assert!(
        (concurrency / logged - 1.0).abs() < 0.005,
        "{concurrency} vs {logged}"
    );
}

/// The DP4 DSpark capture's per-rank pool: 493,892 blocks of the TP1
/// stride logged 270.92x at 131,072 tokens (35,510,374 tokens).
#[test]
fn deepseek_v41_kv_cache_layout_reproduces_the_dp4_dspark_pool() {
    let dspark = dspark();
    let layout = kv_cache_layout(&model_cfg(), 1, dspark.num_draft_layers);
    let block = layout.engine.fixed_device_bytes;
    let options = KvAccountingOptions {
        max_in_flight_tokens: Some(2 * 2048),
        ..Default::default()
    };
    let accounting = KvAccounting::resolve(&layout, options, 493_892 * block).unwrap();
    let concurrency = accounting.concurrency_at(131_072);
    assert!(
        (concurrency / 270.92 - 1.0).abs() < 0.005,
        "{concurrency} vs 270.92"
    );
}

#[test]
fn deepseek_v41_dp_kv_layout_is_one_rank_of_the_tp_layout() {
    let rules = engine_rules(&model_cfg(), &parallel(), &uniform_demand()).unwrap();
    let stride = 152_064;
    // Nothing replicated: one rank's packed block and null block.
    assert_eq!(rules.kv_cache_layout.engine.fixed_device_bytes, stride);
    // DP4/EP4 + DSpark capture (fork 5629b26146, 1017 checkpoint): rank 0
    // fit 493,892 blocks and logged "GPU KV cache size: 35,510,374 tokens,
    // Maximum concurrency for 131,072 tokens per request: 270.92x".
    let dspark = kv_cache_layout(&model_cfg(), 1, 3);
    let options = KvAccountingOptions {
        max_in_flight_tokens: Some(2 * 2048),
        ..Default::default()
    };
    let accounting = KvAccounting::resolve(&dspark, options, 493_892 * stride).unwrap();
    let concurrency = accounting.concurrency_at(131_072);
    assert!(
        (concurrency / 270.92 - 1.0).abs() < 0.005,
        "{concurrency} vs 270.92"
    );
}
