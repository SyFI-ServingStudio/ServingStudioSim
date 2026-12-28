//! Kernel inputs of an iteration against hand-counted values, and the EP groups that build.

use std::path::Path;

use serde_json::json;

use super::config::{DeepseekV4ModelCfg, DeepseekV4VllmParallel};
use super::model::{DeepseekV4Model, Deployment};
use crate::arch_selector::config::ModelSpec;
use crate::contract::{ArchGroupInput, IterwiseUnifiedModel, UnifiedArchInput};
use crate::timing::routing::RoutingDistribution;
use crate::timing::PerfApiBridge;

fn model_cfg() -> DeepseekV4ModelCfg {
    let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/deepseek_v4_flash_0731.json");
    let spec = ModelSpec { model_config: config.to_str().unwrap().into(), num_layers: None, sim_num_layers: None, fp8: true, unison: false };
    DeepseekV4ModelCfg::from_json(&config, &spec).unwrap()
}

fn build(ep_size: u16, gpu_name: &str) -> DeepseekV4Model {
    let parallel = DeepseekV4VllmParallel { ep_size, nvl_num_gpu: ep_size, gpu_name: gpu_name.into(), serialize_streams: false, max_num_batched_tokens: 8192 };
    let deployment = Deployment::new(&model_cfg(), &parallel, &RoutingDistribution::uniform(256)).unwrap();
    DeepseekV4Model::build("v4", deployment, &PerfApiBridge::structure_only()).unwrap()
}

fn group(prefill: &[(u32, u32)], decode: &[u32]) -> ArchGroupInput {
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

fn input(groups: Vec<ArchGroupInput>) -> UnifiedArchInput {
    UnifiedArchInput { tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, ..Default::default() }
}

fn contexts(count: u32, first: u32) -> Vec<u32> {
    (0..count).map(|index| first + 397 * index % 40_000).collect()
}

/// The EP collectives span every rank, and each rank prices its own share of the 256 experts.
#[test]
fn any_ep_group_that_shards_the_experts_on_one_nvlink_domain_builds() {
    for (ep_size, gpu_name) in [(2_u16, "NVIDIA H200"), (4, "NVIDIA H100"), (8, "NVIDIA B200")] {
        let built = build(ep_size, gpu_name);
        let of_kind = |kind: &str| built.compiled.tree().slots.iter().filter(|slot| slot.kind == kind).map(|slot| &slot.kernel_config).collect::<Vec<_>>();
        for kind in ["moe_ep_all_gather", "moe_ep_reduce_scatter"] {
            assert!(!of_kind(kind).is_empty(), "{kind}");
            assert!(of_kind(kind).iter().all(|config| config["num_gpus"] == ep_size), "{kind} on EP{ep_size}");
        }
        let experts = of_kind("mxfp4_marlin_moe_gemm");
        assert!(!experts.is_empty() && experts.iter().all(|config| config["local_ppm"].as_array().unwrap().len() == 256 / usize::from(ep_size)));
        assert_eq!(built.gpus_per_replica(), ep_size);
        assert_eq!(built.num_attn_dp_groups(), ep_size);
    }
}

/// The Input of every launch of `v4.<name>` on the busiest rank, with the slot's config.
fn launched_inputs(model: &DeepseekV4Model, step: &UnifiedArchInput, name: &str) -> Vec<(serde_json::Value, serde_json::Value)> {
    let launches = model.compiled.slot_launches(&model.valid_batch(step));
    model.compiled.tree().slots.iter().zip(launches).filter(|(slot, _)| slot.name == format!("v4.{name}")).flat_map(|(slot, launched)| {
        launched.into_iter().flat_map(|launched| launched.inputs).map(|input| (slot.kernel_config.clone(), serde_json::to_value(input).unwrap()))
    }).collect()
}

/// Decode rows come first, then the prefill chunks' rows, at their positions in the context.
#[test]
fn mixed_step_orders_decode_before_prefill() {
    let model = build(4, "NVIDIA H200");
    let step = input(vec![group(&[(12, 4), (8, 1)], &[7, 15]), group(&[], &[]), group(&[], &[]), group(&[], &[])]);
    let of_ratio = |name: &str, ratio: u64| {
        let inputs: Vec<_> = launched_inputs(&model, &step, name).into_iter().filter(|(config, _)| config["compress_ratio"] == ratio).map(|(_, input)| input).collect();
        assert!(!inputs.is_empty() && inputs.iter().all(|input| input == &inputs[0]), "{name} ratio {ratio}: {inputs:?}");
        inputs[0].clone()
    };
    let decode = of_ratio("attn.decode", 4);
    assert_eq!((&decode["swa_valid_counts"], &decode["extra_valid_counts"]), (&json!([8, 16]), &json!([2, 4])));
    let store = of_ratio("attn.compress_store", 4);
    assert_eq!(store["row_positions"], json!([7, 15, 12, 13, 14, 15, 8]));
    assert_eq!(store["row_request_ids"], json!([0, 1, 2, 2, 2, 2, 3]));
    assert_eq!(of_ratio("attn.prefill", 4)["query_context_pairs"], json!([[4, 16], [1, 9]]));
}

/// A ratio-128 layer has no top-k: one decode at the longest context reads all 1,048,576 / 128 entries; a ratio-4 layer reads 512.
#[test]
fn c128_decode_reads_the_whole_compressed_context() {
    let step = input(vec![group(&[], &[1_048_575]), group(&[], &[]), group(&[], &[]), group(&[], &[])]);
    let decodes = launched_inputs(&build(4, "NVIDIA H200"), &step, "attn.decode");
    for (ratio, entries) in [(4, 512), (128, 8192)] {
        let counts: Vec<_> = decodes.iter().filter(|(config, _)| config["compress_ratio"] == ratio).map(|(_, input)| &input["extra_valid_counts"]).collect();
        assert!(!counts.is_empty() && counts.iter().all(|&counts| counts == &json!([entries])), "ratio {ratio}: {counts:?}");
    }
}

/// Four ranks of 32 rows gather 128: 768 routed rows over the rank's 64 experts (12 each) take blocks of 16. All 256 experts would give 8.
#[test]
fn experts_align_to_the_local_average_load() {
    let step = input(vec![group(&[], &contexts(32, 900)); 4]);
    let aligned = launched_inputs(&build(4, "NVIDIA H200"), &step, "ffn.align_blocks");
    assert!(!aligned.is_empty());
    assert!(aligned.iter().all(|(_, input)| input["num_tokens"] == 128 && input["block_size"] == 16), "{aligned:?}");
}
