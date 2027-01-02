//! The necessary-work accounting reaches every call a DSL deployment launches: each call is in a location of the deployment's
//! `model/work/location_maps` file or in its `no_work`, and each semantic row the deployment has is in a location a call reaches.
//!
//! The analyzer joins the two when it reads a run (`analyzer/rust/src/optimality/call_locations.rs`), and also matches layers. These
//! tests check the names, before anything runs.

use std::collections::BTreeSet;
use std::path::Path;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::arch_selector::build::builds_speculative_model;
use crate::arch_selector::config::IterArchSel;
use crate::arch_selector::test_selector::test_selector;
use cost_tree::is_communication_kind;
use kernel::PerfApiBridge;
use crate::arch_selector::programs;

#[derive(Deserialize)]
struct LocationMap {
    arch_types: Vec<String>,
    locations: Vec<Location>,
    no_work: BTreeSet<String>,
}

#[derive(Deserialize)]
struct Location {
    calls: Vec<String>,
    semantics: Vec<String>,
}

/// The selector a run parses. The calls do not depend on the experts' load.
fn selector(tag: &str, model_config: &str, params: &Value) -> IterArchSel {
    let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config").join(model_config);
    let mut arch = json!({ "type": tag, "model_config": config });
    arch.as_object_mut().unwrap().extend(params.as_object().unwrap().clone());
    test_selector(&arch)
}

/// The deployment's calls and `map` cover each other. One map serves every variant of a family: `absent` are the prefixes of the
/// semantic rows this deployment does not have.
fn assert_covers(map: &str, tag: &str, gpu: &str, model_config: &str, absent: &[&str], params: Value) {
    let context = format!("{map}: {tag} {params}");
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/work/location_maps").join(format!("{map}.json"));
    let LocationMap { arch_types, locations, no_work } = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    assert!(arch_types.iter().any(|name| name == tag), "{context}: the map is not for this arch type");
    let (selector, bridge) = (selector(tag, model_config, &params), PerfApiBridge::structure_only());
    let manifest = if builds_speculative_model(&selector) {
        programs::speculative(&selector, gpu, "unified", &bridge).unwrap_or_else(|error| panic!("{context}: {error:#}")).cost_log_manifest()
    } else {
        programs::iterwise(&selector, gpu, "unified", &bridge).unwrap_or_else(|error| panic!("{context}: {error:#}")).cost_log_manifest()
    };
    assert_eq!(manifest.slots.len(), manifest.slot_origins.len(), "{context}");

    // Each call as the slot spells it: `<call>[.<leaf>]`.
    let calls: BTreeSet<&str> = manifest.slots.iter().zip(&manifest.slot_origins)
        .filter(|(slot, _)| !is_communication_kind(&slot.kind))
        .map(|(slot, origin)| {
            let start = slot.name.find(&format!(".{}", origin.call)).unwrap_or_else(|| panic!("{context}: slot {} is not named by its call", slot.name));
            &slot.name[start + 1..]
        })
        .collect();
    let reached: Vec<&Location> = locations.iter().filter(|location| location.calls.iter().any(|call| calls.contains(call.as_str()))).collect();
    let without_location: Vec<_> = calls.iter().filter(|&&call| !no_work.contains(call) && !reached.iter().any(|location| location.calls.iter().any(|name| name == call))).collect();
    let reached_rows: BTreeSet<&str> = reached.iter().flat_map(|location| &location.semantics).map(String::as_str).collect();
    let without_call: BTreeSet<_> = locations.iter().flat_map(|location| &location.semantics)
        .filter(|row| !reached_rows.contains(row.as_str()) && !absent.iter().any(|prefix| row.starts_with(prefix))).collect();
    assert!(without_call.is_empty() && without_location.is_empty(), "{context}\nrows no call reaches: {without_call:#?}\ncalls without a location: {without_location:#?}");
}

const B200: &str = "NVIDIA B200";
const B300: &str = "NVIDIA B300";
/// The rows of GLM-5.2's proposers.
const GLM52_DRAFTS: &[&str] = &["mtp_", "dflash2_"];

#[test]
fn glm52_all_to_all_calls_have_locations() {
    assert_covers("glm52", "glm52_vllm_dsa_moe", "NVIDIA H200", "glm52_fp8.json", GLM52_DRAFTS, json!({"fp8": true}));
}

#[test]
fn glm52_tensor_parallel_calls_have_locations() {
    for ep_size in [4, 8] {
        assert_covers("glm52", "glm52_vllm_nvfp4_dsa_moe", B200, "glm52_nvfp4.json", GLM52_DRAFTS, json!({"ep_size": ep_size, "nvl_num_gpu": ep_size}));
    }
}

#[test]
fn glm52_data_parallel_calls_have_locations() {
    for ep_size in [4, 8] {
        assert_covers("glm52", "glm52_vllm_nvfp4_dp_attn_dsa_moe", B200, "glm52_nvfp4.json", GLM52_DRAFTS, json!({"ep_size": ep_size, "nvl_num_gpu": ep_size}));
    }
}

/// The recurrent passes are absent at one draft token, and compute no index of their own when they share the first pass's.
#[test]
fn glm52_mtp_calls_have_locations() {
    let deployments: [(&str, u32, &[&str]); 4] = [
        ("full_index", 5, &["dflash2_"]),
        ("index_share", 5, &["dflash2_", "mtp_recurrent.index"]),
        ("full_index", 1, &["dflash2_", "mtp_recurrent."]),
        ("index_share", 1, &["dflash2_", "mtp_recurrent."]),
    ];
    for (mtp_mode, draft_tokens, absent) in deployments {
        assert_covers("glm52", "glm52_vllm_nvfp4_dsa_moe_speculative", B200, "glm52_nvfp4.json", absent, json!({"mtp_mode": mtp_mode, "draft_tokens": draft_tokens}));
    }
}

#[test]
fn glm52_pipeline_calls_have_locations() {
    for pp_size in [4, 8] {
        assert_covers("glm52", "glm52_vllm_nvfp4_pp_dsa_moe", B200, "glm52_nvfp4.json", GLM52_DRAFTS, json!({"pp_size": pp_size}));
    }
}

#[test]
fn glm53_dflash2_calls_have_locations() {
    for ep_size in [4, 8] {
        assert_covers("glm52", "glm53_vllm_nvfp4_dsa_moe_dflash2", B200, "glm52_nvfp4.json", &["mtp_"],
            json!({"ep_size": ep_size, "nvl_num_gpu": ep_size, "max_model_len": 8192, "draft_tokens": 7, "draft_sliding_window": 2048}));
    }
}

/// Covers both halves of the loop: a later cycle's rows are on calls the first one does not make.
#[test]
fn glm54_calls_have_locations() {
    for ep_size in [4, 8] {
        assert_covers("glm54", "glm54_vllm_nvfp4_dp_attn_ep_moe", B200, "glm54_nvfp4.json", &["dflash2_", "draft_tap."], json!({"ep_size": ep_size}));
        assert_covers("glm54", "glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2", B200, "glm54_nvfp4.json", &[], json!({"ep_size": ep_size}));
    }
}

fn assert_glm53_flash_tensor_parallel(precision: &str, model_config: &str, fp8: bool) {
    let tag = format!("glm53_flash_vllm_{precision}_kda_dsa_moe");
    for (tp_size, expert_parallel) in [(4, true), (8, true), (4, false), (8, false)] {
        assert_covers("glm53_flash", &tag, B200, model_config, &[], json!({"fp8": fp8, "tp_size": tp_size, "enable_expert_parallel": expert_parallel}));
    }
}

fn assert_glm53_flash_data_parallel(precision: &str, model_config: &str, fp8: bool) {
    let tag = format!("glm53_flash_vllm_{precision}_dp_attn_ep_moe");
    for ep_size in [4, 8] {
        assert_covers("glm53_flash", &tag, B200, model_config, &[], json!({"fp8": fp8, "ep_size": ep_size}));
    }
}

fn assert_glm53_flash_pipeline(precision: &str, model_config: &str, fp8: bool) {
    let tag = format!("glm53_flash_vllm_{precision}_pp_kda_dsa_moe");
    for pp_size in [4, 8] {
        assert_covers("glm53_flash", &tag, B200, model_config, &[], json!({"fp8": fp8, "pp_size": pp_size}));
    }
}

#[test]
fn glm53_flash_fp8_tensor_parallel_calls_have_locations() {
    assert_glm53_flash_tensor_parallel("fp8", "glm53_flash.json", true);
}

#[test]
fn glm53_flash_nvfp4_tensor_parallel_calls_have_locations() {
    assert_glm53_flash_tensor_parallel("nvfp4", "glm53_flash_nvfp4.json", false);
}

#[test]
fn glm53_flash_fp8_data_parallel_calls_have_locations() {
    assert_glm53_flash_data_parallel("fp8", "glm53_flash.json", true);
}

#[test]
fn glm53_flash_nvfp4_data_parallel_calls_have_locations() {
    assert_glm53_flash_data_parallel("nvfp4", "glm53_flash_nvfp4.json", false);
}

#[test]
fn glm53_flash_fp8_pipeline_calls_have_locations() {
    assert_glm53_flash_pipeline("fp8", "glm53_flash.json", true);
}

#[test]
fn glm53_flash_nvfp4_pipeline_calls_have_locations() {
    assert_glm53_flash_pipeline("nvfp4", "glm53_flash_nvfp4.json", false);
}

#[test]
fn hy41_flash_calls_have_locations() {
    for tp_size in [1, 2] {
        assert_covers("hy41_flash", "hy41_flash_sglang_nvfp4_dfly", B200, "hy41_flash_nvfp4.json", &[],
            json!({"fp8": false, "tp_size": tp_size, "draft_tokens": 7, "max_running_requests": 128, "chunked_prefill_size": 8192}));
    }
}

#[test]
fn inkling_calls_have_locations() {
    for (model_config, tp_size) in [("inkling_small_nvfp4.json", 4), ("inkling_nvfp4.json", 8)] {
        assert_covers("inkling", "inkling_vllm_nvfp4_rel_attn_moe", B200, model_config, &[], json!({"tp_size": tp_size}));
    }
}

#[test]
fn mimo_v2_calls_have_locations() {
    assert_covers("mimo_v2", "mimo_v2_vllm_fp8_swa_moe", B200, "mimo_v2_6_flash_rl.json", &[], json!({"fp8": true}));
}

fn assert_minimax_m4(map: &str, tag: &str, mut params: Value) {
    params["fp8"] = true.into();
    // The target alone has no draft rows.
    let absent: &[&str] = if params["draft_tokens"].as_u64().unwrap_or(0) == 0 { &["dspark_"] } else { &[] };
    assert_covers(map, &format!("minimax_m4_{tag}"), B300, "minimax_m4.json", absent, params);
}

#[test]
fn minimax_m4_tensor_parallel_calls_have_locations() {
    for (map, prologue) in [("minimax_m4", "fused"), ("minimax_m4_separate_prologue", "separate")] {
        assert_minimax_m4(map, "tp_attn_ep_moe_dspark", json!({"draft_tokens": 0, "attention_prologue": prologue}));
    }
}

#[test]
fn minimax_m4_tensor_parallel_dspark_calls_have_locations() {
    for (map, prologue) in [("minimax_m4", "fused"), ("minimax_m4_separate_prologue", "separate")] {
        assert_minimax_m4(map, "tp_attn_ep_moe_dspark", json!({"draft_tokens": 7, "attention_prologue": prologue}));
    }
}

#[test]
fn minimax_m4_data_parallel_calls_have_locations() {
    for draft_tokens in [7, 0] {
        assert_minimax_m4("minimax_m4", "dp_attn_ep_moe_dspark", json!({"draft_tokens": draft_tokens}));
    }
}

#[test]
fn minimax_m4_owner_calls_have_locations() {
    assert_minimax_m4("minimax_m4", "owner_attn_ep_moe_dspark", json!({"draft_tokens": 0}));
}

#[test]
fn minimax_m4_owner_dspark_calls_have_locations() {
    assert_minimax_m4("minimax_m4", "owner_attn_ep_moe_dspark", json!({"draft_tokens": 7}));
}

#[test]
fn minimax_m4_document_context_parallel_calls_have_locations() {
    assert_minimax_m4("minimax_m4_separate_prologue", "owner_attn_ep_moe_dspark",
        json!({"draft_tokens": 7, "attention_placement": "dcp", "attention_prologue": "separate"}));
}

#[test]
fn minimax_m4_context_parallel_prefill_tp1_calls_have_locations() {
    assert_minimax_m4("minimax_m4_cp_prefill", "cp_prefill_ep_moe", json!({"tp_size": 1}));
}

#[test]
fn minimax_m4_context_parallel_prefill_calls_have_locations() {
    assert_minimax_m4("minimax_m4_cp_prefill", "cp_prefill_ep_moe", json!({"tp_size": 4}));
}

#[test]
fn minimax_m4_pipeline_calls_have_locations() {
    assert_minimax_m4("minimax_m4", "pp", json!({}));
}

#[test]
fn qwen35_calls_have_locations() {
    // SM100 prices prefill and decode attention apart; SM90 runs them as one call.
    for gpu in [B200, "NVIDIA H100 80GB HBM3", "NVIDIA H200"] {
        assert_covers("qwen35", "qwen35_vllm_nvfp4_gdn_dense", gpu, "qwen3_8_27b_nvfp4.json", &[], json!({}));
    }
}

#[test]
fn qwen36_local_calls_have_locations() {
    assert_covers("qwen36_local", "qwen36_local", "NVIDIA H200", "qwen3_6_35b_a3b_fp8.json", &[], json!({"fp8": true}));
}

#[test]
fn glm52_sglang_calls_have_locations() {
    assert_covers("glm52_sglang", "glm52_sglang_nvfp4_tp_dsa_moe", B200, "glm52_nvfp4.json", &[], json!({"tp_size": 4, "max_model_len": 8192}));
}

#[test]
fn qwen3_vllm_moe_calls_have_locations() {
    assert_covers("qwen3_moe", "qwen3_vllm_moe_dp_attn_ep_ffn", B200, "qwen3_235b_fp8.json", &[], json!({"fp8": true, "attn_tp_size": 4, "ep_size": 4}));
}

#[test]
fn qwen4_exp_calls_have_locations() {
    for (draft_tokens, absent) in [(3, &[][..]), (1, &["mtp_recurrent."])] {
        assert_covers("qwen4_exp", "qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative", B200, "qwen3_8_flash_next_nvfp4.json", absent, json!({"draft_tokens": draft_tokens}));
    }
}

#[test]
fn llama3_calls_have_locations() {
    assert_covers("llama3", "llama3_dense", "NVIDIA H200", "llama3_8b.json", &[], json!({"fp8": false}));
    for tp_size in [2, 4] {
        assert_covers("llama3", "llama3_dense_tp", "NVIDIA H200", "llama3_8b.json", &[], json!({"fp8": false, "tp_size": tp_size}));
    }
}

#[test]
fn ergo_calls_have_locations() {
    assert_covers("ergo", "ergo_vllm_mxfp4_tp_attn_ep_moe_dspark", B200, "ergo_mxfp4.json", &[], json!({"routing": "uniform", "residual": "replicated"}));
    assert_covers("ergo", "ergo_vllm_mxfp4_tp_attn_ep_moe_dspark", B300, "ergo_mxfp4.json", &[],
        json!({"routing": "uniform", "residual": "replicated", "expert_exchange": "in_moe_kernel", "all_reduce": "sglang_communicator", "max_batch_tokens": 16384}));
    assert_covers("ergo", "ergo_vllm_mxfp4_tp_attn_ep_moe_dspark", B200, "ergo_mxfp4.json", &[], json!({"routing": "uniform"}));
}

/// On the vLLM engine: DeepInfer's kernels are other calls, which no map lists.
#[test]
fn deepseek_v41_calls_have_locations() {
    for (tag, absent, mut params) in [
        ("deepseek_v41_vllm", &["dspark_"][..], json!({})),
        ("deepseek_v41_vllm_serial_streams", &["dspark_"], json!({})),
        ("deepseek_v41_vllm_dp_attn_ep_moe", &["dspark_"], json!({})),
        ("deepseek_v41_vllm_pp", &["dspark_"], json!({"pp_size": 4})),
        ("deepseek_v41_vllm_dspark", &[], json!({})),
        ("deepseek_v41_vllm_dp_attn_ep_moe_dspark", &[], json!({})),
        ("deepseek_v41_vllm_dp_attn_ep_moe_dspark", &[], json!({"moe_backend": "deep_gemm_mega_moe"})),
    ] {
        params.as_object_mut().unwrap().extend([("fp8".into(), json!(true)), ("max_num_batched_tokens".into(), json!(2048)), ("max_num_seqs".into(), json!(64))]);
        assert_covers("deepseek_v41", tag, B200, "deepseek_v41_flash.json", absent, params);
    }
}

/// SGLang drafts as many tokens as it is asked for; its streams depend on neither the fabric nor the depth.
#[test]
fn deepseek_v41_sglang_calls_have_locations() {
    for (draft_tokens, fabric) in [(6, "pcie_p2p"), (5, "pcie")] {
        assert_covers("deepseek_v41_sglang", "deepseek_v41_sglang_dspark", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "deepseek_v41_flash.json", &[],
            json!({"fp8": true, "draft_tokens": draft_tokens, "fabric": fabric, "engram_placement": "host_shared", "draft_routing": "uniform", "max_running_requests": 16, "chunked_prefill_size": 2048}));
    }
}

/// The arch types no map is for. Their runs have no necessary-work comparison by location.
const WITHOUT_MAP: &[&str] = &[
    "deepseek_v4_vllm",
    "deepseek_v4_vllm_serial_streams",
    "ergo_vllm_mxfp4_pp",
    "ergo_vllm_mxfp4_tp_attn_ep_moe",
    "glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2",
    "glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2",
    "glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2",
    "kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark",
    "llama3_dp_attn_tp_ffn",
    "llama3_vllm_neuron_tp",
    "minimax_m4_official_dcp8",
    "minimax_m4_official_tp7_batch",
    "qwen3_moe_dp_attn_ep_ffn",
    "qwen3_moe_fp8_dp_attn_ep_ffn",
];

/// A new arch type gets a map, or is listed as having none.
#[test]
fn every_arch_type_has_a_map_or_is_listed() {
    let schema = crate::commands::list_params::list_params();
    let arch_types: BTreeSet<&str> = schema["providers"]["arch"]["iter_wise"].as_object().unwrap().keys().map(String::as_str).collect();
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/work/location_maps");
    let mapped: BTreeSet<String> = std::fs::read_dir(directory).unwrap()
        .flat_map(|file| serde_json::from_slice::<LocationMap>(&std::fs::read(file.unwrap().path()).unwrap()).unwrap().arch_types).collect();
    let without_map: Vec<&str> = arch_types.iter().copied().filter(|&arch_type| !mapped.contains(arch_type)).collect();
    assert_eq!(without_map, WITHOUT_MAP);
    let unknown: Vec<&String> = mapped.iter().filter(|arch_type| !arch_types.contains(arch_type.as_str())).collect();
    assert!(unknown.is_empty(), "maps for arch types that do not exist: {unknown:?}");
}
