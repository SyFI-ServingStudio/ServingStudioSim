//! The necessary-work accounting reaches every call a DSL deployment launches: each call has a location in the deployment's
//! `model/work/location_maps` file, and each location with necessary work has a call.
//!
//! The analyzer joins the two when it reads a run (`analyzer/rust/src/optimality/call_locations.rs`): it takes the location that ends
//! in the call, translated by `model/work/call_names`, and also matches layers. These tests check the names, before anything runs.

use std::collections::BTreeMap;
use std::path::Path;

use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::arch_selector::build::builds_speculative_model;
use crate::arch_selector::config::IterArchSel;
use crate::timing::PerfApiBridge;
use crate::unison::deployment;

/// What the analyzer counts as communication (`is_communication_kind` in `optimality/prepare.rs`): no map lists it.
fn is_communication(kind: &str) -> bool {
    const KINDS: [&str; 20] = [
        "all_reduce", "all_reduce_fusion", "all_reduce_residual_rms_norm", "all_gather", "reduce_scatter", "all_to_all", "fixed_collective", "moe_alltoall", "moe_ep_all_gather",
        "moe_ep_quantized_all_gather", "row_all_gather", "row_scatter_gather", "kda_cp_state_exchange", "moe_ep_reduce_scatter", "broadcast", "gather", "scatter", "send", "recv",
        "sparse_mla_shard_q",
    ];
    KINDS.contains(&kind) || ["p2p", "nccl", "comm"].iter().any(|prefix| kind.starts_with(prefix))
}

#[derive(Deserialize)]
struct LocationMap {
    arch_types: Vec<String>,
    locations: Vec<LocationRow>,
}

#[derive(Deserialize)]
struct LocationRow {
    location: String,
    semantics: Vec<Value>,
}

/// How a model family's program spells the calls of its location maps.
#[derive(Deserialize)]
struct CallNames {
    arch_types: Vec<String>,
    calls: BTreeMap<String, Endings>,
}

/// The end of a location's name, or the ends of several: maps of one family may name a call differently.
#[derive(Deserialize)]
#[serde(untagged)]
enum Endings {
    One(String),
    Several(Vec<String>),
}

fn read<Content: DeserializeOwned>(path: &Path) -> Content {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn work_directory(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("model/work").join(name)
}

/// Empty for an arch type no file lists: its calls are spelled as in the map.
fn call_names(tag: &str) -> BTreeMap<String, Vec<String>> {
    let files = std::fs::read_dir(work_directory("call_names")).unwrap().map(|entry| read::<CallNames>(&entry.unwrap().path()));
    let families: Vec<_> = files.filter(|names| names.arch_types.iter().any(|name| name == tag)).collect();
    assert!(families.len() <= 1, "{tag}: several model/work/call_names files list it");
    families.into_iter().flat_map(|names| names.calls)
        .map(|(call, endings)| (call, match endings {
            Endings::One(ending) => vec![ending],
            Endings::Several(endings) => endings,
        }))
        .collect()
}

/// The selector a run parses: every param left out at its schema default.
fn selector(tag: &str, model_config: &str, params: &Value) -> IterArchSel {
    let schema = crate::schema::list_params();
    let own = &schema["providers"]["arch"]["iter_wise"][tag]["params"];
    let mut arch: Map<String, Value> = schema["arch_common"].as_array().unwrap().iter().chain(own.as_array().unwrap())
        .filter_map(|param| Some((param["name"].as_str()?.to_string(), param.get("default")?.clone()))).collect();
    let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config").join(model_config);
    arch.extend([("type".into(), tag.into()), ("unison".into(), true.into()), ("model_config".into(), config.to_str().unwrap().into())]);
    arch.extend(params.as_object().unwrap().clone());
    serde_json::from_value(Value::Object(arch)).unwrap_or_else(|error| panic!("{tag} {params}: {error}"))
}

/// The deployment's calls and the locations of `map` cover each other.
fn assert_covers(map: &str, tag: &str, gpu: &str, model_config: &str, params: Value) {
    let context = format!("{map}: {tag} {params}");
    let LocationMap { arch_types, locations } = read(&work_directory("location_maps").join(format!("{map}.json")));
    assert!(arch_types.iter().any(|name| name == tag), "{context}: the map is not for this arch type");
    let (selector, bridge) = (selector(tag, model_config, &params), PerfApiBridge::structure_only());
    let manifest = if builds_speculative_model(&selector) {
        deployment::speculative(&selector, gpu, "unified", &bridge).unwrap_or_else(|error| panic!("{context}: {error:#}")).cost_log_manifest()
    } else {
        deployment::iterwise(&selector, None, gpu, "unified", &bridge).unwrap_or_else(|error| panic!("{context}: {error:#}")).cost_log_manifest()
    };
    assert_eq!(manifest.slots.len(), manifest.slot_origins.len(), "{context}");

    let names = call_names(tag);
    // Each call as the slot spells it (`<call>[.<leaf>]`), and the ends its locations' names may have.
    let calls: BTreeMap<&str, Vec<&str>> = manifest.slots.iter().zip(&manifest.slot_origins)
        .filter(|(slot, _)| !is_communication(&slot.kind))
        .map(|(slot, origin)| {
            let start = slot.name.find(&format!(".{}", origin.call)).unwrap_or_else(|| panic!("{context}: slot {} is not named by its call", slot.name));
            let call = &slot.name[start + 1..];
            (call, names.get(call).map_or_else(|| vec![call], |endings| endings.iter().map(String::as_str).collect()))
        })
        .collect();
    let ends_in = |location: &str, call: &str| location.strip_suffix(call).is_some_and(|group| group.is_empty() || group.ends_with('.'));
    // A location that ends in several calls belongs to the longest (`draft.lm_head` is not the target's `lm_head`).
    let owner_of = |location: &str| calls.values().flatten().copied().filter(|end| ends_in(location, end)).max_by_key(|end| end.len());
    let owners: Vec<(&LocationRow, Option<&str>)> = locations.iter().map(|row| (row, owner_of(&row.location))).collect();
    let without_call: Vec<_> = owners.iter().filter(|(row, owner)| owner.is_none() && !row.semantics.is_empty()).map(|(row, _)| &row.location).collect();
    let without_location: Vec<_> = calls.iter().filter(|(_, ends)| !owners.iter().any(|(_, owner)| owner.is_some_and(|owner| ends.contains(&owner)))).map(|(call, _)| call).collect();
    assert!(without_call.is_empty() && without_location.is_empty(), "{context}\nlocations no call reaches: {without_call:#?}\ncalls without a location: {without_location:#?}");
}

const B200: &str = "NVIDIA B200";
const B300: &str = "NVIDIA B300";

#[test]
fn glm52_all_to_all_calls_have_locations() {
    assert_covers("glm52_vllm_dsa_moe_unified", "glm52_vllm_dsa_moe", "NVIDIA H200", "glm52_fp8.json", json!({"fp8": true}));
}

#[test]
fn glm52_tensor_parallel_calls_have_locations() {
    for ep_size in [4, 8] {
        assert_covers("glm52_vllm_nvfp4_dsa_moe_unified", "glm52_vllm_nvfp4_dsa_moe", B200, "glm52_nvfp4.json", json!({"ep_size": ep_size, "nvl_num_gpu": ep_size}));
    }
}

#[test]
fn glm52_data_parallel_calls_have_locations() {
    for ep_size in [4, 8] {
        assert_covers("glm52_vllm_nvfp4_dp_attn_dsa_moe_unified", "glm52_vllm_nvfp4_dp_attn_dsa_moe", B200, "glm52_nvfp4.json", json!({"ep_size": ep_size, "nvl_num_gpu": ep_size}));
    }
}

/// The recurrent passes are absent at one draft token, and compute no index of their own when they share the first pass's.
#[test]
fn glm52_mtp_calls_have_locations() {
    for (map, mtp_mode, draft_tokens) in [("full_index", "full_index", 5), ("index_share", "index_share", 5), ("single_draft", "full_index", 1), ("single_draft", "index_share", 1)] {
        assert_covers(&format!("glm52_speculative_{map}"), "glm52_vllm_nvfp4_dsa_moe_speculative", B200, "glm52_nvfp4.json", json!({"mtp_mode": mtp_mode, "draft_tokens": draft_tokens}));
    }
}

#[test]
fn glm52_pipeline_calls_have_locations() {
    for pp_size in [4, 8] {
        assert_covers("glm52_vllm_nvfp4_pp_dsa_moe_pp", "glm52_vllm_nvfp4_pp_dsa_moe", B200, "glm52_nvfp4.json", json!({"pp_size": pp_size}));
    }
}

#[test]
fn glm53_dflash2_calls_have_locations() {
    for ep_size in [4, 8] {
        assert_covers("glm53_vllm_nvfp4_dsa_moe_dflash2", "glm53_vllm_nvfp4_dsa_moe_dflash2", B200, "glm52_nvfp4.json",
            json!({"ep_size": ep_size, "nvl_num_gpu": ep_size, "max_model_len": 8192, "draft_tokens": 7, "draft_sliding_window": 2048}));
    }
}

/// Each routed rank is a location of its own, so EP4 and EP8 have their own maps; without expert parallelism one map serves both.
fn assert_glm53_flash_tensor_parallel(precision: &str, model_config: &str, fp8: bool) {
    let tag = format!("glm53_flash_vllm_{precision}_kda_dsa_moe");
    for (suffix, tp_size, expert_parallel) in [("", 4, true), ("_ep8", 8, true), ("_moe_tp", 4, false), ("_moe_tp", 8, false)] {
        assert_covers(&format!("{tag}_unified{suffix}"), &tag, B200, model_config, json!({"fp8": fp8, "tp_size": tp_size, "enable_expert_parallel": expert_parallel}));
    }
}

fn assert_glm53_flash_data_parallel(precision: &str, model_config: &str, fp8: bool) {
    let tag = format!("glm53_flash_vllm_{precision}_dp_attn_ep_moe");
    for ep_size in [4, 8] {
        assert_covers(&format!("{tag}_ep{ep_size}"), &tag, B200, model_config, json!({"fp8": fp8, "ep_size": ep_size}));
    }
}

fn assert_glm53_flash_pipeline(precision: &str, model_config: &str, fp8: bool) {
    let tag = format!("glm53_flash_vllm_{precision}_pp_kda_dsa_moe");
    for pp_size in [4, 8] {
        assert_covers(&format!("{tag}_pp"), &tag, B200, model_config, json!({"fp8": fp8, "pp_size": pp_size}));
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
fn inkling_calls_have_locations() {
    for (map, model_config, tp_size) in [("tp4_ep4", "inkling_small_nvfp4.json", 4), ("tp8_ep8", "inkling_nvfp4.json", 8)] {
        assert_covers(&format!("inkling_vllm_nvfp4_{map}_unified"), "inkling_vllm_nvfp4_rel_attn_moe", B200, model_config, json!({"tp_size": tp_size}));
    }
}

#[test]
fn mimo_v2_calls_have_locations() {
    assert_covers("mimo_v2_vllm_fp8_swa_moe_tp4_ep4_unified", "mimo_v2_vllm_fp8_swa_moe", B200, "mimo_v2_6_flash_rl.json", json!({"fp8": true}));
}

fn assert_minimax_m4(map: &str, tag: &str, mut params: Value) {
    params["fp8"] = true.into();
    assert_covers(&format!("minimax_m4_{map}"), &format!("minimax_m4_{tag}"), B300, "minimax_m4.json", params);
}

#[test]
#[ignore = "model/work names neither the calls inside in_projection, out_projection, mlp_in_projection and mlp_out_projection nor batch_sharded_all_to_all and batch_sharded_gather"]
fn minimax_m4_tensor_parallel_calls_have_locations() {
    assert_minimax_m4("tp_attn_ep_moe_target", "tp_attn_ep_moe_dspark", json!({"draft_tokens": 0}));
}

#[test]
#[ignore = "model/work names neither the calls inside in_projection, out_projection, mlp_in_projection and mlp_out_projection nor batch_sharded_all_to_all and batch_sharded_gather"]
fn minimax_m4_tensor_parallel_dspark_calls_have_locations() {
    assert_minimax_m4("tp_attn_ep_moe_dspark", "tp_attn_ep_moe_dspark", json!({"draft_tokens": 7}));
}

#[test]
fn minimax_m4_data_parallel_calls_have_locations() {
    for (map, draft_tokens) in [("dspark", 7), ("target", 0)] {
        assert_minimax_m4(&format!("dp_attn_ep_moe_{map}"), "dp_attn_ep_moe_dspark", json!({"draft_tokens": draft_tokens}));
    }
}

#[test]
fn minimax_m4_owner_calls_have_locations() {
    assert_minimax_m4("owner_attn_ep_moe_target", "owner_attn_ep_moe_dspark", json!({"draft_tokens": 0}));
}

#[test]
fn minimax_m4_owner_dspark_calls_have_locations() {
    assert_minimax_m4("owner_attn_ep_moe_dspark", "owner_attn_ep_moe_dspark", json!({"draft_tokens": 7}));
}

#[test]
fn minimax_m4_document_context_parallel_calls_have_locations() {
    assert_minimax_m4("owner_attn_ep_moe_dcp_dspark", "owner_attn_ep_moe_dspark",
        json!({"draft_tokens": 7, "attention_placement": "dcp", "attention_prologue": "separate", "dcp_exchange_sync_us": 20.34}));
}

#[test]
fn minimax_m4_context_parallel_prefill_tp1_calls_have_locations() {
    assert_minimax_m4("cp_prefill_ep_moe_tp1", "cp_prefill_ep_moe", json!({"tp_size": 1}));
}

#[test]
fn minimax_m4_context_parallel_prefill_calls_have_locations() {
    assert_minimax_m4("cp_prefill_ep_moe", "cp_prefill_ep_moe", json!({"tp_size": 4}));
}

#[test]
fn minimax_m4_pipeline_calls_have_locations() {
    assert_minimax_m4("pp", "pp", json!({}));
}

#[test]
fn qwen35_calls_have_locations() {
    assert_covers("qwen35_vllm_nvfp4_gdn_dense_unified", "qwen35_vllm_nvfp4_gdn_dense", B200, "qwen3_8_27b_nvfp4.json", json!({}));
}

#[test]
fn qwen36_local_calls_have_locations() {
    assert_covers("qwen36_local_unified", "qwen36_local", "NVIDIA H200", "qwen3_6_35b_a3b_fp8.json", json!({"fp8": true}));
}

#[test]
fn glm52_sglang_calls_have_locations() {
    assert_covers("glm52_sglang_nvfp4_tp_dsa_moe_unified", "glm52_sglang_nvfp4_tp_dsa_moe", B200, "glm52_nvfp4.json", json!({"tp_size": 4, "max_model_len": 8192}));
}

#[test]
fn qwen3_vllm_moe_calls_have_locations() {
    assert_covers("qwen3_vllm_moe_dp_attn_ep_ffn", "qwen3_vllm_moe_dp_attn_ep_ffn", B200, "qwen3_235b_fp8.json", json!({"fp8": true, "attn_tp_size": 4, "ep_size": 4}));
}

#[test]
fn qwen4_exp_calls_have_locations() {
    for (map, draft_tokens) in [("", 3), ("_single_draft", 1)] {
        assert_covers(&format!("qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative{map}_unified"), "qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative", B200,
            "qwen3_8_flash_next_nvfp4.json", json!({"draft_tokens": draft_tokens}));
    }
}
