//! The dtype each program declares for a weight, against the quantization config of its checkpoint (`model/config/*.json`): a module the
//! config leaves out must be bf16 or fp32, any other must have the config's format.
//!
//! Checkpoints whose config names no modules cannot be checked here: DeepSeek-V4 and V4.1, MiniMax-M4, Ergo.

use std::collections::BTreeSet;
use std::path::Path;

use serde_json::{json, Map, Value};

use super::dsl::{self, TensorInfo, TensorKind};
use crate::arch_selector::build::{build_iter_model, build_speculative_iter_model, builds_speculative_model};
use crate::arch_selector::config::IterArchSel;
use crate::timing::{DType, PerfApiBridge};

/// Parameters that are no linear layer: norms, tables, vectors, and the matrices the engine computes from kv_b_proj. They stay bf16 or fp32.
const NOT_LINEAR: [&str; 10] = ["norm", "embedding.weight", "hc_", "A_log", "dt_bias", "conv1d", "bias", "global_scale", "q_absorb", "v_up"];

/// Weights of a draft from another checkpoint.
const DRAFTS: [&str; 2] = ["dflash2.", "draft."];

/// The checkpoint modules behind one declared weight: `N` is the layer in both. Several modules are fused into one weight.
type Modules = (&'static str, &'static [&'static str]);

struct Checkpoint {
    config: &'static str,
    arch: Value,
    /// What stands before `layers.N` in the config's module names.
    prefix: &'static str,
    modules: &'static [Modules],
}

/// The declared weights of `arch`, with the dtype in the checkpoint.
fn declared(arch: &Value) -> Vec<(String, DType)> {
    let schema = crate::schema::list_params();
    let own = &schema["providers"]["arch"]["iter_wise"][arch["type"].as_str().unwrap()]["params"];
    let params = [&schema["arch_common"], own].into_iter().filter_map(Value::as_array).flatten();
    let mut selected: Map<String, Value> = params.filter_map(|param| Some((param["name"].as_str()?.to_string(), param.get("default")?.clone()))).collect();
    selected.extend(arch.as_object().unwrap().clone());
    let selector: IterArchSel = serde_json::from_value(Value::Object(selected)).unwrap();
    let bridge = PerfApiBridge::structure_only();
    let tensors = dsl::recorded_tensors(|| {
        if builds_speculative_model(&selector) {
            build_speculative_iter_model(&selector, "NVIDIA B200", "unified", &bridge).unwrap();
        } else {
            build_iter_model(&selector, "NVIDIA B200", "unified", &bridge).unwrap();
        }
    });
    let weight = |tensor: &TensorInfo| (tensor.kind == TensorKind::Parameter).then(|| (tensor.name.clone(), tensor.checkpoint_dtype.unwrap_or(tensor.dtype)));
    tensors.iter().filter_map(weight).filter(|(name, _)| !DRAFTS.iter().any(|draft| name.starts_with(draft))).collect()
}

/// `layers.12.moe.routed_rank3.down.weight` → `layers.N.moe.routed.down.weight` and 12; `experts.3` of a rank likewise → `experts`.
fn split_layer(name: &str) -> (String, Option<&str>) {
    let is_number = |part: &str| part.bytes().all(|byte| byte.is_ascii_digit());
    let (mut layer, mut parts) = (None, Vec::new());
    for part in name.split('.') {
        match parts.last() {
            Some(&"layers") if is_number(part) => {
                layer = Some(part);
                parts.push("N");
            }
            Some(&"experts") if is_number(part) => {}
            _ => parts.push(part.split_once("_rank").filter(|(_, rank)| is_number(rank)).map_or(part, |(stem, _)| stem)),
        }
    }
    (parts.join("."), layer)
}

/// The format the config gives a module; None: it stays as it is.
fn format_of(config: &Value, module: &str) -> Option<DType> {
    let listed = |quantization: &Value, key: &str| quantization[key].as_array().is_some_and(|entries| entries.iter().map(|entry| entry.as_str().unwrap()).any(|entry| match entry.strip_suffix('*') {
        Some(start) => module.starts_with(start),
        None => module == entry || module.strip_prefix(entry).is_some_and(|rest| rest.starts_with('.')),
    }));
    let quantization = match &config["hf_quant_config"]["quantization"] {
        Value::Null => &config["quantization_config"],
        modelopt => modelopt,
    };
    let left_out = ["modules_to_not_convert", "ignore", "ignored_layers", "exclude_modules"].iter().any(|key| listed(quantization, key));
    let by_name = |algorithm: &str| match algorithm {
        "FP8" | "FP8_PB_WO" | "fp8" => DType::Fp8E4m3,
        "MXFP8" => DType::Mxfp8E4m3,
        "NVFP4" => DType::Nvfp4E2m1,
        "mxfp4" => DType::Mxfp4E2m1,
        other => panic!("{other} is no known format"),
    };
    if let Some(layers) = quantization["quantized_layers"].as_object() {
        let layer = layers.iter().find(|(name, _)| module == *name || module.strip_prefix(name.as_str()).is_some_and(|rest| rest.starts_with('.')));
        return layer.map(|(_, format)| by_name(format["quant_algo"].as_str().unwrap()));
    }
    if left_out || (quantization["routed_experts_only"] == true && !module.contains(".mlp.experts")) {
        return None;
    }
    let experts = quantization["store_dtype"].as_str().filter(|_| module.contains(".mlp.experts"));
    Some(by_name(experts.or_else(|| quantization["quant_algo"].as_str()).or_else(|| quantization["quant_method"].as_str()).unwrap()))
}

/// The declared weights whose dtype is not the checkpoint's: (weight without its layer, declared).
fn mismatches(checkpoint: &Checkpoint) -> BTreeSet<(String, &'static str)> {
    let path = format!("model/config/{}", checkpoint.config);
    let config: Value = serde_json::from_slice(&std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(&path)).unwrap()).unwrap();
    let mut arch = checkpoint.arch.clone();
    arch["model_config"] = json!(path);
    let mut found = BTreeSet::new();
    let mut used = BTreeSet::new();
    for (weight, dtype) in declared(&arch) {
        let (name, layer) = split_layer(&weight);
        let stays = matches!(dtype, DType::Bf16 | DType::Fp32);
        let matches = match checkpoint.modules.iter().find(|(declared, _)| *declared == name) {
            Some((declared, modules)) => {
                used.insert(*declared);
                let formats: BTreeSet<Option<&str>> = modules.iter().map(|module| {
                    let module = if module.contains("layers.N") { format!("{}{}", checkpoint.prefix, module.replace('N', layer.unwrap())) } else { module.to_string() };
                    format_of(&config, &module).map(|format| format.as_str())
                }).collect();
                assert_eq!(formats.len(), 1, "{path}: the modules of {weight} have different formats: {formats:?}");
                formats.first().unwrap().map_or(stays, |format| format == dtype.as_str())
            }
            None => {
                assert!(NOT_LINEAR.iter().any(|part| name.contains(part)), "{path}: which modules is {name}?");
                stays
            }
        };
        if !matches {
            found.insert((name, dtype.as_str()));
        }
    }
    let unused: Vec<&str> = checkpoint.modules.iter().map(|(declared, _)| *declared).filter(|declared| !used.contains(declared)).collect();
    assert!(unused.is_empty(), "{path}: no such weights: {unused:?}");
    found
}

fn assert_matches(checkpoint: &Checkpoint) {
    assert_eq!(mismatches(checkpoint), BTreeSet::new(), "{}", checkpoint.config);
}

const GLM52: &[Modules] = &[
    ("layers.N.attention.fused_qkv_a.weight", &["layers.N.self_attn.q_a_proj", "layers.N.self_attn.kv_a_proj_with_mqa"]),
    ("layers.N.attention.q_b.weight", &["layers.N.self_attn.q_b_proj"]),
    ("layers.N.attention.o_proj.weight", &["layers.N.self_attn.o_proj"]),
    ("layers.N.attention.indexer.q_proj.weight", &["layers.N.self_attn.indexer.wq_b"]),
    // And weights_proj, which the checkpoint keeps in bf16 although its config does not list it.
    ("layers.N.attention.indexer.key_and_weights.weight", &["layers.N.self_attn.indexer.wk"]),
    ("layers.N.dense_ffn.gate_up.weight", &["layers.N.mlp.gate_proj", "layers.N.mlp.up_proj"]),
    ("layers.N.dense_ffn.down.weight", &["layers.N.mlp.down_proj"]),
    ("layers.N.moe.router.weight", &["layers.N.mlp.gate"]),
    ("layers.N.moe.shared_experts.gate_up.weight", &["layers.N.mlp.shared_experts.gate_proj", "layers.N.mlp.shared_experts.up_proj"]),
    ("layers.N.moe.shared_experts.down.weight", &["layers.N.mlp.shared_experts.down_proj"]),
    ("layers.N.moe.routed.gate_up.weight", &["layers.N.mlp.experts"]),
    ("layers.N.moe.routed.down.weight", &["layers.N.mlp.experts"]),
    ("layers.N.mtp.combine.weight", &["layers.N.eh_proj"]),
    ("lm_head.weight", &["lm_head"]),
];

#[test]
fn glm52_fp8() {
    assert_matches(&Checkpoint {
        config: "glm52_fp8.json", arch: json!({ "type": "glm52_vllm_dsa_moe", "fp8": true, "mtp_mode": "full_index" }), prefix: "model.", modules: GLM52,
    });
}

#[test]
fn glm52_nvfp4() {
    for arch in [json!({ "type": "glm52_vllm_nvfp4_dsa_moe", "max_model_len": 131072 }), json!({ "type": "glm52_sglang_nvfp4_tp_dsa_moe", "tp_size": 4, "max_model_len": 131072 })] {
        let modules: Vec<Modules> = GLM52.iter().copied().filter(|(name, _)| !name.contains(".mtp.")).collect();
        assert_matches(&Checkpoint { config: "glm52_nvfp4.json", arch, prefix: "model.", modules: modules.leak() });
    }
}

const GLM53_FLASH: &[Modules] = &[
    ("layers.N.kda.in_proj.weight", &["layers.N.self_attn.q_proj", "layers.N.self_attn.k_proj", "layers.N.self_attn.v_proj", "layers.N.self_attn.b_proj",
        "layers.N.self_attn.f_a_proj", "layers.N.self_attn.g_a_proj"]),
    ("layers.N.kda.f_b_proj.weight", &["layers.N.self_attn.f_b_proj"]),
    ("layers.N.kda.g_b_proj.weight", &["layers.N.self_attn.g_b_proj"]),
    ("layers.N.kda.o_proj.weight", &["layers.N.self_attn.o_proj"]),
    ("layers.N.dsa.fused_qkv_a.weight", &["layers.N.self_attn.q_a_proj", "layers.N.self_attn.kv_a_proj_with_mqa"]),
    ("layers.N.dsa.q_b_proj.weight", &["layers.N.self_attn.q_b_proj"]),
    ("layers.N.dsa.o_proj.weight", &["layers.N.self_attn.o_proj"]),
    ("layers.N.dsa.indexer.wq_b.weight", &["layers.N.self_attn.indexer.wq_b"]),
    ("layers.N.dsa.indexer.wk_weights.weight", &["layers.N.self_attn.indexer.wk", "layers.N.self_attn.indexer.weights_proj"]),
    ("layers.N.dsa.indexer.head_weights.weight", &["layers.N.self_attn.indexer.weights_proj"]),
    ("layers.N.dsa.indexer.kpool_gate_score.weight", &["layers.N.self_attn.indexer.index_kpool_compress_gate"]),
    ("layers.N.dense_ffn.gate_up.weight", &["layers.N.mlp.gate_proj", "layers.N.mlp.up_proj"]),
    ("layers.N.dense_ffn.down.weight", &["layers.N.mlp.down_proj"]),
    ("layers.N.moe.router.weight", &["layers.N.mlp.gate"]),
    ("layers.N.moe.shared_expert.gate_up.weight", &["layers.N.mlp.shared_experts.gate_proj", "layers.N.mlp.shared_experts.up_proj"]),
    ("layers.N.moe.shared_expert.down.weight", &["layers.N.mlp.shared_experts.down_proj"]),
    ("layers.N.moe.routed.gate_up.weight", &["layers.N.mlp.experts"]),
    ("layers.N.moe.routed.down.weight", &["layers.N.mlp.experts"]),
    ("lm_head.weight", &["lm_head"]),
];

#[test]
fn glm53_flash() {
    assert_matches(&Checkpoint {
        config: "glm53_flash.json", arch: json!({ "type": "glm53_flash_vllm_fp8_kda_dsa_moe", "fp8": true }), prefix: "model.", modules: GLM53_FLASH,
    });
    let nvfp4 = Checkpoint {
        config: "glm53_flash_nvfp4.json", arch: json!({ "type": "glm53_flash_vllm_nvfp4_kda_dsa_moe" }), prefix: "model.language_model.", modules: GLM53_FLASH,
    };
    // They run in bf16 either way; the program names the FP8 checkpoint's dtype for both checkpoints.
    let named_fp8 = ["fused_qkv_a", "q_b_proj", "o_proj"].map(|weight| (format!("layers.N.dsa.{weight}.weight"), "fp8_e4m3"));
    assert_eq!(mismatches(&nvfp4), BTreeSet::from(named_fp8));
}

#[test]
fn kimi_k31() {
    assert_matches(&Checkpoint {
        config: "kimi_k31_pro_nvfp4.json", arch: json!({ "type": "kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark" }), prefix: "language_model.model.",
        modules: &[
            ("layers.N.kda.in_proj.weight", &["layers.N.self_attn.q_proj", "layers.N.self_attn.k_proj", "layers.N.self_attn.v_proj", "layers.N.self_attn.b_proj",
                "layers.N.self_attn.f_a_proj", "layers.N.self_attn.g_proj"]),
            ("layers.N.kda.f_b.weight", &["layers.N.self_attn.f_b_proj"]),
            ("layers.N.kda.o_proj.weight", &["layers.N.self_attn.o_proj"]),
            ("layers.N.mla.fused_qkv_a.weight", &["layers.N.self_attn.q_a_proj", "layers.N.self_attn.kv_a_proj_with_mqa"]),
            ("layers.N.mla.q_b.weight", &["layers.N.self_attn.q_b_proj"]),
            ("layers.N.mla.g_proj.weight", &["layers.N.self_attn.g_proj"]),
            ("layers.N.mla.o_proj.weight", &["layers.N.self_attn.o_proj"]),
            ("layers.N.mla.index_wq.weight", &["layers.N.self_attn.indexer.wq_b"]),
            ("layers.N.mla.index_wk.weight", &["layers.N.self_attn.indexer.wk"]),
            ("layers.N.dense_ffn.gate_up.weight", &["layers.N.mlp.gate_proj", "layers.N.mlp.up_proj"]),
            ("layers.N.dense_ffn.down.weight", &["layers.N.mlp.down_proj"]),
            ("layers.N.moe.latent_down.weight", &["layers.N.mlp.routed_expert_down_proj"]),
            ("layers.N.moe.latent_up.weight", &["layers.N.mlp.routed_expert_up_proj"]),
            ("layers.N.moe.router.weight", &["layers.N.mlp.gate"]),
            ("layers.N.moe.shared_experts.gate_up.weight", &["layers.N.mlp.shared_experts.gate_proj", "layers.N.mlp.shared_experts.up_proj"]),
            ("layers.N.moe.shared_experts.down.weight", &["layers.N.mlp.shared_experts.down_proj"]),
            ("layers.N.moe.routed.gate_up.weight", &["layers.N.mlp.experts"]),
            ("layers.N.moe.routed.down.weight", &["layers.N.mlp.experts"]),
            ("lm_head.weight", &["lm_head"]),
        ],
    });
}

#[test]
fn inkling() {
    assert_matches(&Checkpoint {
        config: "inkling_nvfp4.json", arch: json!({ "type": "inkling_vllm_nvfp4_rel_attn_moe", "tp_size": 8 }), prefix: "model.llm.",
        modules: &[
            ("layers.N.attn.qkvr_proj.weight", &["layers.N.attn"]),
            ("layers.N.attn.o_proj.weight", &["layers.N.attn"]),
            ("layers.N.ffn.gate_up.weight", &["layers.N.mlp.w13_dn"]),
            ("layers.N.ffn.down.weight", &["layers.N.mlp.w2_md"]),
            ("layers.N.moe.router.weight", &["layers.N.mlp.gate"]),
            ("layers.N.moe.sinks.gate_up.weight", &["layers.N.mlp.shared_experts"]),
            ("layers.N.moe.sinks.down.weight", &["layers.N.mlp.shared_experts"]),
            ("layers.N.moe.routed.gate_up.weight", &["layers.N.mlp.experts"]),
            ("layers.N.moe.routed.down.weight", &["layers.N.mlp.experts"]),
            ("lm_head.weight", &["model.llm.unembed"]),
        ],
    });
}

/// The config lists neither the router, for which it says `moe_router_dtype: bfloat16`, nor lm_head, which vLLM never quantizes to fp8.
#[test]
fn mimo_v2() {
    let checkpoint = Checkpoint {
        config: "mimo_v2_6_flash_rl.json", arch: json!({ "type": "mimo_v2_vllm_fp8_swa_moe", "fp8": true }), prefix: "model.",
        modules: &[
            ("layers.N.attn.qkv_proj.weight", &["layers.N.self_attn.q_proj", "layers.N.self_attn.k_proj", "layers.N.self_attn.v_proj"]),
            ("layers.N.attn.o_proj.weight", &["layers.N.self_attn.o_proj"]),
            ("layers.N.ffn.gate_up.weight", &["layers.N.mlp.gate_proj", "layers.N.mlp.up_proj"]),
            ("layers.N.ffn.down.weight", &["layers.N.mlp.down_proj"]),
            ("layers.N.moe.router.weight", &["layers.N.mlp.gate"]),
            ("layers.N.moe.routed.gate_up.weight", &["layers.N.mlp.experts"]),
            ("layers.N.moe.routed.down.weight", &["layers.N.mlp.experts"]),
            ("lm_head.weight", &["lm_head"]),
        ],
    };
    assert_eq!(mismatches(&checkpoint), BTreeSet::from([("layers.N.moe.router.weight".to_string(), "bf16"), ("lm_head.weight".to_string(), "bf16")]));
}

/// The router and lm_head are declared fp8, and the checkpoint keeps both in bf16.
#[test]
fn qwen3_moe() {
    let checkpoint = Checkpoint {
        config: "qwen3_235b_fp8.json", arch: json!({ "type": "qwen3_moe_fp8_dp_attn_ep_ffn", "fp8": true }), prefix: "model.",
        modules: &[
            ("layers.N.attn_block.qkv_proj.weight", &["layers.N.self_attn.q_proj", "layers.N.self_attn.k_proj", "layers.N.self_attn.v_proj"]),
            ("layers.N.attn_block.o_proj.weight", &["layers.N.self_attn.o_proj"]),
            ("layers.N.router.weight", &["layers.N.mlp.gate"]),
            ("layers.N.experts.gate_up.weight", &["layers.N.mlp.experts"]),
            ("layers.N.experts.down.weight", &["layers.N.mlp.experts"]),
            ("lm_head.weight", &["lm_head"]),
        ],
    };
    assert_eq!(mismatches(&checkpoint), BTreeSet::from([("layers.N.router.weight".to_string(), "fp8_e4m3"), ("lm_head.weight".to_string(), "fp8_e4m3")]));
}

#[test]
fn qwen36() {
    assert_matches(&Checkpoint {
        config: "qwen3_6_35b_a3b_fp8.json", arch: json!({ "type": "qwen36_local", "fp8": true }), prefix: "model.language_model.",
        modules: &[
            ("layers.N.gdn.qkvz_proj.weight", &["layers.N.linear_attn.in_proj_qkv", "layers.N.linear_attn.in_proj_z"]),
            ("layers.N.gdn.ba_proj.weight", &["layers.N.linear_attn.in_proj_b", "layers.N.linear_attn.in_proj_a"]),
            ("layers.N.gdn.out_proj.weight", &["layers.N.linear_attn.out_proj"]),
            ("layers.N.gqa.qkv_gate_proj.weight", &["layers.N.self_attn.q_proj", "layers.N.self_attn.k_proj", "layers.N.self_attn.v_proj"]),
            ("layers.N.gqa.out_proj.weight", &["layers.N.self_attn.o_proj"]),
            ("layers.N.moe.router.weight", &["layers.N.mlp.gate"]),
            ("layers.N.moe.shared_gate.weight", &["layers.N.mlp.shared_expert_gate"]),
            ("layers.N.moe.shared.gate_up.weight", &["layers.N.mlp.shared_expert.gate_proj", "layers.N.mlp.shared_expert.up_proj"]),
            ("layers.N.moe.shared.down.weight", &["layers.N.mlp.shared_expert.down_proj"]),
            ("layers.N.moe.routed.gate_up.weight", &["layers.N.mlp.experts"]),
            ("layers.N.moe.routed.down.weight", &["layers.N.mlp.experts"]),
            ("lm_head.weight", &["lm_head"]),
        ],
    });
}

#[test]
fn qwen35() {
    assert_matches(&Checkpoint {
        config: "qwen3_8_27b_nvfp4.json", arch: json!({ "type": "qwen35_vllm_nvfp4_gdn_dense" }), prefix: "model.language_model.",
        modules: &[
            ("layers.N.gdn.qkvz_proj.weight", &["layers.N.linear_attn.in_proj_qkv", "layers.N.linear_attn.in_proj_z"]),
            ("layers.N.gdn.ba_proj.weight", &["layers.N.linear_attn.in_proj_b", "layers.N.linear_attn.in_proj_a"]),
            ("layers.N.gdn.out_proj.weight", &["layers.N.linear_attn.out_proj"]),
            ("layers.N.gqa.qkv_proj.weight", &["layers.N.self_attn.q_proj", "layers.N.self_attn.k_proj", "layers.N.self_attn.v_proj"]),
            ("layers.N.gqa.o_proj.weight", &["layers.N.self_attn.o_proj"]),
            ("layers.N.mlp.gate_up.weight", &["layers.N.mlp.gate_proj", "layers.N.mlp.up_proj"]),
            ("layers.N.mlp.down.weight", &["layers.N.mlp.down_proj"]),
            ("lm_head.weight", &["lm_head"]),
        ],
    });
}

#[test]
fn qwen4_exp() {
    assert_matches(&Checkpoint {
        config: "qwen3_8_flash_next_nvfp4.json", arch: json!({ "type": "qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative" }), prefix: "model.language_model.",
        modules: &[
            ("layers.N.attn_hc.down.weight", &["layers.N.attn_hyper_connection.input_mix_weight_down"]),
            ("layers.N.attn_hc.up.weight", &["layers.N.attn_hyper_connection.input_mix_weight_up"]),
            ("layers.N.mlp_hc.down.weight", &["layers.N.mlp_hyper_connection.input_mix_weight_down"]),
            ("layers.N.mlp_hc.up.weight", &["layers.N.mlp_hyper_connection.input_mix_weight_up"]),
            ("layers.N.gdn.qkvz_proj.weight", &["layers.N.linear_attn.in_proj_qkv", "layers.N.linear_attn.in_proj_z"]),
            ("layers.N.gdn.ba_proj.weight", &["layers.N.linear_attn.in_proj_b", "layers.N.linear_attn.in_proj_a"]),
            ("layers.N.gdn.out_proj.weight", &["layers.N.linear_attn.out_proj"]),
            ("layers.N.qsa.qkv_proj.weight", &["layers.N.self_attn.q_proj", "layers.N.self_attn.k_proj", "layers.N.self_attn.v_proj"]),
            ("layers.N.qsa.o_proj.weight", &["layers.N.self_attn.o_proj"]),
            ("layers.N.qsa.index_qk_proj.weight", &["layers.N.self_attn.indexer.index_qk_proj"]),
            ("layers.N.ple.table", &["layers.N.ple.ple_embedding.ngram_embedding"]),
            ("layers.N.ple.kv_proj.weight", &["layers.N.ple.key_proj", "layers.N.ple.value_proj"]),
            ("layers.N.moe.router.weight", &["layers.N.mlp.gate"]),
            ("layers.N.moe.shared.gate.weight", &["layers.N.mlp.shared_expert_gate"]),
            ("layers.N.moe.shared.gate_up.weight", &["layers.N.mlp.shared_expert.gate_proj", "layers.N.mlp.shared_expert.up_proj"]),
            ("layers.N.moe.shared.down.weight", &["layers.N.mlp.shared_expert.down_proj"]),
            ("layers.N.moe.experts.gate_up.weight", &["layers.N.mlp.experts"]),
            ("layers.N.moe.experts.down.weight", &["layers.N.mlp.experts"]),
            ("target.final_mixer.down.weight", &["model.language_model.hyper_connection_mixer.input_mix_weight_down"]),
            ("target.final_mixer.up.weight", &["model.language_model.hyper_connection_mixer.input_mix_weight_up"]),
            ("mtp.attn_hc.down.weight", &["mtp.layers.0.attn_hyper_connection.input_mix_weight_down"]),
            ("mtp.attn_hc.up.weight", &["mtp.layers.0.attn_hyper_connection.input_mix_weight_up"]),
            ("mtp.mlp_hc.down.weight", &["mtp.layers.0.mlp_hyper_connection.input_mix_weight_down"]),
            ("mtp.mlp_hc.up.weight", &["mtp.layers.0.mlp_hyper_connection.input_mix_weight_up"]),
            ("mtp.embedding_proj.weight", &["mtp.fc_embedding"]),
            ("mtp.streams_proj.weight", &["mtp.fc_hidden"]),
            ("mtp.final_mixer.down.weight", &["mtp.hyper_connection_mixer.input_mix_weight_down"]),
            ("mtp.final_mixer.up.weight", &["mtp.hyper_connection_mixer.input_mix_weight_up"]),
            ("mtp.qsa.qkv_proj.weight", &["mtp.layers.0.self_attn.q_proj", "mtp.layers.0.self_attn.k_proj", "mtp.layers.0.self_attn.v_proj"]),
            ("mtp.qsa.o_proj.weight", &["mtp.layers.0.self_attn.o_proj"]),
            ("mtp.qsa.index_qk_proj.weight", &["mtp.layers.0.self_attn.indexer.index_qk_proj"]),
            ("mtp.moe.router.weight", &["mtp.layers.0.mlp.gate"]),
            ("mtp.moe.shared.gate.weight", &["mtp.layers.0.mlp.shared_expert_gate"]),
            ("mtp.moe.shared.gate_up.weight", &["mtp.layers.0.mlp.shared_expert.gate_proj", "mtp.layers.0.mlp.shared_expert.up_proj"]),
            ("mtp.moe.shared.down.weight", &["mtp.layers.0.mlp.shared_expert.down_proj"]),
            ("mtp.moe.experts.gate_up.weight", &["mtp.layers.0.mlp.experts"]),
            ("mtp.moe.experts.down.weight", &["mtp.layers.0.mlp.experts"]),
            ("lm_head.weight", &["lm_head"]),
        ],
    });
}
