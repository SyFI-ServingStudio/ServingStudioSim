//! Cross-check: the weight bytes a wired arch's cost tree reads in one decode
//! step against its [`WeightLayout`]'s per-step reads.
#![cfg(test)]

use crate::arch::build::build_iter_model;
use crate::arch::config::IterArchSel;
use crate::arch::contract::{ArchGroupInput, UnifiedArchInput};
use crate::arch::weight_layout::WeightFormat;
use crate::timing::bridge::PerfApiBridge;
use crate::timing::cache::interp::CoverageFlags;
use serde_json::{json, Value};

fn decode_step(groups: u32, requests: u32, kv_len: u32) -> UnifiedArchInput {
    UnifiedArchInput {
        groups: (0..groups)
            .map(|_| ArchGroupInput {
                batch_tokens: requests,
                prefill_tokens: 0,
                decode_tokens: requests,
                prefill_chunk_pairs: Vec::new(),
                decode_kv_lens: vec![kv_len; requests as usize],
                total_kv_len: kv_len * requests,
            })
            .collect(),
        tokens_per_source_rank: Vec::new(),
        back_pass: None,
    }
}

/// `block` with every param it leaves out at its schema default, as
/// `cost-trees` builds it.
fn selector(block: serde_json::Value) -> IterArchSel {
    let schema = crate::schema::list_params();
    let tag = block["type"].as_str().unwrap();
    let mut arch = serde_json::Map::new();
    let common = schema["arch_common"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let own = schema["providers"]["arch"]["iter_wise"][tag]["params"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    for param in common.iter().chain(&own) {
        if let Some(default) = param.get("default") {
            arch.insert(param["name"].as_str().unwrap().into(), default.clone());
        }
    }
    arch.extend(block.as_object().unwrap().clone());
    serde_json::from_value(serde_json::Value::Object(arch)).unwrap()
}

fn number(config: &Value, key: &str) -> Option<u64> {
    let field = config.get(key)?;
    field.get("value").unwrap_or(field).as_u64()
}

/// A leaf's weight format from its dtype field.
fn format(name: &str) -> WeightFormat {
    match name {
        "bf16" | "bfloat16" => WeightFormat::Bf16,
        "fp16" => WeightFormat::Fp16,
        "fp32" => WeightFormat::Fp32,
        "nvfp4" | "nvfp4_e2m1" => WeightFormat::Nvfp4,
        "mxfp4" | "mxfp4_e2m1" => WeightFormat::Mxfp4,
        n if n.starts_with("fp8") => WeightFormat::Fp8Block128,
        other => panic!("no weight format for leaf dtype {other:?}"),
    }
}

/// The weight (B operand) bytes one leaf reads, from its kernel config: `n ×
/// k` at the config's dtype (times `num_batches`) for a GEMM, the rank's
/// local experts' gate/up and down for a grouped GEMM or fused MoE. Leaves
/// that take no learned matrix give 0.
fn leaf_weight_bytes(kind: &str, config: &Value) -> u64 {
    let dtype = |keys: &[&str]| {
        keys.iter()
            .find_map(|k| config.get(*k).and_then(Value::as_str))
            .map(format)
    };
    if let (Some(n), Some(k)) = (number(config, "n"), number(config, "k")) {
        if !kind.contains("gemm") {
            return 0;
        }
        let f = dtype(&["dtype", "weight_dtype", "input_dtype"]).unwrap_or(WeightFormat::Bf16);
        let matrices = match config.get("local_ppm").and_then(Value::as_array) {
            Some(local) => local.len() as u64,
            None => number(config, "num_batches").unwrap_or(1),
        };
        return matrices * f.bytes(n, k);
    }
    if let (Some(h), Some(i), Some(e)) = (
        number(config, "hidden_size"),
        number(config, "intermediate_size"),
        number(config, "num_local_experts"),
    ) {
        let f = dtype(&["weight_format", "weight_dtype", "dtype"]).unwrap();
        return e * (f.bytes(2 * i, h) + f.bytes(h, i));
    }
    0
}

fn any_positive(value: &Value) -> bool {
    match value {
        Value::Number(n) => n.as_f64().is_some_and(|x| x > 0.0),
        Value::Array(a) => a.iter().any(any_positive),
        Value::Object(o) => o.values().any(any_positive),
        _ => false,
    }
}

/// Weight bytes the cost tree reads in one evaluated step on one GPU: the
/// leaves that ran (an input with a positive row count), folded as the tree
/// folds time but over bytes: `Scale{n}` multiplies, `Max` (over ranks) takes
/// one rank, `Sum` and `Parallel` add.
fn tree_weight_bytes(manifest: &Value, live: &[bool]) -> (f64, Vec<(String, f64)>) {
    let nodes = manifest["nodes"].as_array().unwrap();
    let slots = manifest["slots"].as_array().unwrap();
    let mut by_leaf = std::collections::BTreeMap::<String, f64>::new();
    fn walk(
        i: usize,
        mult: f64,
        nodes: &[Value],
        slots: &[Value],
        live: &[bool],
        by_leaf: &mut std::collections::BTreeMap<String, f64>,
    ) -> f64 {
        let (kind, body) = nodes[i].as_object().unwrap().iter().next().unwrap();
        if kind == "Leaf" {
            let slot = body.as_u64().unwrap() as usize;
            let bytes = if live[slot] {
                leaf_weight_bytes(
                    slots[slot]["kind"].as_str().unwrap(),
                    &slots[slot]["kernel_config"],
                ) as f64
            } else {
                0.0
            };
            if bytes > 0.0 && mult > 0.0 {
                *by_leaf
                    .entry(slots[slot]["name"].as_str().unwrap().to_string())
                    .or_default() += bytes * mult;
            }
            return bytes;
        }
        let range = &body["children"];
        let children =
            range["start"].as_u64().unwrap() as usize..range["end"].as_u64().unwrap() as usize;
        match kind.as_str() {
            "Scale" => {
                let n = body["n"].as_f64().unwrap();
                children
                    .map(|c| n * walk(c, mult * n, nodes, slots, live, by_leaf))
                    .sum()
            }
            "Max" => {
                let values: Vec<f64> = children
                    .clone()
                    .map(|c| walk(c, 0.0, nodes, slots, live, by_leaf))
                    .collect();
                let (best, max) = values
                    .iter()
                    .enumerate()
                    .fold(
                        (None, 0.0),
                        |(b, m), (j, &v)| if v > m { (Some(j), v) } else { (b, m) },
                    );
                if let Some(j) = best {
                    walk(children.start + j, mult, nodes, slots, live, by_leaf);
                }
                max
            }
            _ => children
                .map(|c| walk(c, mult, nodes, slots, live, by_leaf))
                .sum(),
        }
    }
    let total = walk(0, 1.0, nodes, slots, live, &mut by_leaf);
    (total, by_leaf.into_iter().collect())
}

/// The layout's per-GPU weight reads in one decode step whose experts see
/// `expert_tokens` tokens: `decode_reads` without the embedding lookup (the
/// tree gathers its rows in an elementwise leaf with no weight operand).
fn layout_step_bytes(report: &Value, expert_tokens: u32) -> f64 {
    let reads = &report["models"][0]["decode_reads"];
    let banks: f64 = reads["expert_banks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| {
            let p = b["top_k"].as_f64().unwrap() / b["experts"].as_f64().unwrap();
            b["layers"].as_f64().unwrap()
                * b["experts_per_gpu"].as_f64().unwrap()
                * b["bytes_per_expert_per_gpu"].as_f64().unwrap()
                * (1.0 - (1.0 - p).powi(expert_tokens as i32))
        })
        .sum();
    reads["dense_bytes_per_gpu"].as_f64().unwrap() + banks
}

/// Build `block` structure only, run one decode step of `tokens` requests
/// split over its attention DP groups, and compare the two sides. Returns (tree, layout).
fn check(block: Value, gpu: &str, tokens: u32) -> (f64, f64) {
    let label = block.to_string();
    let bridge = PerfApiBridge::structure_only();
    let model = build_iter_model(&selector(block), gpu, "unified", &bridge).unwrap();
    // One group per attention DP group, `tokens` decode rows between them.
    let groups = u32::from(model.num_attn_dp_groups().max(1));
    let requests = tokens.div_ceil(groups);
    let mut batch = decode_step(groups, requests, 1024);
    if model.check_input(&batch).is_err() {
        // An EP arch takes each source rank's token count.
        batch.tokens_per_source_rank = vec![requests; groups as usize];
    }
    model.check_input(&batch).unwrap();
    let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
    model.eval_iter_with_inputs(&batch, &mut slots, &mut scratch, &mut inputs);
    // A leaf ran when it got rows and was evaluated: a copy an arch fills
    // with zeros this step (`push(LeafMetrics::ZERO, ..)`, e.g. the serial
    // or concurrent copy of a shared expert) keeps its input but has no
    // coverage, while an evaluated leaf on the structure-only bridge is a
    // flagged miss.
    let live: Vec<bool> = inputs
        .iter()
        .zip(&slots)
        .map(|(input, metrics)| {
            any_positive(&serde_json::to_value(input).unwrap())
                && metrics.coverage != CoverageFlags::EMPTY
        })
        .collect();
    let manifest = serde_json::to_value(model.cost_log_manifest()).unwrap();
    let (tree, by_leaf) = tree_weight_bytes(&manifest, &live);
    let layout = model
        .weight_layout()
        .expect("a wired arch declares its weights");
    let report = serde_json::to_value(layout.report()).unwrap();
    let expert_tokens = batch.groups.len() as u32 * requests;
    // Enough tokens that every resident expert is picked (the fused-MoE
    // leaves read the rank's whole bank; the layout's expected-hit factor is
    // then 1 to well under the tolerance).
    let all_hit = layout_step_bytes(&report, u32::MAX / 2);
    let expected = layout_step_bytes(&report, expert_tokens);
    assert!(
        (all_hit - expected) / all_hit < 1e-4,
        "{label}: raise the batch"
    );
    let diff = (tree - expected) / expected;
    println!(
        "{label}\n  groups {} x {requests} decode rows: tree {:.4} GB, layout {:.4} GB, {:+.3}%",
        batch.groups.len(),
        tree / 1e9,
        expected / 1e9,
        diff * 100.0
    );
    if diff.abs() > 0.01 {
        for (leaf, bytes) in by_leaf {
            println!("    {leaf}: {:.4} GB", bytes / 1e9);
        }
    }
    (tree, expected)
}

fn assert_within_one_percent(block: Value, gpu: &str, tokens: u32) {
    let (tree, layout) = check(block, gpu, tokens);
    assert!(
        ((tree - layout) / layout).abs() <= 0.01,
        "cost tree reads {tree} weight bytes per GPU per decode step, the layout {layout}"
    );
}

#[test]
fn llama3_dense_archs_read_their_layout() {
    let llama = "model/config/llama3_8b.json";
    assert_within_one_percent(
        json!({"type": "llama3_dense", "model_config": llama}),
        "NVIDIA H200",
        16,
    );
    assert_within_one_percent(
        json!({"type": "llama3_dense_tp", "model_config": llama, "tp_size": 2}),
        "NVIDIA H200",
        16,
    );
    assert_within_one_percent(
        json!({"type": "llama3_dp_attn_tp_ffn", "model_config": llama}),
        "NVIDIA H200",
        16,
    );
}

#[test]
fn qwen3_moe_archs_read_their_layout() {
    assert_within_one_percent(
        json!({"type": "qwen3_moe_dp_attn_ep_ffn", "model_config": "model/config/qwen3_235b.json"}),
        "NVIDIA H200",
        512,
    );
    assert_within_one_percent(
        json!({"type": "qwen3_moe_fp8_dp_attn_ep_ffn", "model_config": "model/config/qwen3_235b_fp8.json",
               "fp8": true}),
        "NVIDIA H200",
        512,
    );
    assert_within_one_percent(
        json!({"type": "qwen3_vllm_moe_dp_attn_ep_ffn", "model_config": "model/config/qwen3_235b_fp8.json",
               "fp8": true, "attn_tp_size": 4, "ep_size": 4}),
        "NVIDIA B200",
        512,
    );
}

#[test]
fn glm53_flash_archs_read_their_layout() {
    let fp8 = "model/config/glm53_flash.json";
    let nvfp4 = "model/config/glm53_flash_nvfp4.json";
    for block in [
        json!({"type": "glm53_flash_vllm_fp8_kda_dsa_moe", "model_config": fp8, "fp8": true,
               "tp_size": 4, "enable_expert_parallel": true}),
        json!({"type": "glm53_flash_vllm_fp8_kda_dsa_moe", "model_config": fp8, "fp8": true,
               "tp_size": 4, "enable_expert_parallel": false}),
        json!({"type": "glm53_flash_vllm_nvfp4_kda_dsa_moe", "model_config": nvfp4, "tp_size": 4}),
        json!({"type": "glm53_flash_vllm_fp8_pp_kda_dsa_moe", "model_config": fp8, "fp8": true,
               "pp_size": 4}),
        json!({"type": "glm53_flash_vllm_fp8_dp_attn_ep_moe", "model_config": fp8, "fp8": true,
               "ep_size": 8}),
        json!({"type": "glm53_flash_vllm_nvfp4_dp_attn_ep_moe", "model_config": nvfp4,
               "ep_size": 8}),
    ] {
        assert_within_one_percent(block, "NVIDIA B200", 512);
    }
}
