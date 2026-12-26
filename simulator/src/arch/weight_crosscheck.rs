//! Cross-check: the weight bytes a wired arch's cost tree reads in one decode
//! step against its [`WeightLayout`]'s per-step reads.
#![cfg(test)]

use crate::arch::build::{
    build_iter_model, build_speculative_iter_model, builds_speculative_model,
};
use crate::arch::config::IterArchSel;
use crate::arch::contract::{
    ArchGroupInput, SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput,
    UnifiedArchInput,
};
use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoDsparkCfg;
use crate::arch::weight_layout::WeightFormat;
use crate::timing::bridge::PerfApiBridge;
use crate::timing::cache::interp::CoverageFlags;
use crate::timing::{LeafMetrics, SlotInput};
use serde_json::{json, Value};
use std::path::Path;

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

/// One uncached prefill chunk of `rows` tokens per group.
fn prefill_step(groups: u32, rows: u32) -> UnifiedArchInput {
    UnifiedArchInput {
        groups: (0..groups)
            .map(|_| ArchGroupInput {
                batch_tokens: rows,
                prefill_tokens: rows,
                prefill_chunk_pairs: vec![(0, rows)],
                ..Default::default()
            })
            .collect(),
        ..Default::default()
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
        "mxfp8" | "mxfp8_e4m3" => WeightFormat::Mxfp8,
        n if n.starts_with("fp8") => WeightFormat::Fp8Block128,
        other => panic!("no weight format for leaf dtype {other:?}"),
    }
}

/// The weight (B operand) bytes one leaf reads, from its kernel config: `n ×
/// k` at the config's dtype (times `num_batches`) for a GEMM, the rank's
/// local experts' gate/up and down for a grouped GEMM or fused MoE (MegaMoE:
/// its expert slots and, in the fused-shared launch, the shared expert), the
/// router matrix for MegaMoE's gate. Leaves that take no learned matrix give 0.
fn leaf_weight_bytes(kind: &str, config: &Value) -> u64 {
    let dtype = |keys: &[&str]| {
        keys.iter()
            .find_map(|k| config.get(*k).and_then(Value::as_str))
            .map(format)
    };
    let swiglu = |f: WeightFormat, h: u64, i: u64| f.bytes(2 * i, h) + f.bytes(h, i);
    if kind == "mega_gate" {
        let f = dtype(&["dtype"]).unwrap();
        return f.bytes(
            number(config, "num_experts").unwrap(),
            number(config, "hidden_size").unwrap(),
        );
    }
    if kind == "mega_moe" {
        let field = |key| number(config, key).unwrap();
        let (h, i) = (field("hidden_size"), field("intermediate_size"));
        let routed = field("num_experts") / field("ep_size")
            * swiglu(dtype(&["weight_dtype"]).unwrap(), h, i);
        let shared = match field("num_shared_experts") {
            0 => 0,
            n => swiglu(dtype(&["shared_dtype"]).unwrap(), h, n * i),
        };
        return routed + shared;
    }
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
        return e * swiglu(f, h, i);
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

/// One model's per-GPU weight reads in one step whose experts see
/// `expert_tokens` tokens: `decode_reads` without the embedding lookup (the
/// tree gathers its rows in an elementwise leaf with no weight operand).
fn layout_step_bytes(model: &Value, expert_tokens: u32) -> f64 {
    let reads = &model["decode_reads"];
    let banks: f64 = reads["expert_banks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| {
            let p = b["top_k"].as_f64().unwrap() / b["expert_slots"].as_f64().unwrap();
            b["layers"].as_f64().unwrap()
                * b["experts_per_gpu"].as_f64().unwrap()
                * b["bytes_per_expert_per_gpu"].as_f64().unwrap()
                * (1.0 - (1.0 - p).powi(expert_tokens as i32))
        })
        .sum();
    reads["dense_bytes_per_gpu"].as_f64().unwrap() + banks
}

/// The leaves that ran: they got rows and were evaluated. A copy an arch fills
/// with zeros this step (`push(LeafMetrics::ZERO, ..)`, e.g. the serial or
/// concurrent copy of a shared expert) keeps its input but has no coverage,
/// while an evaluated leaf on the structure-only bridge is a flagged miss.
fn live_leaves(inputs: &[SlotInput], slots: &[LeafMetrics]) -> Vec<bool> {
    inputs
        .iter()
        .zip(slots)
        .map(|(input, metrics)| {
            any_positive(&serde_json::to_value(input).unwrap())
                && metrics.coverage != CoverageFlags::EMPTY
        })
        .collect()
}

/// One model's weight bytes per GPU per step, in the tree and in the layout.
struct Sides {
    label: String,
    tree: f64,
    layout: f64,
}

fn compare(
    label: String,
    tree: f64,
    by_leaf: &[(String, f64)],
    model: &Value,
    expert_tokens: u32,
    extra: f64,
) -> Sides {
    // Enough tokens that every resident expert is picked (the fused-MoE
    // leaves read the rank's whole bank; the layout's expected-hit factor is
    // then 1 to well under the tolerance).
    let all_hit = layout_step_bytes(model, u32::MAX / 2);
    let expected = layout_step_bytes(model, expert_tokens);
    assert!(
        (all_hit - expected) / all_hit < 1e-4,
        "{label}: raise the batch"
    );
    let layout = expected + extra;
    let diff = (tree - layout) / layout;
    println!(
        "{label}\n  tree {:.4} GB, layout {:.4} GB, {:+.3}%",
        tree / 1e9,
        layout / 1e9,
        diff * 100.0
    );
    if diff.abs() > 0.01 {
        for (leaf, bytes) in by_leaf {
            println!("    {leaf}: {:.4} GB", bytes / 1e9);
        }
    }
    Sides {
        label,
        tree,
        layout,
    }
}

/// Build `block` structure only, run one step of `tokens` rows split over its
/// attention DP groups (decode rows, or one prefill chunk per group for an
/// arch that takes no decode), and compare the two sides.
fn check(block: Value, gpu: &str, tokens: u32) -> Sides {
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
    if model.check_input(&batch).is_err() {
        // A prefill-only arch.
        batch = prefill_step(groups, requests);
    }
    model.check_input(&batch).unwrap();
    let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
    model.eval_iter_with_inputs(&batch, &mut slots, &mut scratch, &mut inputs);
    let manifest = serde_json::to_value(model.cost_log_manifest()).unwrap();
    let (tree, by_leaf) = tree_weight_bytes(&manifest, &live_leaves(&inputs, &slots));
    let layout = model
        .weight_layout()
        .expect("a wired arch declares its weights");
    let report = serde_json::to_value(layout.report()).unwrap();
    compare(
        label,
        tree,
        &by_leaf,
        &report["models"][0],
        batch.groups.len() as u32 * requests,
        0.0,
    )
}

/// [`check`] for a speculative arch at one draft token (one Markov step):
/// the target's leaves against the target, the `.draft.` leaves against the
/// draft plus what it reads beyond one pass over its own weights: the target
/// LM head it scores with, and `reread` bytes per GPU of weights two of its
/// passes share.
fn check_speculative(block: Value, gpu: &str, requests: u32, reread: u64) -> [Sides; 2] {
    let label = block.to_string();
    let bridge = PerfApiBridge::structure_only();
    let selector = selector(block);
    assert!(builds_speculative_model(&selector));
    let (model, draft_tokens) =
        build_speculative_iter_model(&selector, gpu, "unified", &bridge).unwrap();
    let rows = draft_tokens + 1;
    let groups = u32::from(model.num_attn_dp_groups().max(1));
    let kv_len = 1024;
    let batch = SpeculativeArchInput {
        draft_tokens,
        groups: (0..groups)
            .map(|_| SpeculativeArchGroupInput {
                batch_tokens: requests * rows,
                prefill_tokens: 0,
                decode_tokens: requests * rows,
                prefill_chunk_pairs: Vec::new(),
                decode_requests: (0..requests)
                    .map(|_| SpeculativeDecodeInput {
                        kv_len,
                        query_len: rows,
                        committed_rows: 1,
                    })
                    .collect(),
                total_kv_len: kv_len * requests,
            })
            .collect(),
        tokens_per_source_rank: Vec::new(),
        dsa_cp: Vec::new(),
    };
    model.check_input(&batch).unwrap();
    let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
    model.eval_speculative_iter_with_inputs(&batch, &mut slots, &mut scratch, &mut inputs);
    let manifest = serde_json::to_value(model.cost_log_manifest()).unwrap();
    let (_, by_leaf) = tree_weight_bytes(&manifest, &live_leaves(&inputs, &slots));
    let (draft, target): (Vec<_>, Vec<_>) = by_leaf
        .into_iter()
        .partition(|(name, _)| name.contains(".draft."));
    let sum = |leaves: &[(String, f64)]| leaves.iter().map(|(_, bytes)| bytes).sum::<f64>();
    let layout = model
        .weight_layout()
        .expect("a wired arch declares its weights");
    let report = serde_json::to_value(layout.report()).unwrap();
    let shared_head = report["models"][0]["outside"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["role"] == "lm_head")
        .unwrap()["per_gpu_bytes"]
        .as_f64()
        .unwrap();
    let tokens = groups * requests * rows;
    [
        compare(
            format!("{label} target"),
            sum(&target),
            &target,
            &report["models"][0],
            tokens,
            0.0,
        ),
        compare(
            format!("{label} draft"),
            sum(&draft),
            &draft,
            &report["models"][1],
            tokens,
            shared_head + reread as f64,
        ),
    ]
}

fn assert_within_one_percent(block: Value, gpu: &str, tokens: u32) {
    assert_close(check(block, gpu, tokens));
}

fn assert_close(sides: Sides) {
    let Sides {
        label,
        tree,
        layout,
    } = sides;
    assert!(
        ((tree - layout) / layout).abs() <= 0.01,
        "{label}: cost tree reads {tree} weight bytes per GPU per step, the layout {layout}"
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

/// 4096 rows: M4 routes top-4 of 384 experts, so fewer leave some unread.
const M4_ROWS: u32 = 4096;

#[test]
fn minimax_m4_target_archs_read_their_layout() {
    let m4 = "model/config/minimax_m4.json";
    let dp = "minimax_m4_dp_attn_ep_moe_dspark";
    let tp = "minimax_m4_tp_attn_ep_moe_dspark";
    for block in [
        json!({"type": dp, "model_config": m4, "dp_size": 8, "draft_tokens": 0}),
        json!({"type": dp, "model_config": m4, "dp_size": 8, "draft_tokens": 0,
               "num_redundant_experts": 8}),
        json!({"type": tp, "model_config": m4, "tp_size": 8, "draft_tokens": 0,
               "attention_prologue": "separate"}),
        json!({"type": tp, "model_config": m4, "tp_size": 8, "draft_tokens": 0,
               "attention_prologue": "separate", "indexer_split": "rows"}),
        json!({"type": tp, "model_config": m4, "tp_size": 2, "dp_size": 4, "draft_tokens": 0}),
        json!({"type": "minimax_m4_pp", "model_config": m4, "pp_size": 1, "dp_size": 8}),
        json!({"type": "minimax_m4_pp", "model_config": m4, "pp_size": 2, "dp_size": 4}),
        json!({"type": "minimax_m4_pp", "model_config": m4, "pp_size": 4, "dp_size": 2}),
        json!({"type": "minimax_m4_pp", "model_config": m4, "pp_size": 8, "dp_size": 1}),
    ] {
        assert_within_one_percent(block, "NVIDIA B300", M4_ROWS);
    }
}

#[test]
fn minimax_m4_dspark_archs_read_their_layout() {
    let m4 = "model/config/minimax_m4.json";
    let draft = ErgoDsparkCfg::from_json(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/minimax_m4_dspark.json"),
    )
    .unwrap();
    // The context pass projects its K/V with the layers' own K/V weights; the
    // one KV head is whole on every rank.
    assert_eq!(draft.num_key_value_heads, 1);
    let context_kv = u64::from(draft.num_hidden_layers)
        * WeightFormat::Mxfp8.bytes(2 * u64::from(draft.head_dim), u64::from(draft.hidden_size));
    for (block, requests) in [
        (
            json!({"type": "minimax_m4_dp_attn_ep_moe_dspark", "model_config": m4,
                   "dp_size": 8, "draft_tokens": 1}),
            256,
        ),
        (
            json!({"type": "minimax_m4_tp_attn_ep_moe_dspark", "model_config": m4,
                   "tp_size": 8, "draft_tokens": 1, "attention_prologue": "separate"}),
            2048,
        ),
    ] {
        for sides in check_speculative(block, "NVIDIA B300", requests, context_kv) {
            assert_close(sides);
        }
    }
}
