//! Cross-check: the weight bytes a DSL program's cost tree reads in one decode
//! step against its [`WeightLayout`]'s per-step reads.
//!
//! [`WeightLayout`]: contract::weight_layout::WeightLayout

use crate::arch_selector::build::{
    build_iter_model, build_speculative_iter_model, builds_speculative_model,
};
use crate::arch_selector::config::IterArchSel;
use contract::weight_layout::WeightFormat;
use contract::{
    ArchGroupInput, SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput,
    UnifiedArchInput,
};
use kernel::bridge::PerfApiBridge;
use kernel::cache::interp::CoverageFlags;
use kernel::{LeafMetrics, SlotInput};
use model_shared::dspark_draft::DsparkConfig;
use crate::models::minimax_m4::config::MinimaxM4ModelCfg;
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
        ..Default::default()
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

/// The DSL program of `block`, with every param it leaves out at its schema
/// default, as `cost-trees` builds it. The weights do not depend on the experts'
/// load, so an MoE block that names no routing gets the synthetic even one.
fn selector(block: serde_json::Value) -> IterArchSel {
    let schema = crate::commands::list_params::list_params();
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
    if own.iter().any(|param| param["name"] == "routing") {
        arch.insert("routing".into(), "uniform".into());
    }
    arch.extend(block.as_object().unwrap().clone());
    let selector: IterArchSel = serde_json::from_value(serde_json::Value::Object(arch)).unwrap();
    selector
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
    let slots = manifest["slots"].as_array().unwrap();
    let bytes: Vec<f64> = slots
        .iter()
        .zip(live)
        .map(|(slot, live)| {
            if !live {
                return 0.0;
            }
            leaf_weight_bytes(slot["kind"].as_str().unwrap(), &slot["kernel_config"]) as f64
        })
        .collect();
    fold_leaf_bytes(manifest, &bytes)
}

/// [`tree_weight_bytes`] with each slot's bytes given.
fn fold_leaf_bytes(manifest: &Value, slot_bytes: &[f64]) -> (f64, Vec<(String, f64)>) {
    let nodes = manifest["nodes"].as_array().unwrap();
    let slots = manifest["slots"].as_array().unwrap();
    let mut by_leaf = std::collections::BTreeMap::<String, f64>::new();
    fn walk(
        i: usize,
        mult: f64,
        nodes: &[Value],
        slots: &[Value],
        slot_bytes: &[f64],
        by_leaf: &mut std::collections::BTreeMap<String, f64>,
    ) -> f64 {
        let (kind, body) = nodes[i].as_object().unwrap().iter().next().unwrap();
        if kind == "Leaf" {
            let slot = body.as_u64().unwrap() as usize;
            let bytes = slot_bytes[slot];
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
                    .map(|c| n * walk(c, mult * n, nodes, slots, slot_bytes, by_leaf))
                    .sum()
            }
            "Max" => {
                let values: Vec<f64> = children
                    .clone()
                    .map(|c| walk(c, 0.0, nodes, slots, slot_bytes, by_leaf))
                    .collect();
                let (best, max) = values
                    .iter()
                    .enumerate()
                    .fold(
                        (None, 0.0),
                        |(b, m), (j, &v)| if v > m { (Some(j), v) } else { (b, m) },
                    );
                if let Some(j) = best {
                    walk(children.start + j, mult, nodes, slots, slot_bytes, by_leaf);
                }
                max
            }
            _ => children
                .map(|c| walk(c, mult, nodes, slots, slot_bytes, by_leaf))
                .sum(),
        }
    }
    let total = walk(0, 1.0, nodes, slots, slot_bytes, &mut by_leaf);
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
    report_sides(label, tree, by_leaf, expected + extra)
}

fn report_sides(label: String, tree: f64, by_leaf: &[(String, f64)], layout: f64) -> Sides {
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
    let bridge = PerfApiBridge::structure_only().answering_misses();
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

/// One verify pass of `requests` requests in each group.
fn verify_step(draft_tokens: u32, groups: u32, requests: u32) -> SpeculativeArchInput {
    let (rows, kv_len) = (draft_tokens + 1, 1024);
    SpeculativeArchInput {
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
    }
}

/// The target LM head's bytes per GPU.
fn lm_head_per_gpu(report: &Value) -> f64 {
    report["models"][0]["outside"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["role"] == "lm_head")
        .unwrap()["per_gpu_bytes"]
        .as_f64()
        .unwrap()
}

/// [`check`] for a speculative arch at one draft token (one Markov step):
/// the target's leaves against the target, the `.draft.` leaves against the
/// draft plus what it reads beyond one pass over its own weights: the target
/// LM head it scores with, and `reread` bytes per GPU of weights two of its
/// passes share.
fn check_speculative(block: Value, gpu: &str, requests: u32, reread: u64) -> [Sides; 2] {
    let label = block.to_string();
    let bridge = PerfApiBridge::structure_only().answering_misses();
    let selector = selector(block);
    assert!(builds_speculative_model(&selector));
    let (model, draft_tokens) =
        build_speculative_iter_model(&selector, gpu, "unified", &bridge).unwrap();
    let rows = draft_tokens + 1;
    let groups = u32::from(model.num_attn_dp_groups().max(1));
    let batch = verify_step(draft_tokens, groups, requests);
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
    let shared_head = lm_head_per_gpu(&report);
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
    let cp = "minimax_m4_cp_prefill_ep_moe";
    let owner = "minimax_m4_owner_attn_ep_moe_dspark";
    for block in [
        json!({"type": dp, "model_config": m4, "fp8": true, "dp_size": 8, "draft_tokens": 0}),
        json!({"type": dp, "model_config": m4, "fp8": true, "dp_size": 8, "draft_tokens": 0,
               "num_redundant_experts": 8}),
        json!({"type": tp, "model_config": m4, "fp8": true, "tp_size": 8, "draft_tokens": 0,
               "attention_prologue": "separate"}),
        json!({"type": tp, "model_config": m4, "fp8": true, "tp_size": 8, "draft_tokens": 0,
               "attention_prologue": "separate", "indexer_split": "rows"}),
        json!({"type": tp, "model_config": m4, "fp8": true, "tp_size": 2, "dp_size": 4, "draft_tokens": 0}),
        json!({"type": cp, "model_config": m4, "fp8": true, "tp_size": 1}),
        json!({"type": cp, "model_config": m4, "fp8": true, "tp_size": 2}),
        json!({"type": cp, "model_config": m4, "fp8": true, "tp_size": 4}),
        json!({"type": cp, "model_config": m4, "fp8": true, "tp_size": 8}),
        json!({"type": owner, "model_config": m4, "fp8": true, "tp_size": 8, "draft_tokens": 0}),
        json!({"type": owner, "model_config": m4, "fp8": true, "tp_size": 4, "dp_size": 2, "draft_tokens": 0}),
        json!({"type": "minimax_m4_pp", "model_config": m4, "fp8": true, "pp_size": 1, "dp_size": 8}),
        json!({"type": "minimax_m4_pp", "model_config": m4, "fp8": true, "pp_size": 2, "dp_size": 4}),
        json!({"type": "minimax_m4_pp", "model_config": m4, "fp8": true, "pp_size": 4, "dp_size": 2}),
        json!({"type": "minimax_m4_pp", "model_config": m4, "fp8": true, "pp_size": 8, "dp_size": 1}),
    ] {
        assert_within_one_percent(block, "NVIDIA B300", M4_ROWS);
    }
}

/// The context pass projects its K/V with the layers' own K/V weights.
fn draft_context_kv_bytes(draft: &DsparkConfig) -> u64 {
    u64::from(draft.num_hidden_layers)
        * WeightFormat::Mxfp8.bytes(2 * u64::from(draft.head_dim), u64::from(draft.hidden_size))
}

#[test]
fn minimax_m4_dspark_archs_read_their_layout() {
    let m4 = "model/config/minimax_m4.json";
    let draft = DsparkConfig::from_json(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/minimax_m4_dspark.json"),
    )
    .unwrap();
    // The context pass projects its K/V with the layers' own K/V weights; the
    // one KV head is whole on every rank.
    assert_eq!(draft.num_key_value_heads, 1);
    let context_kv = draft_context_kv_bytes(&draft);
    let owner = "minimax_m4_owner_attn_ep_moe_dspark";
    for (block, requests) in [
        (
            json!({"type": "minimax_m4_dp_attn_ep_moe_dspark", "model_config": m4, "fp8": true,
                   "dp_size": 8, "draft_tokens": 1}),
            256,
        ),
        (
            json!({"type": "minimax_m4_tp_attn_ep_moe_dspark", "model_config": m4, "fp8": true,
                   "tp_size": 8, "draft_tokens": 1, "attention_prologue": "separate"}),
            2048,
        ),
        // Every rank of an owner projection group is an input group of its own.
        (
            json!({"type": owner, "model_config": m4, "fp8": true, "tp_size": 8, "draft_tokens": 1}),
            256,
        ),
        (
            json!({"type": owner, "model_config": m4, "fp8": true, "tp_size": 4, "dp_size": 2,
                   "draft_tokens": 1}),
            256,
        ),
        (
            json!({"type": owner, "model_config": m4, "fp8": true, "tp_size": 8, "draft_tokens": 1,
                   "attention_placement": "dcp",
                   "attention_prologue": "separate"}),
            2048,
        ),
    ] {
        for sides in check_speculative(block, "NVIDIA B300", requests, context_kv) {
            assert_close(sides);
        }
    }
}

/// The weight bytes one launch of MiniMax's official verify graphs reads on
/// its rank. Their leaves are whole vendor kernels whose configs name a launch,
/// not a matrix, so the matrices come from the plans' tensor tables (MSA
/// nv_dev `tp8/*/interface.py`) at the model's widths: which launch projects
/// what, and on which rank. The FFN reads the experts its input demands.
fn official_leaf_bytes(
    kind: &str,
    config: &Value,
    input: &Value,
    model: &MinimaxM4ModelCfg,
    draft: &DsparkConfig,
) -> f64 {
    use WeightFormat::{Bf16, Mxfp8, Nvfp4};
    let text = |key: &str| {
        config[key]
            .as_str()
            .unwrap_or_else(|| panic!("{kind} config names no {key}: {config}"))
    };
    let rank = number(config, "rank");
    let h = u64::from(model.hidden_size);
    let vocab = u64::from(model.vocab_size) / 8;
    // One rank's slice of a SwiGLU cut over eight ranks.
    let swiglu = |f: WeightFormat, i: u64| (f.bytes(2 * i / 8, h) + f.bytes(h, i / 8)) as f64;
    match kind {
        "official_target_moe" => {
            let i = u64::from(model.moe_intermediate_size);
            if format(text("weight_format")) == Mxfp8 {
                // A dense FFN run as four MXFP8 experts, all read.
                return swiglu(Mxfp8, u64::from(model.intermediate_size));
            }
            let demand = input["distinct_experts_by_layer"].as_array().unwrap();
            let distinct =
                demand.iter().map(|d| d.as_f64().unwrap()).sum::<f64>() / demand.len() as f64;
            distinct * swiglu(Nvfp4, i)
                + swiglu(Mxfp8, i * u64::from(model.n_shared_experts))
                + Bf16.bytes(u64::from(model.n_routed_experts), h) as f64
        }
        "official_target_attention" => {
            let d = u64::from(model.head_dim);
            let e = u64::from(model.index_head_dim);
            let dcp = text("stack") == "dcp8";
            let heads = match (dcp, rank.unwrap()) {
                (true, _) => 16,
                (false, 1 | 2) => 19,
                (false, _) => 18,
            };
            let index_heads = u64::from(model.index_n_heads) / if dcp { 8 } else { 1 };
            let attention = Mxfp8.bytes(heads * d, h)
                + Mxfp8.bytes(d, h)
                + Mxfp8.bytes(h, heads * u64::from(model.v_head_dim));
            let index = Mxfp8.bytes(index_heads * e, h) + Mxfp8.bytes(e, h);
            (match text("operation") {
                "attention" | "attention_only" => attention,
                "attention_with_next_index" => attention + index,
                "index_only_first" | "index_only" | "index_compute" | "index_compute_receive" => {
                    index
                }
                "index_receive" => 0,
                other => panic!("unknown official launch {other:?}"),
            }) as f64
        }
        "official_verify_head" => match text("operation") {
            "head_persistent" | "head_gemm" => Bf16.bytes(vocab, h) as f64,
            _ => 0.0,
        },
        "official_dspark" => {
            let d = u64::from(draft.head_dim);
            let heads = u64::from(draft.num_attention_heads) / 8;
            let layers = u64::from(draft.num_hidden_layers);
            let kv = 2 * d;
            let qkv = Mxfp8.bytes(heads * d + kv, h) as f64;
            let o = Mxfp8.bytes(h, heads * d) as f64;
            let ffn = swiglu(Mxfp8, u64::from(draft.intermediate_size));
            let batched = text("path") == "tp7_batch";
            match text("role") {
                "commit" => {
                    let fc = Bf16.bytes(h / 8, u64::from(draft.num_aux_layers) * h);
                    // The batched commit also runs layer zero's QKV.
                    (fc + layers * Mxfp8.bytes(kv, h)) as f64 + if batched { qkv } else { 0.0 }
                }
                "attention_first" | "attention" => qkv + o,
                "ffn" => ffn,
                "layer_first" => o + ffn,
                "layer" => qkv + o + ffn,
                "markov_head" => {
                    (Bf16.bytes(vocab, u64::from(draft.markov_rank)) + Bf16.bytes(vocab, h)) as f64
                }
                other => panic!("unknown official draft launch {other:?}"),
            }
        }
        other => panic!("not an official launch: {other:?}"),
    }
}

/// The official graphs launch every matrix of their layout once per step, on
/// the ranks the layout puts it on (and the draft's context K/V twice).
#[test]
fn minimax_m4_official_graphs_read_their_layout() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config");
    let target = MinimaxM4ModelCfg::from_json(&dir.join("minimax_m4.json")).unwrap();
    let draft = DsparkConfig::from_json(&dir.join("minimax_m4_dspark.json")).unwrap();
    let common = json!({"model_config": "model/config/minimax_m4.json", "fp8": true,
                        "draft_config": "model/config/minimax_m4_dspark.json",
                        "draft_tokens": 7, "max_model_len": 1_048_576});
    let with = |extra: Value| {
        let mut block = common.clone();
        block
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        block
    };
    let tp7 = json!({"type": "minimax_m4_official_tp7_batch", "max_requests": 64,
                     "kv_pool_pages": 5125});
    for (block, requests) in [
        (with(json!({"type": "minimax_m4_official_dcp8"})), 1),
        (with(tp7.clone()), 1),
        (with(tp7), 64),
    ] {
        let label = format!("{block} at {requests} requests");
        let bridge = PerfApiBridge::structure_only().answering_misses();
        let (model, k) =
            build_speculative_iter_model(&selector(block), "B300-SXM-288GB", "unified", &bridge)
                .unwrap();
        let batch = verify_step(k, 1, requests);
        model.check_input(&batch).unwrap();
        let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        model.eval_speculative_iter_with_inputs(&batch, &mut slots, &mut scratch, &mut inputs);
        let live = live_leaves(&inputs, &slots);
        let manifest = serde_json::to_value(model.cost_log_manifest()).unwrap();
        let slots = manifest["slots"].as_array().unwrap();
        let bytes: Vec<f64> = slots
            .iter()
            .zip(&inputs)
            .zip(&live)
            .map(|((slot, input), live)| {
                if !live {
                    return 0.0;
                }
                let input = serde_json::to_value(input).unwrap();
                let kind = slot["kind"].as_str().unwrap();
                // A request-count dispatched slot lists each variant's config.
                let config = &slot["kernel_config"];
                let config = match config["batch_dispatch"].as_array() {
                    Some(variants) => &variants
                        .iter()
                        .find(|v| v["max_batch_size"].as_u64() >= Some(requests.into()))
                        .unwrap()["kernel_config"],
                    None => config,
                };
                official_leaf_bytes(kind, config, &input, &target, &draft)
            })
            .collect();
        // The draft's launches are the `official_dspark` ones.
        let leaves_of = |draft: bool| {
            let mut own = bytes.clone();
            for (bytes, slot) in own.iter_mut().zip(slots) {
                if (slot["kind"] == "official_dspark") != draft {
                    *bytes = 0.0;
                }
            }
            fold_leaf_bytes(&manifest, &own).1
        };
        let (drafted, verified) = (leaves_of(true), leaves_of(false));
        let sum = |leaves: &[(String, f64)]| leaves.iter().map(|(_, bytes)| bytes).sum::<f64>();
        let report = serde_json::to_value(model.weight_layout().unwrap().report()).unwrap();
        // Unprofiled routing: the demand is the uniform expected expert union.
        assert_close(report_sides(
            format!("{label} target"),
            sum(&verified),
            &verified,
            layout_step_bytes(&report["models"][0], requests * (k + 1)),
        ));
        assert_close(report_sides(
            format!("{label} draft"),
            sum(&drafted),
            &drafted,
            layout_step_bytes(&report["models"][1], 0)
                + lm_head_per_gpu(&report)
                + draft_context_kv_bytes(&draft) as f64,
        ));
    }
}
