//! Test tools: evaluate a model on a batch, and read what its cost tree launched.

use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{json, Value};

use engine::contract::{ArchGroupInput, IterwiseUnifiedModel, SpeculativeUnifiedModel, UnifiedArchInput};
use engine::model::iterwise::UnisonIterwiseModel;
use engine::timing::{CostManifest, CostNode, CostTree, CoverageFlags, FlatCostNode, LeafMetrics, PerfApiBridge, SlotInput};

/// One evaluation of a model.
pub struct Evaluated {
    pub tree: CostTree,
    pub slots: Vec<LeafMetrics>,
    pub inputs: Vec<serde_json::Value>,
    pub total: LeafMetrics,
}

impl Evaluated {
    /// eval(slots, scratch, inputs) evaluates with Inputs.
    pub fn new(tree: CostTree, eval: impl FnOnce(&mut Vec<LeafMetrics>, &mut Vec<LeafMetrics>, &mut Vec<SlotInput>) -> LeafMetrics) -> Self {
        let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        let total = eval(&mut slots, &mut scratch, &mut inputs);
        assert_eq!((slots.len(), inputs.len()), (tree.n_slots(), tree.n_slots()), "slot count, Input count and cost tree disagree");
        Evaluated { tree, slots, inputs: inputs.iter().map(|input| serde_json::to_value(input).unwrap()).collect(), total }
    }

    pub fn iterwise(model: &dyn IterwiseUnifiedModel, tree: CostTree, batch: &UnifiedArchInput) -> Self {
        assert_eq!(model.check_input(batch), Ok(()));
        Evaluated::new(tree, |slots, scratch, inputs| model.eval_iter_with_inputs(batch, slots, scratch, inputs))
    }

    /// Whether any slot of this L1 kind ran.
    pub fn kind_ran(&self, kind: &str) -> bool {
        self.tree.slots.iter().zip(&self.slots).any(|(slot, metrics)| slot.kind == kind && ran(metrics))
    }
}

/// Rebuilds the cost tree from a manifest, for models that only expose the manifest.
pub fn tree_from(manifest: CostManifest) -> CostTree {
    fn node(manifest: &CostManifest, index: usize) -> CostNode {
        let children = |range: &std::ops::Range<usize>| range.clone().map(|child| node(manifest, child)).collect::<Vec<_>>();
        match &manifest.nodes[index] {
            FlatCostNode::Leaf(slot) => CostNode::Leaf(*slot),
            FlatCostNode::Sum { children: range } => CostNode::Sum(children(range)),
            FlatCostNode::Max { overlap, children: range } => CostNode::Max { overlap: *overlap, children: children(range) },
            FlatCostNode::Parallel { contention, children: range, .. } => CostNode::Parallel { contention: contention.clone(), children: children(range) },
            FlatCostNode::Scale { n, children: range } => CostNode::Scale { n: *n, child: Box::new(CostNode::Sum(children(range))) },
        }
    }
    CostTree { root: node(&manifest, 0), slots: manifest.slots }
}

/// (kind, config values) of every slot.
pub fn slot_keys(tree: &CostTree) -> Vec<String> {
    tree.slots.iter().map(|slot| format!("{} {}", slot.kind, config_values(&slot.kernel_config))).collect()
}

/// One section of an AFD side as a tree. A layer without the section (`pre_attn` past layer 0) writes no slot.
pub fn section_evaluated(manifest: &CostManifest, eval: impl FnOnce(&mut Vec<LeafMetrics>, &mut Vec<LeafMetrics>, &mut Vec<SlotInput>) -> LeafMetrics) -> Evaluated {
    // Stale slots: the evaluation has to clear them itself.
    let (mut slots, mut scratch, mut inputs) = (vec![LeafMetrics::ZERO; 3], Vec::new(), Vec::new());
    let total = eval(&mut slots, &mut scratch, &mut inputs);
    assert_eq!(slots.len(), inputs.len());
    let tree = if slots.is_empty() { CostTree { root: CostNode::Sum(Vec::new()), slots: Vec::new() } } else { tree_from(manifest.clone()) };
    Evaluated { tree, slots, inputs: inputs.iter().map(|input| serde_json::to_value(input).unwrap()).collect(), total }
}

/// Every answer of the iter-wise contract that takes no batch (`contract::IterwiseUnifiedModel`). The report has the weights'
/// placement and bytes; the manifest and the evaluations are compared on their own.
pub fn iterwise_answers(model: &dyn IterwiseUnifiedModel) -> Value {
    json!({
        "prefix_redistribution": format!("{:?}", model.prefix_redistribution()),
        "back_pass_window": model.back_pass_window(),
        "kv_cache_layout": model.kv_cache_layout(),
        "weight_layout": model.weight_layout().map(|layout| layout.report()),
        "logs_decode_kv_lens": model.logs_decode_kv_lens(),
        "kv_host_offload": model.kv_host_offload().map(|offload| format!("{offload:?}")),
        "gpus_per_replica": model.gpus_per_replica(),
        "num_attn_dp_groups": model.num_attn_dp_groups(),
        "num_attn_shards": model.num_attn_shards(),
    })
}

/// [`iterwise_answers`] of the speculative contract.
pub fn speculative_answers(model: &dyn SpeculativeUnifiedModel) -> Value {
    let context_parallel = model.dsa_context_parallel().map(|facts| json!({ "copy_layout": facts.copy_layout, "ranks": facts.ranks, "layer_scope": facts.layer_scope }));
    json!({
        "kv_cache_layout": model.kv_cache_layout(),
        "handoff_receiver_layout": model.handoff_receiver_layout(),
        "kv_host_offload": model.kv_host_offload().map(|offload| format!("{offload:?}")),
        "weight_layout": model.weight_layout().map(|layout| layout.report()),
        "max_model_len": model.max_model_len(),
        "gpus_per_replica": model.gpus_per_replica(),
        "num_attn_dp_groups": model.num_attn_dp_groups(),
        "num_attn_shards": model.num_attn_shards(),
        "drafting_slots_per_request": model.drafting_slots_per_request(),
        "max_running_requests": model.max_running_requests(),
        "dsa_context_parallel": context_parallel,
        "prunes_last_prefix_block": model.prunes_last_prefix_block(),
    })
}

/// The groups as one iteration, repeated to fill the model's. A deployment with one group names no source ranks (some models require
/// the field to be empty).
pub fn step(model: &dyn IterwiseUnifiedModel, groups: &[ArchGroupInput]) -> UnifiedArchInput {
    let mut batch = iteration(model.num_attn_dp_groups(), groups);
    if batch.groups.len() == 1 {
        batch.tokens_per_source_rank.clear();
    }
    batch
}

/// A deployment with one group runs a prefill beside a decode, and refuses an empty iteration, a prefill that appends nothing, a decode
/// without context, contexts past the limit, token counts that disagree with the requests, and a second group.
pub fn assert_refuses_bad_steps(model: &dyn IterwiseUnifiedModel, max_model_len: u32) {
    let good = group(&[(0, 5)], &[9]);
    assert_eq!(model.check_input(&step(model, &[good.clone()])), Ok(()));
    let bad = [group(&[], &[]), group(&[(3, 0)], &[]), group(&[], &[0]), group(&[], &[max_model_len + 1]), group(&[(max_model_len, 1)], &[]),
        ArchGroupInput { batch_tokens: 7, ..good.clone() }, ArchGroupInput { prefill_tokens: 6, ..good.clone() }, ArchGroupInput { decode_tokens: 2, ..good.clone() }];
    for step in bad.into_iter().map(|group| step(model, &[group])).chain([iteration(2, &[good])]) {
        assert!(model.check_input(&step).is_err(), "{step:?}");
    }
}

/// Prints the median time of one evaluation of each batch.
pub fn print_eval_time(model: &UnisonIterwiseModel, batches: &[(&str, Vec<ArchGroupInput>)]) {
    for (batch_name, groups) in batches {
        println!("{batch_name}: {} slots, {:.2} us", model.forward.n_slots(), median_eval_us(model, &step(model, groups)));
    }
}

pub fn repository_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A model config under `model/config/`.
pub fn config_file(name: &str) -> std::path::PathBuf {
    repository_root().join("model/config").join(name)
}

/// A workload dataset file in the local HF cache (`snapshot/path`; the launcher resolves `hf://`, this reads the cache directly).
pub fn hub_file(path: &str) -> String {
    let hub_cache = std::env::var("HF_HUB_CACHE").or_else(|_| std::env::var("HF_HOME").map(|home| format!("{home}/hub")))
        .unwrap_or_else(|_| format!("{}/.cache/huggingface/hub", std::env::var("HOME").unwrap()));
    format!("{hub_cache}/datasets--UW-SyFI--servingstudio-workload/snapshots/{path}")
}

/// Rows `build` lacks in profile.db (counted, not measured): "kind missing/total".
pub fn missing_profile_rows(build: impl FnOnce(&PerfApiBridge)) -> Vec<String> {
    let bridge = PerfApiBridge::new().unwrap();
    bridge.enable_dry_run();
    build(&bridge);
    let mut missing: Vec<String> = bridge.take_dry_run_report().iter().filter(|entry| entry.missing > 0).map(|entry| format!("{} {}/{}", entry.kind, entry.missing, entry.total)).collect();
    missing.sort();
    missing.dedup();
    missing
}

/// Median time of one evaluation (us); run with --release.
pub fn median_eval_us(model: &dyn IterwiseUnifiedModel, batch: &UnifiedArchInput) -> f64 {
    median_us(|slots, scratch| model.eval_iter(batch, slots, scratch))
}

/// [`median_eval_us`] with the evaluation given by `eval` (speculative models have another entry point).
pub fn median_us(eval: impl Fn(&mut Vec<LeafMetrics>, &mut Vec<LeafMetrics>) -> LeafMetrics) -> f64 {
    let (mut slots, mut scratch) = (Vec::new(), Vec::new());
    let mut samples: Vec<f64> = (0..4001).map(|_| {
        let start = Instant::now();
        std::hint::black_box(eval(&mut slots, &mut scratch));
        start.elapsed().as_secs_f64() * 1e6
    }).collect();
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

/// One group's iteration input.
pub fn group(prefill_chunk_pairs: &[(u32, u32)], decode_kv_lens: &[u32]) -> ArchGroupInput {
    let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).sum();
    let decode_tokens = decode_kv_lens.len() as u32;
    ArchGroupInput {
        batch_tokens: prefill_tokens + decode_tokens,
        prefill_tokens,
        decode_tokens,
        prefill_chunk_pairs: prefill_chunk_pairs.to_vec(),
        decode_kv_lens: decode_kv_lens.to_vec(),
        total_kv_len: prefill_chunk_pairs.iter().map(|&(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens).sum::<u32>() + decode_kv_lens.iter().sum::<u32>(),
    }
}

/// One iteration: `groups` repeat to fill group_count groups.
pub fn iteration(group_count: u16, groups: &[ArchGroupInput]) -> UnifiedArchInput {
    let groups: Vec<_> = (0..usize::from(group_count)).map(|index| groups[index % groups.len()].clone()).collect();
    UnifiedArchInput { tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, redistributed_prefix_tokens: Vec::new(), back_pass: None }
}

/// Context lengths of `count` decode requests, all different.
pub fn contexts(count: u32, first: u32) -> Vec<u32> {
    (0..count).map(|index| first + 397 * index % 30_000).collect()
}

/// How many times an iteration computes each slot: the product of its outer Scales.
pub fn slot_multipliers(tree: &CostTree) -> Vec<u64> {
    fn walk(node: &CostNode, factor: u64, multipliers: &mut [u64]) {
        match node {
            // A slot can appear in several places in the tree (remainder layers reuse slots); its counts add up.
            CostNode::Leaf(slot) => multipliers[*slot] += factor,
            CostNode::Sum(children) | CostNode::Max { children, .. } | CostNode::Parallel { children, .. } => children.iter().for_each(|child| walk(child, factor, multipliers)),
            CostNode::Scale { n, child } => walk(child, factor * u64::from(*n), multipliers),
            CostNode::Labeled { child, .. } => walk(child, factor, multipliers),
        }
    }
    let mut multipliers = vec![0; tree.n_slots()];
    walk(&tree.root, 1, &mut multipliers);
    multipliers
}

/// A Dim in the manifest is {value, expression, bindings}: keep only the value.
pub fn config_values(config: &serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    match config {
        Value::Object(fields) if fields.contains_key("value") && fields.contains_key("bindings") => fields["value"].clone(),
        Value::Object(fields) => Value::Object(fields.iter().map(|(key, field)| (key.clone(), config_values(field))).collect()),
        Value::Array(items) => Value::Array(items.iter().map(config_values).collect()),
        other => other.clone(),
    }
}

/// [time, flops, bytes] of the cost tree summed in f64, by the rules of `CostTree::aggregate`.
pub fn exact_totals(node: &CostNode, slots: &[LeafMetrics]) -> [f64; 3] {
    let sum = |children: &[CostNode]| children.iter().map(|child| exact_totals(child, slots)).fold([0.0; 3], |sum, child| [0, 1, 2].map(|index| sum[index] + child[index]));
    let longest = |children: &[CostNode]| children.iter().map(|child| exact_totals(child, slots)[0]).fold(0.0, f64::max);
    match node {
        CostNode::Leaf(slot) => [slots[*slot].m.time_ms, slots[*slot].m.flops, slots[*slot].m.bytes].map(f64::from),
        CostNode::Sum(children) => sum(children),
        CostNode::Max { overlap, children } => {
            let [_, flops, bytes] = sum(children);
            [longest(children) / f64::from(*overlap), flops, bytes]
        }
        CostNode::Parallel { contention, children } => {
            let [_, flops, bytes] = sum(children);
            let time_ms = match (contention, children.split_last()) {
                (Some(contention), Some((main, branches))) => contention.window(longest(branches), exact_totals(main, slots)[0]).wall_ms,
                _ => longest(children),
            };
            [time_ms, flops, bytes]
        }
        CostNode::Scale { n, child } => exact_totals(child, slots).map(|total| total * f64::from(*n)),
        CostNode::Labeled { child, .. } => exact_totals(child, slots),
    }
}

/// Whether a slot belongs to the call: its name is the call's, after the model prefix.
fn is_slot_of(slot_name: &str, call: &str) -> bool {
    slot_name.strip_suffix(call).is_some_and(|prefix| prefix.is_empty() || prefix.ends_with('.'))
}

/// Holds two evaluations to the same work: every kernel at the same Inputs, as often, and the same totals. Their cost trees may differ.
pub fn assert_same_work(left: &Evaluated, right: &Evaluated) {
    let launches = |evaluated: &Evaluated| {
        let mut launches = BTreeMap::new();
        for ((slot, times), input) in evaluated.tree.slots.iter().zip(slot_multipliers(&evaluated.tree)).zip(&evaluated.inputs) {
            *launches.entry(format!("{} {} {input}", slot.kind, config_values(&slot.kernel_config))).or_insert(0) += times;
        }
        launches
    };
    assert_eq!(launches(left), launches(right));
    for (left, right) in exact_totals(&left.tree.root, &left.slots).into_iter().zip(exact_totals(&right.tree.root, &right.slots)) {
        assert!((left - right).abs() <= 1e-9 * left.abs(), "{left} {right}");
    }
}

/// These fields of the kernel configs of one call, Dims as plain numbers: one row per different config, in slot order.
pub fn call_configs(tree: &CostTree, call: &str, fields: &[&str]) -> Value {
    let mut rows: Vec<Value> = Vec::new();
    for slot in tree.slots.iter().filter(|slot| is_slot_of(&slot.name, call)) {
        let config = config_values(&slot.kernel_config);
        let row: Value = fields.iter().map(|&field| config.get(field).unwrap_or_else(|| panic!("{call} has no config field {field}")).clone()).collect();
        if !rows.contains(&row) {
            rows.push(row);
        }
    }
    assert!(!rows.is_empty(), "no slot of call {call}");
    rows.into()
}

/// One Input field of every slot of one call that ran (at least one must), in slot order.
pub fn call_inputs(evaluated: &Evaluated, call: &str, field: &str) -> Vec<Value> {
    let values: Vec<Value> =
        ran_slots(evaluated, call).map(|index| evaluated.inputs[index].get(field).unwrap_or_else(|| panic!("{call} has no Input field {field}")).clone()).collect();
    assert!(!values.is_empty(), "{call} did not run");
    values
}

/// Without a profile.db a slot that ran takes no time but is marked as not covered.
fn ran(metrics: &LeafMetrics) -> bool {
    metrics.m.time_ms > 0.0 || metrics.coverage.contains(CoverageFlags::NO_COVERAGE)
}

/// Whether any slot of the call ran.
pub fn call_ran(evaluated: &Evaluated, call: &str) -> bool {
    ran_slots(evaluated, call).next().is_some()
}

fn ran_slots<'a>(evaluated: &'a Evaluated, call: &'a str) -> impl Iterator<Item = usize> + 'a {
    assert!(evaluated.tree.slots.iter().any(|slot| is_slot_of(&slot.name, call)), "no slot of call {call}");
    (0..evaluated.slots.len()).filter(move |&index| is_slot_of(&evaluated.tree.slots[index].name, call) && ran(&evaluated.slots[index]))
}

/// Checks one training step: these programs ran, every call that launches has its Inputs, and the others say why not.
pub fn assert_lists(runs: &[Value], programs: &[&str]) {
    assert_eq!(runs.iter().map(|run| run["program"].as_str().unwrap()).collect::<Vec<_>>(), programs);
    for run in runs {
        let calls = run["calls"].as_array().unwrap();
        assert!(calls.iter().any(|call| call["launched"] == true));
        for call in calls {
            let launches = call["kernels"].as_array().unwrap().iter().any(|kernel| !kernel["launches"].as_array().unwrap().is_empty());
            assert_eq!(call["launched"] == true, launches, "{}", call["name"]);
            assert_eq!(launches, call["not_launched_because"].is_null(), "{}", call["name"]);
            assert_eq!(call["row_mismatches"], json!([]), "{}", call["name"]);
        }
    }
}

/// Writes a corpus whose token `t` selects experts `t, t+1, ... t+top_k-1` mod `num_experts`, offset per layer, and returns its
/// manifest's path.
pub fn write_token_corpus(tag: &str, num_experts: usize, top_k: usize, num_layers: usize, num_tokens: usize) -> String {
    let dir = std::env::temp_dir().join(format!("{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let expert = |token: usize, layer: usize, slot: usize| ((token + layer * 17 + slot) % num_experts) as u16;
    let bytes: Vec<u8> = (0..num_tokens)
        .flat_map(|token| (0..num_layers).flat_map(move |layer| (0..top_k).flat_map(move |slot| expert(token, layer, slot).to_le_bytes())))
        .collect();
    std::fs::write(dir.join("routes.u16"), &bytes).unwrap();
    let checksum = bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3));
    let manifest = dir.join("manifest.json");
    let document = json!({
        "schema_version": 1, "data_file": "routes.u16", "num_tokens": num_tokens, "num_layers": num_layers, "num_experts": num_experts,
        "top_k": top_k, "checksum_fnv1a64": checksum,
    });
    std::fs::write(&manifest, document.to_string()).unwrap();
    manifest.to_str().unwrap().to_string()
}
