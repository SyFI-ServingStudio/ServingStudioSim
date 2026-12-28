//! Test tools for checking a model against its golden file ([`golden`](super::golden)).
//!
//! An iteration's slots are summarized as a table of how many times each (kernel, Input, bit-exact result) is computed, which must equal
//! the golden's table. Totals are compared too: f64 sums within 1e-13, f32 sums within rounding, since the order of addition and the
//! folding differ. Slot names and order may differ.

use std::time::Instant;

use serde_json::{json, Value};

use crate::contract::{ArchGroupInput, IterwiseUnifiedModel, SpeculativeUnifiedModel, UnifiedArchInput};
use crate::unison::model::golden::Golden;
use crate::unison::model::iterwise::UnisonIterwiseModel;
use crate::timing::{CostManifest, CostNode, CostTree, CoverageFlags, FlatCostNode, LeafMetrics, PerfApiBridge, SlotInput};

/// One side's evaluation.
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
        assert_eq!((slots.len(), inputs.len()), (tree.n_slots(), tree.n_slots()), "slot 数、Input 数和 cost tree 不一致");
        Evaluated { tree, slots, inputs: inputs.iter().map(|input| serde_json::to_value(input).unwrap()).collect(), total }
    }

    pub fn iterwise(model: &dyn IterwiseUnifiedModel, tree: CostTree, batch: &UnifiedArchInput) -> Self {
        assert_eq!(model.check_input(batch), Ok(()));
        Evaluated::new(tree, |slots, scratch, inputs| model.eval_iter_with_inputs(batch, slots, scratch, inputs))
    }

    /// Whether any slot of this L1 kind took time.
    pub fn kind_ran(&self, kind: &str) -> bool {
        self.tree.slots.iter().zip(&self.slots).any(|(slot, metrics)| slot.kind == kind && metrics.m.time_ms > 0.0)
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
            FlatCostNode::Parallel { overlap, children: range } => CostNode::Parallel { overlap: *overlap, children: children(range) },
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

/// For models built below `arch::build` and `unison::deployment`, which attach the weights: those are compared where the selectors
/// are (`unison::deployment_tests`).
pub fn without_weights(mut answers: Value) -> Value {
    answers.as_object_mut().unwrap().remove("weight_layout");
    answers
}

/// Each input with whether `check_input` accepts it. The reasons are written for a reader and differ.
pub fn accepted<Input: std::fmt::Debug>(inputs: &[Input], check_input: impl Fn(&Input) -> Result<(), String>) -> Value {
    inputs.iter().map(|input| (format!("{input:?}"), Value::Bool(check_input(input).is_ok()))).collect::<serde_json::Map<_, _>>().into()
}

/// [`accepted`] with the reason of each rejection, for a program that gives the same reasons.
pub fn accepted_or_why<Input: std::fmt::Debug>(inputs: &[Input], check_input: impl Fn(&Input) -> Result<(), String>) -> Value {
    inputs.iter().map(|input| (format!("{input:?}"), check_input(input).err().map_or(Value::Bool(true), Value::String))).collect::<serde_json::Map<_, _>>().into()
}

/// Both sides of one deployment: `before`, which records the golden, and the DSL's `after`.
pub struct ComparedDeployment {
    pub name: String,
    pub before: Box<dyn IterwiseUnifiedModel>,
    before_tree: CostTree,
    pub after: UnisonIterwiseModel,
}

impl ComparedDeployment {
    pub fn new(name: &str, before: impl IterwiseUnifiedModel + 'static, before_tree: CostTree, after: UnisonIterwiseModel) -> Self {
        ComparedDeployment { name: name.to_string(), before: Box::new(before), before_tree, after }
    }

    /// Same kernels (kind, config, count), KV layout and deployment facts.
    pub fn assert_same_structure(&self, golden: &mut Golden) {
        golden.original_kernels(&self.name, &self.before_tree);
        golden.check_kernels(&self.name, self.after.forward.tree());
        golden.original_answer(&self.name, iterwise_answers(&*self.before));
        golden.check_answer(&self.name, iterwise_answers(&self.after));
    }

    /// Bit-exact kernels for every batch; the Inputs recorded for slots that did not run match too.
    pub fn assert_same_metrics(&self, golden: &mut Golden, batches: &[(&str, Vec<ArchGroupInput>)]) {
        for (batch_name, groups) in batches {
            let batch = self.batch(groups);
            let context = format!("{} {batch_name}", self.name);
            golden.original(&context, &Evaluated::iterwise(&*self.before, self.before_tree.clone(), &batch));
            golden.check(&context, &Evaluated::iterwise(&self.after, self.after.forward.tree().clone(), &batch));
        }
    }

    /// Single-group deployments: both sides reject the same bad inputs.
    pub fn assert_same_rejections(&self, golden: &mut Golden, max_model_len: u32) {
        let good = group(&[(0, 5)], &[9]);
        let wrong_total = ArchGroupInput { batch_tokens: 7, ..good.clone() };
        let wrong_prefill = ArchGroupInput { prefill_tokens: 6, ..good.clone() };
        let wrong_decode = ArchGroupInput { decode_tokens: 2, ..good.clone() };
        let context_overflow = ArchGroupInput { prefill_chunk_pairs: vec![(u32::MAX, 5)], prefill_tokens: 5, batch_tokens: 5, ..group(&[(0, 5)], &[]) };
        let groups = [good.clone(), group(&[], &[]), group(&[(3, 0)], &[]), group(&[], &[0]), group(&[], &[max_model_len + 1]), group(&[(max_model_len, 1)], &[]), context_overflow,
            wrong_total, wrong_prefill, wrong_decode];
        let inputs: Vec<_> = groups.into_iter().map(|group| self.batch(&[group])).chain([iteration(2, &[good])]).collect();
        self.assert_same_acceptance(golden, &inputs);
    }

    pub fn assert_same_acceptance(&self, golden: &mut Golden, inputs: &[UnifiedArchInput]) {
        let context = format!("{} check_input", self.name);
        golden.original_answer(&context, accepted(inputs, |input| self.before.check_input(input)));
        golden.check_answer(&context, accepted(inputs, |input| self.after.check_input(input)));
    }

    pub fn print_eval_time(&self, batches: &[&(&str, Vec<ArchGroupInput>)]) {
        for (batch_name, groups) in batches {
            let batch = self.batch(groups);
            println!("{} {batch_name}: slots {} → {} 原 {:.2} us，DSL {:.2} us", self.name, self.before_tree.n_slots(), self.after.forward.n_slots(),
                median_eval_us(&*self.before, &batch), median_eval_us(&self.after, &batch));
        }
    }

    /// A deployment with one group has no source ranks (some models require the field to be empty).
    pub fn batch(&self, groups: &[ArchGroupInput]) -> UnifiedArchInput {
        let mut batch = iteration(self.before.num_attn_dp_groups(), groups);
        if batch.groups.len() == 1 {
            batch.tokens_per_source_rank.clear();
        }
        batch
    }
}

/// A model config under `simulator/model/config/`.
pub fn config_file(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config").join(name)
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

/// Bridge for a comparison: queries profile.db if it has every row. Otherwise it compares only which kernels run, their Inputs and counts,
/// and prints the missing rows.
pub fn comparison_bridge(deployment: &str, build: impl FnOnce(&PerfApiBridge)) -> PerfApiBridge {
    let missing = missing_profile_rows(build);
    if missing.is_empty() {
        return PerfApiBridge::new().unwrap();
    }
    println!("缺 profile 行，只比结构和 Input：{deployment} {missing:?}");
    PerfApiBridge::structure_only()
}

/// `build` on `bridge`; `None` means that neither side could be built because profile.db lacks rows. Then without it: the kernels
/// and their Inputs are still compared, and the golden file says `coverage=no_coverage`.
pub fn priced_or_structure<Sides>(deployment: &str, bridge: &PerfApiBridge, build: impl Fn(&PerfApiBridge) -> Option<Sides>) -> Sides {
    build(bridge).unwrap_or_else(|| {
        println!("{deployment}: profile.db lacks rows, only the structure and the Inputs are compared");
        build(&PerfApiBridge::structure_only()).unwrap()
    })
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
    match node {
        CostNode::Leaf(slot) => [slots[*slot].m.time_ms, slots[*slot].m.flops, slots[*slot].m.bytes].map(f64::from),
        CostNode::Sum(children) => sum(children),
        CostNode::Max { overlap, children } | CostNode::Parallel { overlap, children } => {
            let [_, flops, bytes] = sum(children);
            let times: Vec<f64> = children.iter().map(|child| exact_totals(child, slots)[0]).collect();
            let uncontended = matches!(node, CostNode::Parallel { .. }) && times.iter().filter(|time| **time > 0.0).count() < 2;
            let longest = times.into_iter().fold(0.0, f64::max);
            [if uncontended { longest } else { longest / f64::from(*overlap) }, flops, bytes]
        }
        CostNode::Scale { n, child } => exact_totals(child, slots).map(|total| total * f64::from(*n)),
        CostNode::Labeled { child, .. } => exact_totals(child, slots),
    }
}

/// Whether a slot belongs to the call: its name is the call's, after the model prefix.
fn is_slot_of(slot_name: &str, call: &str) -> bool {
    slot_name.strip_suffix(call).is_some_and(|prefix| prefix.is_empty() || prefix.ends_with('.'))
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

/// Whether any slot of the call ran. Without a profile.db a slot that ran takes no time but is marked as not covered.
pub fn call_ran(evaluated: &Evaluated, call: &str) -> bool {
    ran_slots(evaluated, call).next().is_some()
}

fn ran_slots<'a>(evaluated: &'a Evaluated, call: &'a str) -> impl Iterator<Item = usize> + 'a {
    assert!(evaluated.tree.slots.iter().any(|slot| is_slot_of(&slot.name, call)), "no slot of call {call}");
    let ran = |metrics: &LeafMetrics| metrics.m.time_ms > 0.0 || metrics.coverage.contains(CoverageFlags::NO_COVERAGE);
    (0..evaluated.slots.len()).filter(move |&index| is_slot_of(&evaluated.tree.slots[index].name, call) && ran(&evaluated.slots[index]))
}
