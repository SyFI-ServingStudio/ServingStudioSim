//! 对照手写 arch 的测试工具。
//!
//! 两边各把一次迭代的 slot 汇总成“同一个 kernel、同样的 Input、同样的结果（逐位）算了几次”的表，两张表必须完全相同；
//! 再比总和（f64 汇总差 ≤1e-13，f32 汇总只差在舍入范围内：相加顺序和折叠方式不同）。slot 的名字和先后不要求相同。

use std::collections::BTreeMap;
use std::time::Instant;

use crate::arch::contract::{ArchGroupInput, IterwiseUnifiedModel, UnifiedArchInput};
use crate::unison::model::iterwise::UnisonIterwiseModel;
use crate::timing::{CostManifest, CostManifestDoc, CostNode, CostTree, CoverageFlags, FlatCostNode, LeafMetrics, PerfApiBridge, SlotInput};

/// 一边的一次求值。
pub struct Evaluated {
    pub tree: CostTree,
    pub slots: Vec<LeafMetrics>,
    pub inputs: Vec<serde_json::Value>,
    pub total: LeafMetrics,
}

impl Evaluated {
    /// eval(slots, scratch, inputs) 是带 Input 的求值。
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

    /// (kind、config、结果，可选 Input) → 次数。没执行（结果全零）的 slot 用 include_idle_inputs 决定记不记 Input。
    fn kernel_counts(&self, include_idle_inputs: bool) -> BTreeMap<String, u64> {
        let multipliers = slot_multipliers(&self.tree);
        let mut counts = BTreeMap::new();
        for (index, slot) in self.tree.slots.iter().enumerate() {
            let metrics = &self.slots[index];
            // 不查库的 kernel（structure_only）执行了也是零，但标着没有覆盖。
            let executed = bits(metrics) != [0; 3] || !metrics.coverage.is_empty();
            let input = if include_idle_inputs || executed { self.inputs[index].to_string() } else { "没执行".to_string() };
            // f32 Debug output round-trips, so equal text means equal bits.
            let key = format!("{} {} input={input} {metrics:?}", slot.kind, config_values(&slot.kernel_config));
            *counts.entry(key).or_insert(0) += multipliers[index];
        }
        counts
    }
}

/// 比较一次迭代。返回两边只在“没执行的 slot 记的 Input”上不同的 kernel kind（空 = 完全相同）；其他任何不同都 panic。
pub fn assert_same(context: &str, before: &Evaluated, after: &Evaluated) -> Vec<String> {
    let differences = |include_idle_inputs| {
        let (expected, actual) = (before.kernel_counts(include_idle_inputs), after.kernel_counts(include_idle_inputs));
        let mut lines = Vec::new();
        expected.iter().filter(|(key, count)| actual.get(*key) != Some(count)).for_each(|(key, count)| lines.push(format!("原 ×{count} {key}")));
        actual.iter().filter(|(key, count)| expected.get(*key) != Some(count)).for_each(|(key, count)| lines.push(format!("DSL ×{count} {key}")));
        lines
    };
    let executed = differences(false);
    assert!(executed.is_empty(), "{context}: 执行的 kernel 不同：\n{}", executed.join("\n"));
    let (expected, actual) = (exact_totals(&before.tree.root, &before.slots), exact_totals(&after.tree.root, &after.slots));
    for index in 0..3 {
        assert!((expected[index] - actual[index]).abs() <= 1e-13 * expected[index], "{context}: f64 总量 {expected:?} vs {actual:?}");
        let [expected, actual] = [&before.total, &after.total].map(|total| f32::from_bits(bits(total)[index]));
        // f32 逐项累加的舍入随项数增长，两边的项数最多几百。
        assert!((expected - actual).abs() <= 64.0 * f32::EPSILON * expected, "{context}: f32 总量 {expected} vs {actual}");
    }
    let mut idle: Vec<String> = differences(true).iter().map(|line| line.split(' ').nth(2).unwrap().to_string()).collect();
    idle.sort();
    idle.dedup();
    println!("{context:60} slots {} → {}  time {:.6} → {:.6} ms  flops {:.6e} → {:.6e}  bytes {:.6e} → {:.6e}  f32_bits_equal={}  idle_input_diff={idle:?}",
        before.tree.n_slots(), after.tree.n_slots(), before.total.m.time_ms, after.total.m.time_ms, before.total.m.flops, after.total.m.flops,
        before.total.m.bytes, after.total.m.bytes, bits(&before.total) == bits(&after.total));
    idle
}

/// 不查库（两边都用 `PerfApiBridge::structure_only` 建，执行的 slot 答 NO_COVERAGE，没执行的是零）：每个 kernel 的
/// (kind、config、Input、执行与否) → 次数相同。给缺 profile 行的部署用。
pub fn assert_same_launches(context: &str, before: &Evaluated, after: &Evaluated) {
    let counts = |side: &Evaluated| {
        let mut counts: BTreeMap<String, u64> = BTreeMap::new();
        for (index, (slot, multiplier)) in side.tree.slots.iter().zip(slot_multipliers(&side.tree)).enumerate() {
            let executed = side.slots[index].coverage.contains(CoverageFlags::NO_COVERAGE);
            *counts.entry(format!("{} {} input={} executed={executed}", slot.kind, config_values(&slot.kernel_config), side.inputs[index])).or_insert(0) += multiplier;
        }
        counts
    };
    let (expected, actual) = (counts(before), counts(after));
    let mut lines = Vec::new();
    expected.iter().filter(|(key, count)| actual.get(*key) != Some(count)).for_each(|(key, count)| lines.push(format!("原 ×{count} {key}")));
    actual.iter().filter(|(key, count)| expected.get(*key) != Some(count)).for_each(|(key, count)| lines.push(format!("DSL ×{count} {key}")));
    assert!(lines.is_empty(), "{context}: 发射不同：\n{}", lines.join("\n"));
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

/// 不查库：每个 kernel 的 (kind、config) → 次数相同。
pub fn assert_same_kernels(context: &str, before: &CostTree, after: &CostTree) {
    let counts = |tree: &CostTree| {
        let multipliers = slot_multipliers(tree);
        let mut counts: BTreeMap<String, u64> = BTreeMap::new();
        tree.slots.iter().zip(multipliers).for_each(|(slot, multiplier)| *counts.entry(format!("{} {}", slot.kind, config_values(&slot.kernel_config))).or_insert(0) += multiplier);
        counts
    };
    let (expected, actual) = (counts(before), counts(after));
    let mut lines = Vec::new();
    expected.iter().filter(|(key, count)| actual.get(*key) != Some(count)).for_each(|(key, count)| lines.push(format!("原 ×{count} {key}")));
    actual.iter().filter(|(key, count)| expected.get(*key) != Some(count)).for_each(|(key, count)| lines.push(format!("DSL ×{count} {key}")));
    assert!(lines.is_empty(), "{context}: kernel 不同：\n{}", lines.join("\n"));
    println!("{context}: slots {} → {}，kernel 种类 {}", before.n_slots(), after.n_slots(), expected.len());
}

/// 分段的 manifest（AFD）：每段同序的 slot 有相同的 kind 和 config。
pub fn assert_same_manifests(context: &str, before: &CostManifestDoc, after: &CostManifestDoc) {
    let sections = |document: &CostManifestDoc| -> Vec<(String, Vec<String>)> {
        document.sections.iter().map(|section| (section.section.clone(), section.manifest.slots.iter().map(|slot| format!("{} {}", slot.kind, config_values(&slot.kernel_config))).collect())).collect()
    };
    let (expected, actual) = (sections(before), sections(after));
    assert_eq!(expected, actual, "{context}");
    println!("{context}: {:?}", expected.iter().map(|(name, slots)| format!("{name} {} slots", slots.len())).collect::<Vec<_>>());
}

/// 一个部署的两边：手写 arch 和 DSL 版。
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

    /// kernel（kind、config、次数）、KV 布局和部署事实相同。
    pub fn assert_same_structure(&self) {
        let (before, after) = (&*self.before, &self.after);
        assert_same_kernels(&self.name, &self.before_tree, after.forward.tree());
        assert_eq!(format!("{:?}", before.kv_cache_layout()), format!("{:?}", after.kv_cache_layout()), "{}", self.name);
        let facts = |model: &dyn IterwiseUnifiedModel| (model.gpus_per_replica(), model.num_attn_dp_groups(), model.num_attn_shards(), model.logs_decode_kv_lens());
        assert_eq!(facts(before), facts(after), "{}", self.name);
        assert_eq!(format!("{:?}", before.weight_layout()), format!("{:?}", after.weight_layout()), "{}", self.name);
    }

    /// 每个批次执行的 kernel 逐位相同；没执行的 slot 记的 Input 也相同。
    pub fn assert_same_metrics(&self, batches: &[(&str, Vec<ArchGroupInput>)]) {
        for (batch_name, groups) in batches {
            let batch = self.batch(groups);
            let context = format!("{} {batch_name}", self.name);
            let before = Evaluated::iterwise(&*self.before, self.before_tree.clone(), &batch);
            let idle = assert_same(&context, &before, &Evaluated::iterwise(&self.after, self.after.forward.tree().clone(), &batch));
            assert!(idle.is_empty(), "{context}: 没执行的 slot 记的 Input 不同：{idle:?}");
        }
    }

    /// Without a profile: every batch launches the same kernels on the same Inputs.
    pub fn assert_same_launches(&self, batches: &[(&str, Vec<ArchGroupInput>)]) {
        for (batch_name, groups) in batches {
            let batch = self.batch(groups);
            let before = Evaluated::iterwise(&*self.before, self.before_tree.clone(), &batch);
            assert_same_launches(&format!("{} {batch_name}", self.name), &before, &Evaluated::iterwise(&self.after, self.after.forward.tree().clone(), &batch));
        }
    }

    /// 单组部署：两边拒绝同样的坏输入。
    pub fn assert_same_rejections(&self, max_model_len: u32) {
        let good = group(&[(0, 5)], &[9]);
        let wrong_total = ArchGroupInput { batch_tokens: 7, ..good.clone() };
        let wrong_prefill = ArchGroupInput { prefill_tokens: 6, ..good.clone() };
        let wrong_decode = ArchGroupInput { decode_tokens: 2, ..good.clone() };
        let context_overflow = ArchGroupInput { prefill_chunk_pairs: vec![(u32::MAX, 5)], prefill_tokens: 5, batch_tokens: 5, ..group(&[(0, 5)], &[]) };
        let bad_groups = [group(&[], &[]), group(&[(3, 0)], &[]), group(&[], &[0]), group(&[], &[max_model_len + 1]), group(&[(max_model_len, 1)], &[]), context_overflow,
            wrong_total, wrong_prefill, wrong_decode];
        assert_eq!((self.before.check_input(&self.batch(&[good.clone()])), self.after.check_input(&self.batch(&[good.clone()]))), (Ok(()), Ok(())));
        for bad in bad_groups {
            let batch = self.batch(&[bad]);
            assert!(self.before.check_input(&batch).is_err() && self.after.check_input(&batch).is_err(), "{:?}: 原 {:?}，DSL {:?}", batch, self.before.check_input(&batch), self.after.check_input(&batch));
        }
        let two_groups = iteration(2, &[good]);
        assert!(self.before.check_input(&two_groups).is_err() && self.after.check_input(&two_groups).is_err());
    }

    pub fn print_eval_time(&self, batches: &[&(&str, Vec<ArchGroupInput>)]) {
        for (batch_name, groups) in batches {
            let batch = self.batch(groups);
            println!("{} {batch_name}: slots {} → {} 原 {:.2} us，DSL {:.2} us", self.name, self.before_tree.n_slots(), self.after.forward.n_slots(),
                median_eval_us(&*self.before, &batch), median_eval_us(&self.after, &batch));
        }
    }

    /// 只有一个组的部署没有源 rank（有的 arch 要求这一项为空）。
    pub fn batch(&self, groups: &[ArchGroupInput]) -> UnifiedArchInput {
        let mut batch = iteration(self.before.num_attn_dp_groups(), groups);
        if batch.groups.len() == 1 {
            batch.tokens_per_source_rank.clear();
        }
        batch
    }
}

/// `simulator/model/config/` 下的模型配置。
pub fn config_file(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config").join(name)
}

/// 分段 manifest 的 f64 汇总，规则同 `CostTree::aggregate`：只剩相加顺序带来的 f64 舍入。
pub fn exact_section_totals(manifest: &CostManifest, slots: &[LeafMetrics]) -> [f64; 3] {
    // 这一层没有这一段（例如 pre_attn 只在第 0 层），模型不写 slot。
    if slots.is_empty() {
        return [0.0; 3];
    }
    let mut totals = vec![[0.0_f64; 3]; manifest.nodes.len()];
    for index in (0..manifest.nodes.len()).rev() {
        let sum = |children: &std::ops::Range<usize>, factor: f64| totals[children.clone()].iter().fold([0.0; 3], |sum, child| [0, 1, 2].map(|axis| sum[axis] + factor * child[axis]));
        totals[index] = match &manifest.nodes[index] {
            FlatCostNode::Leaf(slot) => [slots[*slot].m.time_ms, slots[*slot].m.flops, slots[*slot].m.bytes].map(f64::from),
            FlatCostNode::Sum { children } => sum(children, 1.0),
            FlatCostNode::Scale { n, children } => sum(children, f64::from(*n)),
            FlatCostNode::Max { overlap, children } => {
                let [_, flops, bytes] = sum(children, 1.0);
                [totals[children.clone()].iter().map(|child| child[0]).fold(0.0, f64::max) / f64::from(*overlap), flops, bytes]
            }
            other => panic!("AFD 的分段里没有 {other:?}"),
        };
    }
    totals[0]
}

/// workload 数据集在本地 HF 缓存里的文件（`snapshot/路径`；`hf://` 由 launcher 解析，这里直接读缓存）。
pub fn hub_file(path: &str) -> String {
    let hub_cache = std::env::var("HF_HUB_CACHE").or_else(|_| std::env::var("HF_HOME").map(|home| format!("{home}/hub")))
        .unwrap_or_else(|_| format!("{}/.cache/huggingface/hub", std::env::var("HOME").unwrap()));
    format!("{hub_cache}/datasets--UW-SyFI--servingstudio-workload/snapshots/{path}")
}

/// build 在 profile.db 里缺的行（只数不测）："kind 缺/总"。
pub fn missing_profile_rows(build: impl FnOnce(&PerfApiBridge)) -> Vec<String> {
    let bridge = PerfApiBridge::new().unwrap();
    bridge.enable_dry_run();
    build(&bridge);
    let mut missing: Vec<String> = bridge.take_dry_run_report().iter().filter(|entry| entry.missing > 0).map(|entry| format!("{} {}/{}", entry.kind, entry.missing, entry.total)).collect();
    missing.sort();
    missing.dedup();
    missing
}

/// 对照用的 bridge：profile 行齐全时查库；缺行时不查库，只逐 slot 比较执行了哪些 kernel、Input 和次数，并打印缺哪些。
pub fn comparison_bridge(deployment: &str, build: impl FnOnce(&PerfApiBridge)) -> PerfApiBridge {
    let missing = missing_profile_rows(build);
    if missing.is_empty() {
        return PerfApiBridge::new().unwrap();
    }
    println!("缺 profile 行，只比结构和 Input：{deployment} {missing:?}");
    PerfApiBridge::structure_only()
}

/// 每次求值的中位数时间（us），--release 下跑。
pub fn median_eval_us(model: &dyn IterwiseUnifiedModel, batch: &UnifiedArchInput) -> f64 {
    median_us(|slots, scratch| model.eval_iter(batch, slots, scratch))
}

/// 同 [`median_eval_us`]，求值由 eval 给（投机的模型走另一个入口）。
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

/// 一个组的迭代输入。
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

/// 一次迭代：groups 循环铺满 group_count 个组。
pub fn iteration(group_count: u16, groups: &[ArchGroupInput]) -> UnifiedArchInput {
    let groups: Vec<_> = (0..usize::from(group_count)).map(|index| groups[index % groups.len()].clone()).collect();
    UnifiedArchInput { tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, redistributed_prefix_tokens: Vec::new(), back_pass: None }
}

/// count 个 decode 请求的上下文长度，各不相同。
pub fn contexts(count: u32, first: u32) -> Vec<u32> {
    (0..count).map(|index| first + 397 * index % 30_000).collect()
}

/// 每个 slot 在一次迭代里算几次：外层所有 Scale 的乘积。
fn slot_multipliers(tree: &CostTree) -> Vec<u64> {
    fn walk(node: &CostNode, factor: u64, multipliers: &mut [u64]) {
        match node {
            // 同一个 slot 可以出现在树的几处（原 arch 的余数层复用 slot），次数相加。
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

/// manifest 里的 Dim 是 {value, expression, bindings}：只留值。
fn config_values(config: &serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    match config {
        Value::Object(fields) if fields.contains_key("value") && fields.contains_key("bindings") => fields["value"].clone(),
        Value::Object(fields) => Value::Object(fields.iter().map(|(key, field)| (key.clone(), config_values(field))).collect()),
        Value::Array(items) => Value::Array(items.iter().map(config_values).collect()),
        other => other.clone(),
    }
}

fn bits(metrics: &LeafMetrics) -> [u32; 3] {
    [metrics.m.time_ms.to_bits(), metrics.m.flops.to_bits(), metrics.m.bytes.to_bits()]
}

/// cost tree 用 f64 汇总出的 [time, flops, bytes]，规则同 `CostTree::aggregate`。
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
