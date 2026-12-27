//! 对照原 arch 的比较方法（测试用）。
//!
//! 两边每个执行了的 slot 按 (L1 kind, config 的值, 这一迭代的 Input, time/flops/bytes 逐位) 归类，每类里的次数（外层 Scale 的乘积
//! 之和）必须相同；再用 f64 各自汇总整棵 cost tree，总量必须在舍入范围内相同。
//!
//! 两处有意的差别：
//! - 没执行的 slot 不比 Input：原 arch 给它们记 1 行的占位，DSL 记执行时会用的行数；DSL 也不建从不执行的 slot
//!   （例如 DeepInfer 下 vLLM 才有的 norm）。
//! - mega MoE：原 arch 把同类的层合成一个 slot（各层时间的 f32 加权平均），DSL 每层一个 slot，所以按 kind 比总和。

use std::collections::BTreeMap;

use serde_json::Value;

use crate::timing::{CostManifest, CostNode, CostTree, FlatCostNode, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::IterationBatch;
use crate::unison::compile::CompiledProgram;
use crate::unison::trace::mixed_durations;

/// 一个模型在一次迭代里的全部结果。
pub struct Evaluated {
    pub tree: CostTree,
    pub slots: Vec<LeafMetrics>,
    pub inputs: Vec<SlotInput>,
    pub total: LeafMetrics,
}

/// manifest 里拍平的树还原成 cost tree。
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

/// 每个 slot 在一次迭代里算几次。
fn slot_multipliers(tree: &CostTree) -> Vec<u32> {
    fn walk(node: &CostNode, factor: u32, multipliers: &mut [u32]) {
        match node {
            CostNode::Leaf(slot) => multipliers[*slot] = factor,
            CostNode::Sum(children) | CostNode::Max { children, .. } | CostNode::Parallel { children, .. } => children.iter().for_each(|child| walk(child, factor, multipliers)),
            CostNode::Scale { n, child } => walk(child, factor * n, multipliers),
            CostNode::Labeled { child, .. } => walk(child, factor, multipliers),
        }
    }
    let mut multipliers = vec![0; tree.n_slots()];
    walk(&tree.root, 1, &mut multipliers);
    multipliers
}

/// manifest 里的 Dim 是 {value, expression, bindings}：只留值。
fn values(config: &Value) -> Value {
    match config {
        Value::Object(fields) if fields.contains_key("value") && fields.contains_key("bindings") => fields["value"].clone(),
        Value::Object(fields) => Value::Object(fields.iter().map(|(key, field)| (key.clone(), values(field))).collect()),
        Value::Array(items) => Value::Array(items.iter().map(values).collect()),
        other => other.clone(),
    }
}

/// 每个 slot 的 (kind, config 的值)。
pub fn slot_keys(tree: &CostTree) -> Vec<String> {
    tree.slots.iter().map(|slot| format!("{} {}", slot.kind, values(&slot.kernel_config))).collect()
}

/// 不查库的 kernel（structure_only）执行了也是零，但标着没有覆盖。
fn ran(metrics: &LeafMetrics) -> bool {
    !metrics.coverage.is_empty() || metrics.m.time_ms != 0.0 || metrics.m.flops != 0.0 || metrics.m.bytes != 0.0
}

const MEGA_MOE: &str = "mega_moe";

/// 执行了的 slot：类 → (次数, 其中一个 slot 的名字)。
fn active_groups(evaluated: &Evaluated, multipliers: &[u32], keys: &[String]) -> BTreeMap<String, (u32, String)> {
    let mut groups: BTreeMap<String, (u32, String)> = BTreeMap::new();
    for (slot, metrics) in evaluated.slots.iter().enumerate() {
        if !ran(metrics) || evaluated.tree.slots[slot].kind == MEGA_MOE {
            continue;
        }
        let input = serde_json::to_value(&evaluated.inputs[slot]).unwrap();
        // f32 的 Debug 是最短往返表示，等价于逐位。
        let key = format!("{} input={input} time={:?} flops={:?} bytes={:?}", keys[slot], metrics.m.time_ms, metrics.m.flops, metrics.m.bytes);
        groups.entry(key).or_insert_with(|| (0, evaluated.tree.slots[slot].name.clone())).0 += multipliers[slot];
    }
    groups
}

/// 一种 kind 的 [time, flops, bytes] 总和（各 slot 乘次数，不管并行）。
fn kind_totals(evaluated: &Evaluated, multipliers: &[u32], kind: &str) -> [f64; 3] {
    evaluated.slots.iter().enumerate().filter(|(slot, _)| evaluated.tree.slots[*slot].kind == kind).fold([0.0; 3], |sum, (slot, metrics)| {
        let times = f64::from(multipliers[slot]);
        [sum[0] + times * f64::from(metrics.m.time_ms), sum[1] + times * f64::from(metrics.m.flops), sum[2] + times * f64::from(metrics.m.bytes)]
    })
}

/// 用 f64 汇总的 [time, flops, bytes]。
pub fn exact_totals(node: &CostNode, slots: &[LeafMetrics]) -> [f64; 3] {
    let sum = |children: &[CostNode]| children.iter().map(|child| exact_totals(child, slots)).fold([0.0; 3], |sum, child| [0, 1, 2].map(|index| sum[index] + child[index]));
    match node {
        CostNode::Leaf(slot) => [slots[*slot].m.time_ms, slots[*slot].m.flops, slots[*slot].m.bytes].map(f64::from),
        CostNode::Sum(children) => sum(children),
        CostNode::Max { overlap, children } | CostNode::Parallel { overlap, children } => {
            assert_eq!(*overlap, 1.0, "两边都不建模争用");
            let [_, flops, bytes] = sum(children);
            [children.iter().map(|child| exact_totals(child, slots)[0]).fold(0.0, f64::max), flops, bytes]
        }
        CostNode::Scale { n, child } => exact_totals(child, slots).map(|total| total * f64::from(*n)),
        CostNode::Labeled { child, .. } => exact_totals(child, slots),
    }
}

fn relative_difference(left: f64, right: f64) -> f64 {
    if left == right { 0.0 } else { (left - right).abs() / left.abs().max(right.abs()) }
}

/// 比较一次迭代，返回一行摘要。
pub fn compare(context: &str, before: &Evaluated, after: &Evaluated) -> String {
    let (before_multipliers, after_multipliers) = (slot_multipliers(&before.tree), slot_multipliers(&after.tree));
    let expected = active_groups(before, &before_multipliers, &slot_keys(&before.tree));
    let actual = active_groups(after, &after_multipliers, &slot_keys(&after.tree));
    let mut differences = Vec::new();
    for key in expected.keys().chain(actual.keys().filter(|key| !expected.contains_key(*key))) {
        let count = |groups: &BTreeMap<String, (u32, String)>| groups.get(key).map_or(0, |(count, _)| *count);
        if count(&expected) != count(&actual) {
            let name = expected.get(key).or(actual.get(key)).map(|(_, name)| name.as_str()).unwrap();
            differences.push(format!("{} → {} 次 [{name}] {key}", count(&expected), count(&actual)));
        }
    }
    assert!(differences.is_empty(), "{context}: {} 类 slot 不同（原 → DSL）\n{}", differences.len(), differences.join("\n"));

    let (mega_before, mega_after) = (kind_totals(before, &before_multipliers, MEGA_MOE), kind_totals(after, &after_multipliers, MEGA_MOE));
    let has_mega = mega_before[0] > 0.0;
    // 没有 mega MoE 时两边每一项都相同，总量只差 f64 的相加顺序；有时另差原 arch 按 f32 求层平均的舍入。
    let tolerance = if has_mega { 8.0 * f64::from(f32::EPSILON) } else { 1e-13 };
    for index in 0..3 {
        assert!(relative_difference(mega_before[index], mega_after[index]) <= tolerance, "{context}: mega MoE {mega_before:?} vs {mega_after:?}");
    }
    let (exact_before, exact_after) = (exact_totals(&before.tree.root, &before.slots), exact_totals(&after.tree.root, &after.slots));
    for index in 0..3 {
        assert!(relative_difference(exact_before[index], exact_after[index]) <= tolerance, "{context}: 总量（time, flops, bytes）{exact_before:?} vs {exact_after:?}");
    }
    let total = |evaluated: &Evaluated| [evaluated.total.m.time_ms, evaluated.total.m.flops, evaluated.total.m.bytes].map(f64::from);
    let (total_before, total_after) = (total(before), total(after));
    // f32 汇总的舍入随相加的项数增长。
    let steps = after.slots.len().max(before.slots.len()) as f64;
    for index in 0..3 {
        assert!(relative_difference(total_before[index], total_after[index]) <= steps * f64::from(f32::EPSILON), "{context}: f32 总量 {total_before:?} vs {total_after:?}");
    }
    format!("{context:52} 类 {:4}  time {:.9} → {:.9} ms  flops {:.8e} → {:.8e}  bytes {:.8e} → {:.8e}  相对差 {:.1e}",
        expected.len(), exact_before[0], exact_after[0], exact_before[1], exact_after[1], exact_before[2], exact_after[2],
        (0..3).map(|index| relative_difference(exact_before[index], exact_after[index])).fold(0.0, f64::max))
}

/// 哪些 (kind, config) 这次执行了。
pub fn active_keys(evaluated: &Evaluated) -> Vec<String> {
    slot_keys(&evaluated.tree).into_iter().zip(&evaluated.slots).filter(|(_, metrics)| ran(metrics)).map(|(key, _)| key).collect()
}

/// op 报告的发射（`BuiltOp::launches_slot` / `slot_launches`）和 eval 一致：发射的正好是时间不为零的 slot；只发射一次的，Input 就是记录的
/// 那个；给出 bridge 时再按每一次发射逐个查价，和等于 eval 的时间。elementwise 超过网格末端时原 op 按带宽外推，逐次查价不同，不比。
pub fn check_launches(context: &str, compiled: &CompiledProgram, batch: &IterationBatch, evaluated: &Evaluated, bridge: Option<&PerfApiBridge>) {
    const ELEMENTWISE_GRID_EDGE: u64 = 65_536;
    let launches = compiled.slot_launches(batch);
    let summed = bridge.map(|bridge| mixed_durations(compiled, batch, bridge, |_| 0.0));
    for (index, slot) in compiled.tree().slots.iter().enumerate() {
        let time = evaluated.slots[index].m.time_ms;
        assert_eq!(launches[index].is_some(), time > 0.0, "{context} {}: 报告发射 {}，时间 {time}", slot.name, launches[index].is_some());
        let Some(launched) = &launches[index] else { continue };
        let json = |input: &SlotInput| serde_json::to_value(input).unwrap();
        let recorded = json(&evaluated.inputs[index]);
        if let [only] = &launched.inputs[..] {
            assert_eq!(json(only), recorded, "{context} {}", slot.name);
        }
        let past_grid = slot.kind == "elementwise" && recorded["num_tokens"].as_u64().unwrap() > ELEMENTWISE_GRID_EDGE;
        if let Some(summed) = summed.as_ref().filter(|_| !past_grid) {
            assert_eq!(summed.slots[index].m.time_ms, time, "{context} {}: 逐次查价的和", slot.name);
        }
    }
}
