//! 对照原 arch 的比较方法（测试用）：规则见 [`golden`](crate::unison::model::golden)，两处有意的差别：
//! - 没执行的 slot 不比 Input：原 arch 给它们记 1 行的占位，DSL 记执行时会用的行数；DSL 也不建从不执行的 slot
//!   （例如 DeepInfer 下 vLLM 才有的 norm）。
//! - mega MoE：原 arch 把同类的层合成一个 slot（各层时间的 f32 加权平均），DSL 每层一个 slot，所以按 kind 比总和。

use crate::timing::{LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::IterationBatch;
use crate::unison::compile::CompiledProgram;
use crate::unison::model::arch_comparison::{slot_keys, Evaluated};
use crate::unison::model::golden::Golden;
use crate::unison::trace::mixed_durations;

pub fn open_golden(name: &str) -> Golden {
    Golden::open(&format!("deepseek_v41/{name}")).ignoring_idle_slots().summing(&["mega_moe"])
}

/// 不查库的 kernel（structure_only）执行了也是零，但标着没有覆盖。
fn ran(metrics: &LeafMetrics) -> bool {
    !metrics.coverage.is_empty() || metrics.m.time_ms != 0.0 || metrics.m.flops != 0.0 || metrics.m.bytes != 0.0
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
        let recorded = &evaluated.inputs[index];
        if let [only] = &launched.inputs[..] {
            assert_eq!(&json(only), recorded, "{context} {}", slot.name);
        }
        let past_grid = slot.kind == "elementwise" && recorded["num_tokens"].as_u64().unwrap() > ELEMENTWISE_GRID_EDGE;
        if let Some(summed) = summed.as_ref().filter(|_| !past_grid) {
            assert_eq!(summed.slots[index].m.time_ms, time, "{context} {}: 逐次查价的和", slot.name);
        }
    }
}
