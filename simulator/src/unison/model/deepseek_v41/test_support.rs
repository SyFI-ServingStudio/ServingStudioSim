//! How the tests compare with the goldens: rules in [`golden`](crate::unison::model::golden), with two intended differences:
//! - Inputs of slots that did not run are not compared: the golden holds a 1-row placeholder, the model the rows they would run. Slots
//!   that never run (such as the vLLM-only norms under DeepInfer) are not in the model.
//! - mega MoE compares totals: the golden has one slot per kind of layer (f32 weighted mean of their times), the model one per layer.

use crate::timing::{LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::IterationBatch;
use crate::unison::compile::CompiledProgram;
use crate::unison::model::test_support::{slot_keys, Evaluated};
use crate::unison::model::golden::Golden;
use crate::unison::trace::mixed_durations;

pub fn open_golden(name: &str) -> Golden {
    Golden::open(&format!("deepseek_v41/{name}")).ignoring_idle_slots().summing(&["mega_moe"])
}

/// A kernel that does not query the DB (structure_only) is zero even when it ran, but is marked as uncovered.
fn ran(metrics: &LeafMetrics) -> bool {
    !metrics.coverage.is_empty() || metrics.m.time_ms != 0.0 || metrics.m.flops != 0.0 || metrics.m.bytes != 0.0
}

/// The (kind, config) pairs that ran.
pub fn active_keys(evaluated: &Evaluated) -> Vec<String> {
    slot_keys(&evaluated.tree).into_iter().zip(&evaluated.slots).filter(|(_, metrics)| ran(metrics)).map(|(key, _)| key).collect()
}

/// Launches an op reports (`BuiltOp::launches_slot` / `slot_launches`) agree with eval: exactly the slots with nonzero time launch, a
/// lone launch has the recorded Input, and with a bridge their prices sum to eval's time (elementwise past its grid is extrapolated).
pub fn check_launches(context: &str, compiled: &CompiledProgram, batch: &IterationBatch, evaluated: &Evaluated, bridge: Option<&PerfApiBridge>) {
    const ELEMENTWISE_GRID_EDGE: u64 = 65_536;
    let launches = compiled.slot_launches(batch);
    let summed = bridge.map(|bridge| mixed_durations(compiled, batch, bridge, |_| 0.0));
    for (index, slot) in compiled.tree().slots.iter().enumerate() {
        let time = evaluated.slots[index].m.time_ms;
        assert_eq!(launches[index].is_some(), time > 0.0, "{context} {}: launched {}, time {time}", slot.name, launches[index].is_some());
        let Some(launched) = &launches[index] else { continue };
        let json = |input: &SlotInput| serde_json::to_value(input).unwrap();
        let recorded = &evaluated.inputs[index];
        if let [only] = &launched.inputs[..] {
            assert_eq!(&json(only), recorded, "{context} {}", slot.name);
        }
        let past_grid = slot.kind == "elementwise" && recorded["num_tokens"].as_u64().unwrap() > ELEMENTWISE_GRID_EDGE;
        if let Some(summed) = summed.as_ref().filter(|_| !past_grid) {
            assert_eq!(summed.slots[index].m.time_ms, time, "{context} {}: sum of the launches", slot.name);
        }
    }
}
