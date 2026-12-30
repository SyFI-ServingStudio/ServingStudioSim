//! Optional per-deployment corrections to measured times. The simulator
//! still reports the original inputs, work and bytes for each launch.

use anyhow::{ensure, Result};
use kernel::LeafMetrics;
use language::compile::CompiledProgram;

use super::UnisonErgoModel;

pub(super) struct Calibration {
    nccl: f32,
    prefill: f32,
}

impl Calibration {
    pub(super) fn new(nccl: Option<f64>, prefill: Option<f64>) -> Result<Self> {
        let factor = |name: &str, value: Option<f64>| -> Result<f32> {
            let scale = value.unwrap_or(1.0) as f32;
            ensure!(
                scale.is_finite() && scale > 0.,
                "{name} must be finite and positive"
            );
            Ok(scale)
        };
        Ok(Self {
            nccl: factor("nccl_allreduce_time_scale", nccl)?,
            prefill: factor("prefill_attn_time_scale", prefill)?,
        })
    }

    pub(super) fn slots(&self, program: &CompiledProgram) -> Vec<(usize, f32)> {
        program
            .tree()
            .slots
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| {
                let factor = match slot.kind.as_str() {
                    "paged_attn_batch_prefill" => self.prefill,
                    // The draft names its NCCL fallback *_large. Logits exchanges
                    // priced as all-reduces are a different collective.
                    "all_reduce"
                        if slot.name.ends_with(".nccl")
                            || slot.name.ends_with("_all_reduce_large")
                            || slot.name.ends_with("_all_reduce") =>
                    {
                        self.nccl
                    }
                    _ => return None,
                };
                (factor != 1.0).then_some((index, factor))
            })
            .collect()
    }
}

impl UnisonErgoModel {
    pub(super) fn calibrated_total(
        &self,
        total: LeafMetrics,
        slots: &mut [LeafMetrics],
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        if self.calibration.is_empty() {
            return total;
        }
        for &(slot, scale) in &self.calibration {
            slots[slot].m.time_ms *= scale;
            slots[slot].m.energy_j *= scale;
        }
        self.forward.aggregate(slots, scratch)
    }
}
