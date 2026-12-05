//! The DeepGEMM mega MoE of every layer a folded body stands for (L2).
//!
//! A mega MoE launch is billed by the rows each physical slot receives, and
//! every layer routes differently and is placed from its own history, so each
//! layer is its own kernel config ([`MegaMoeKernelConfig`] with that layer's
//! demand). A folded body is evaluated once per layer it stands for, so its one
//! leaf carries the mean over those layers: the step then sums every layer's
//! own busiest-rank time exactly, with no layer priced from another's routing.
//!
//! The launch synchronizes the EP group inside one kernel, so its time is the
//! busiest rank's and routing imbalance never shows as a `Max` over ranks in
//! the CostTree. The op therefore also prices the same call under
//! forced-balance routing ([`MegaMoeKernelConfig::with_balanced_routing`]:
//! uniform over the same physical slots, same total routed rows) and reports
//! what the routed call spends above it as the leaf's [`LeafMetrics::routing_imbalance_ms`], logging the balanced call's
//! FLOPs and bytes in its place. The Analyzer's Balanced rung removes that time
//! the way it removes rank stragglers.

use std::sync::Arc;

use crate::timing::kernels::{MegaMoeKernel, MegaMoeKernelInput};
use crate::timing::kernels::MegaMoeKernelConfig;
use crate::timing::{BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, Probe};

pub struct MegaMoeLayersOp {
    pub name: String,
    /// One kernel per distinct layer config, with the number of layers using it.
    kernels: Vec<(Arc<MegaMoeKernel>, u32)>,
    num_layers: u32,
    /// The call under forced-balance routing; `None` when every layer already
    /// routes that way, so such a run logs exactly what it did without it.
    balanced: Option<Arc<MegaMoeKernel>>,
}

impl MegaMoeLayersOp {
    pub fn build(
        name: String,
        layer_configs: &[MegaMoeKernelConfig],
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        assert!(!layer_configs.is_empty(), "a body stands for at least one layer");
        let mut distinct: Vec<(MegaMoeKernelConfig, u32)> = Vec::new();
        for config in layer_configs {
            match distinct.iter_mut().find(|(seen, _)| seen == config) {
                Some((_, count)) => *count += 1,
                None => distinct.push((config.clone(), 1)),
            }
        }
        // Layers differ only in their demand, so one reference serves all.
        let reference = distinct[0].0.with_balanced_routing();
        let already_balanced = distinct
            .iter()
            .all(|(config, _)| config.placement == reference.placement);
        let balanced = if already_balanced {
            None
        } else {
            Some(Arc::new(MegaMoeKernel::build(
                name.clone(),
                reference,
                bridge,
            )?))
        };
        let kernels = distinct
            .into_iter()
            .map(|(config, count)| {
                // Every layer's kernel takes the op's role name, so a backend
                // override for the role reaches all of them.
                Ok((Arc::new(MegaMoeKernel::build(name.clone(), config, bridge)?), count))
            })
            .collect::<Result<_, BuildError>>()?;
        Ok(Self {
            name,
            kernels,
            num_layers: layer_configs.len() as u32,
            balanced,
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let first = &self.kernels[0].0;
        let mut config = first.describe_config();
        if let serde_json::Value::Object(map) = &mut config {
            map.insert("layers".into(), self.num_layers.into());
            map.insert("distinct_layer_configs".into(), self.kernels.len().into());
        }
        builder.leaf(self.name.clone(), first.kind(), config)
    }

    /// The layers' mean metrics at `input`, as one leaf.
    pub fn eval(&self, input: &MegaMoeKernelInput, ev: &mut Evaluator) {
        let mut mean = LeafMetrics::ZERO;
        let scale = 1.0 / self.num_layers as f32;
        for (kernel, count) in &self.kernels {
            let leaf = kernel.eval(input);
            let w = *count as f32 * scale;
            mean.m.time_ms += leaf.m.time_ms * w;
            mean.m.flops += leaf.m.flops * w;
            mean.m.bytes += leaf.m.bytes * w;
            mean.m.energy_j += leaf.m.energy_j * w;
            mean.coverage |= leaf.coverage;
            if mean.backend_index == LeafMetrics::NO_BACKEND {
                mean.backend_index = leaf.backend_index;
            }
        }
        if let Some(balanced) = &self.balanced {
            with_balanced_reference(&mut mean, balanced.eval(input));
        }
        ev.push(mean, || input.clone().into());
    }

    /// An idle step: the leaf is pushed at zero to keep the slot walk aligned.
    pub fn eval_zero(&self, input: &MegaMoeKernelInput, ev: &mut Evaluator) {
        ev.push(LeafMetrics::ZERO, || input.clone().into());
    }
}

/// Report a routed call's time above its balanced reference. When the
/// reference is no faster (a skewed router can touch fewer experts and read
/// fewer weights), routing cost nothing and the leaf is left as priced.
fn with_balanced_reference(routed: &mut LeafMetrics, balanced: LeafMetrics) {
    let excess_ms = routed.m.time_ms - balanced.m.time_ms;
    if excess_ms > 0.0 {
        routed.routing_imbalance_ms = excess_ms;
        routed.m.flops = balanced.m.flops;
        routed.m.bytes = balanced.m.bytes;
        routed.coverage |= balanced.coverage;
    }
}

#[cfg(test)]
mod tests {
    use super::with_balanced_reference;
    use crate::timing::{CoverageFlags, LeafMetrics, Metrics4};

    fn leaf(time_ms: f32, flops: f32, bytes: f32) -> LeafMetrics {
        LeafMetrics {
            m: Metrics4 {
                time_ms,
                flops,
                bytes,
                energy_j: 1.0,
            },
            coverage: CoverageFlags::EMPTY,
            backend_index: 0,
            routing_imbalance_ms: 0.0,
        }
    }

    /// A slower routed call keeps its own time and energy, reports the excess,
    /// and carries the balanced call's work.
    #[test]
    fn slower_routed_call_reports_excess_and_balanced_work() {
        let mut routed = leaf(0.45, 9.0, 3.0);
        with_balanced_reference(&mut routed, leaf(0.42, 8.0, 2.5));
        assert_eq!(routed.m.time_ms, 0.45);
        assert!((routed.routing_imbalance_ms - 0.03).abs() < 1e-6);
        assert_eq!(
            (routed.m.flops, routed.m.bytes, routed.m.energy_j),
            (8.0, 2.5, 1.0)
        );
    }

    /// A routed call no slower than balanced is left untouched.
    #[test]
    fn faster_routed_call_is_left_as_priced() {
        let mut routed = leaf(0.40, 9.0, 3.0);
        with_balanced_reference(&mut routed, leaf(0.42, 8.0, 2.5));
        assert_eq!(routed.routing_imbalance_ms, 0.0);
        assert_eq!((routed.m.flops, routed.m.bytes), (9.0, 3.0));
    }
}
