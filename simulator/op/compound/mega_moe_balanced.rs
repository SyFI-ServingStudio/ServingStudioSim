//! The forced-balance reference of a fused EP MegaMoE call.
//!
//! The launch synchronizes the EP group inside one kernel, so its time is the
//! busiest rank's and routing imbalance never shows as a `Max` over ranks in
//! the CostTree. [`MegaMoeBalancedReference`] prices the same call under
//! forced-balance routing ([`MegaMoeKernelConfig::with_balanced_routing`]:
//! every token's `top_k` slots drawn uniformly over all physical slots, same
//! total routed rows) and reports what the routed call spends above it as the
//! leaf's [`LeafMetrics::routing_imbalance_ms`], logging the balanced call's
//! FLOPs and bytes in its place. The Analyzer's Balanced rung removes that
//! time the way it removes rank stragglers.
//!
//! Because the reference is uniform over every slot, the excess covers both
//! the cross-rank imbalance (the busiest rank's rows above the mean) and the
//! skew among one rank's own experts (hot experts' extra M blocks, cold ones'
//! idle weights): at EP1 it is the within-rank skew alone.

use std::sync::Arc;

use kernel::kernels::{MegaMoeKernel, MegaMoeKernelConfig, MegaMoeKernelInput};
use kernel::{BuildError, CoverageFlags, LeafMetrics, PerfApiBridge};

/// The call under forced-balance routing; `None` when the routed configs
/// already route that way, so such a run logs exactly what it did.
pub struct MegaMoeBalancedReference(Option<Arc<MegaMoeKernel>>);

impl MegaMoeBalancedReference {
    /// One reference for configs that differ only in demand and placement
    /// (the layers of one folded body), built under the routed op's `name` so
    /// a backend override for the role reaches it too.
    pub fn build<'a>(
        name: &str,
        configs: impl IntoIterator<Item = &'a MegaMoeKernelConfig>,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let mut configs = configs.into_iter();
        let first = configs.next().expect("a reference needs a routed config");
        let reference = first.with_balanced_routing();
        let already_balanced = std::iter::once(first)
            .chain(configs)
            .all(|config| config.placement == reference.placement);
        if already_balanced {
            return Ok(Self(None));
        }
        Ok(Self(Some(Arc::new(MegaMoeKernel::build(
            name.to_string(),
            reference,
            bridge,
        )?))))
    }

    /// Compare a routed leaf priced at `input` with the reference.
    pub fn apply(&self, routed: &mut LeafMetrics, input: &MegaMoeKernelInput) {
        if let Some(balanced) = &self.0 {
            with_balanced_reference(routed, balanced.eval(input));
        }
    }
}

/// Report a routed call's time above its balanced reference. When the
/// reference is no faster (a skewed router can touch fewer experts and read
/// fewer weights), routing cost nothing and the leaf is left as priced.
/// A reference without data says nothing about routing, and must not spoil the
/// price of the call it only explains.
fn with_balanced_reference(routed: &mut LeafMetrics, balanced: LeafMetrics) {
    if balanced.coverage.contains(CoverageFlags::NO_COVERAGE) {
        return;
    }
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
    use kernel::{CoverageFlags, LeafMetrics, Metrics4};
    use crate::compound::mega_moe_balanced::with_balanced_reference;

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

    #[test]
    fn a_reference_without_data_leaves_the_routed_price() {
        let mut routed = leaf(2.0, 30.0, 40.0);
        with_balanced_reference(&mut routed, LeafMetrics::MISS);
        assert_eq!((routed.m.time_ms, routed.m.flops, routed.m.bytes), (2.0, 30.0, 40.0));
        assert_eq!(routed.routing_imbalance_ms, 0.0);
        assert!(routed.coverage.is_empty());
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
