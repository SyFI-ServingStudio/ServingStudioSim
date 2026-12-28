//! Bottom-up evaluation. [`combine`] is the only rule for a node's value from its children, [`contention_divisor`] the
//! only contention rule; [`aggregate`] (one backward pass over the array, no recursion or allocation) and
//! [`subtree_value`] (recursion over one subtree) only walk differently.
//!
//! The caller chooses the value type ([`NodeValue`]): f32 `LeafMetrics` in the simulator; integer nanoseconds, f64 or
//! several f64 at once in the analyzer.

use crate::node::{ContentionRule, FlatCostNode};

/// How a `Max` over ranks folds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankFold {
    /// Wall time: the slowest rank.
    Slowest,
    /// What if the load were balanced: the average over ranks. `Parallel` stays (its children do different work).
    Balanced,
}

/// What the slowest of the children running together is divided by; `busy` counts children with time above 0. `Max`
/// (ranks) always divides by its overlap; `Parallel` (streams on one GPU) only if two children have work, since an idle
/// stream contends with none.
#[inline]
pub fn contention_divisor(node: &FlatCostNode, rule: ContentionRule, busy: u32) -> f32 {
    match node {
        FlatCostNode::Parallel { .. } if busy < 2 && rule == ContentionRule::BusyStreams => 1.0,
        FlatCostNode::Max { overlap, .. } | FlatCostNode::Parallel { overlap, .. } => {
            overlap.max(1e-9)
        }
        FlatCostNode::Leaf(_) | FlatCostNode::Sum { .. } | FlatCostNode::Scale { .. } => 1.0,
    }
}

/// [`RankFold::Balanced`]: the divisor of the ranks' summed time (rank count × overlap).
#[inline]
pub(crate) fn balanced_divisor(
    node: &FlatCostNode,
    rule: ContentionRule,
    rank_count: usize,
) -> f64 {
    rank_count.max(1) as f64 * f64::from(contention_divisor(node, rule, rank_count as u32))
}

/// A duration.
pub trait Duration: Copy + PartialOrd {
    const ZERO: Self;
    fn longer(self, other: Self) -> Self;
    fn over(self, divisor: f32) -> Self;
}

impl Duration for f32 {
    const ZERO: f32 = 0.0;
    #[inline]
    fn longer(self, other: f32) -> f32 {
        self.max(other)
    }
    #[inline]
    fn over(self, divisor: f32) -> f32 {
        self / divisor
    }
}

impl Duration for f64 {
    const ZERO: f64 = 0.0;
    #[inline]
    fn longer(self, other: f64) -> f64 {
        self.max(other)
    }
    #[inline]
    fn over(self, divisor: f32) -> f64 {
        self / f64::from(divisor)
    }
}

/// Integer nanoseconds.
impl Duration for i64 {
    const ZERO: i64 = 0;
    #[inline]
    fn longer(self, other: i64) -> i64 {
        self.max(other)
    }
    #[inline]
    fn over(self, divisor: f32) -> i64 {
        (self as f64 / f64::from(divisor)).round() as i64
    }
}

/// The slowest of the children running together, and how many have work.
#[derive(Clone, Copy, Debug)]
pub struct Slowest<T> {
    time: T,
    busy: u32,
}

impl<T: Duration> Slowest<T> {
    pub const NONE: Slowest<T> = Slowest {
        time: T::ZERO,
        busy: 0,
    };

    #[inline]
    pub fn observe(&mut self, time: T) {
        self.time = self.time.longer(time);
        self.busy += u32::from(time > T::ZERO);
    }

    /// Wall time after contention.
    #[inline]
    pub fn wallclock(self, node: &FlatCostNode, rule: ContentionRule) -> T {
        self.time.over(contention_divisor(node, rule, self.busy))
    }
}

/// A value on the tree: a time, possibly with work (which only adds up, INV-4) or several at once.
pub trait NodeValue: Copy {
    /// The [`Slowest`] of each time, for `Max` / `Parallel`.
    type Slowest: Copy;
    const ZERO: Self;
    const NONE_RUNNING: Self::Slowest;

    /// Adds every field.
    fn add(&mut self, child: Self);
    /// Multiplies every field by n.
    fn repeat(&mut self, n: u32);
    /// Counts a child's time in slowest.
    fn observe(slowest: &mut Self::Slowest, child: &Self);
    /// Replaces the summed time by the wall time of running together; work stays.
    fn set_wallclock(&mut self, slowest: Self::Slowest, node: &FlatCostNode, rule: ContentionRule);
    /// Divides the summed time by divisor; work stays.
    fn divide_time(&mut self, divisor: f64);
}

macro_rules! duration_is_node_value {
    ($type:ty, $from_count:expr, $divide:expr) => {
        impl NodeValue for $type {
            type Slowest = Slowest<$type>;
            const ZERO: $type = <$type as Duration>::ZERO;
            const NONE_RUNNING: Slowest<$type> = Slowest::NONE;

            #[inline]
            fn add(&mut self, child: $type) {
                *self += child;
            }
            #[inline]
            fn repeat(&mut self, n: u32) {
                *self *= $from_count(n);
            }
            #[inline]
            fn observe(slowest: &mut Slowest<$type>, child: &$type) {
                slowest.observe(*child);
            }
            #[inline]
            fn set_wallclock(
                &mut self,
                slowest: Slowest<$type>,
                node: &FlatCostNode,
                rule: ContentionRule,
            ) {
                *self = slowest.wallclock(node, rule);
            }
            #[inline]
            fn divide_time(&mut self, divisor: f64) {
                *self = $divide(*self, divisor);
            }
        }
    };
}
duration_is_node_value!(
    i64,
    i64::from,
    |time: i64, divisor: f64| (time as f64 / divisor).round() as i64
);
duration_is_node_value!(f64, f64::from, |time: f64, divisor: f64| time / divisor);

/// R independent times at once (the analyzer's variants).
impl<const R: usize> NodeValue for [f64; R] {
    type Slowest = [Slowest<f64>; R];
    const ZERO: Self = [0.0; R];
    const NONE_RUNNING: Self::Slowest = [Slowest::NONE; R];

    #[inline]
    fn add(&mut self, child: Self) {
        self.iter_mut()
            .zip(child)
            .for_each(|(sum, value)| *sum += value);
    }
    #[inline]
    fn repeat(&mut self, n: u32) {
        self.iter_mut().for_each(|value| *value *= f64::from(n));
    }
    #[inline]
    fn observe(slowest: &mut Self::Slowest, child: &Self) {
        slowest
            .iter_mut()
            .zip(child)
            .for_each(|(slowest, value)| slowest.observe(*value));
    }
    #[inline]
    fn set_wallclock(&mut self, slowest: Self::Slowest, node: &FlatCostNode, rule: ContentionRule) {
        self.iter_mut()
            .zip(slowest)
            .for_each(|(value, slowest)| *value = slowest.wallclock(node, rule));
    }
    #[inline]
    fn divide_time(&mut self, divisor: f64) {
        self.iter_mut().for_each(|value| *value /= divisor);
    }
}

/// A composite node's value from its children.
#[inline(always)]
fn combine<V: NodeValue>(
    node: &FlatCostNode,
    rule: ContentionRule,
    ranks: RankFold,
    children: impl ExactSizeIterator<Item = V>,
) -> V {
    let mut total = V::ZERO;
    match node {
        FlatCostNode::Leaf(_) => unreachable!("a leaf has no children"),
        FlatCostNode::Sum { .. } => children.for_each(|child| total.add(child)),
        FlatCostNode::Scale { n, .. } => {
            children.for_each(|child| total.add(child));
            total.repeat(*n);
        }
        FlatCostNode::Max { .. } if ranks == RankFold::Balanced => {
            let rank_count = children.len();
            children.for_each(|child| total.add(child));
            total.divide_time(balanced_divisor(node, rule, rank_count));
        }
        FlatCostNode::Max { .. } | FlatCostNode::Parallel { .. } => {
            let mut slowest = V::NONE_RUNNING;
            for child in children {
                V::observe(&mut slowest, &child);
                total.add(child);
            }
            total.set_wallclock(slowest, node, rule);
        }
    }
    total
}

/// One backward pass over `nodes[root..]`: writes each node's value into `values` (same index) and returns
/// `nodes[root]`'s. Parents have lower indices, so children are ready first. `values` allocates only when the tree
/// grows; every worker iteration comes through here (millions).
#[inline]
pub fn aggregate<V: NodeValue>(
    nodes: &[FlatCostNode],
    root: usize,
    rule: ContentionRule,
    ranks: RankFold,
    leaf: impl Fn(usize) -> V,
    values: &mut Vec<V>,
) -> V {
    if nodes.is_empty() {
        return V::ZERO;
    }
    if values.len() < nodes.len() {
        values.resize(nodes.len(), V::ZERO);
    }
    for (index, node) in nodes.iter().enumerate().skip(root).rev() {
        let value = match node {
            FlatCostNode::Leaf(slot) => leaf(*slot),
            FlatCostNode::Sum { children }
            | FlatCostNode::Max { children, .. }
            | FlatCostNode::Parallel { children, .. }
            | FlatCostNode::Scale { children, .. } => {
                combine(node, rule, ranks, values[children.clone()].iter().copied())
            }
        };
        values[index] = value;
    }
    values[root]
}

/// The value of the subtree under `root` alone, without a buffer.
pub fn subtree_value<V: NodeValue>(
    nodes: &[FlatCostNode],
    root: usize,
    rule: ContentionRule,
    leaf: &impl Fn(usize) -> V,
) -> V {
    match &nodes[root] {
        FlatCostNode::Leaf(slot) => leaf(*slot),
        node => combine(
            node,
            rule,
            RankFold::Slowest,
            node.children()
                .map(|child| subtree_value(nodes, child, rule, leaf)),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::CostNode;

    fn parallel(times: &[f64], overlap: f32, rule: ContentionRule) -> f64 {
        let children = (0..times.len()).map(CostNode::Leaf).collect();
        let (nodes, _) = CostNode::Parallel { overlap, children }.flatten();
        let by_pass = aggregate(
            &nodes,
            0,
            rule,
            RankFold::Slowest,
            |slot| times[slot],
            &mut Vec::new(),
        );
        assert_eq!(by_pass, subtree_value(&nodes, 0, rule, &|slot| times[slot]));
        by_pass
    }

    #[test]
    fn parallel_divides_only_when_two_children_are_busy() {
        assert_eq!(
            parallel(&[4.0, 6.0], 0.5, ContentionRule::BusyStreams),
            12.0
        );
        assert_eq!(parallel(&[0.0, 6.0], 0.5, ContentionRule::BusyStreams), 6.0);
        assert_eq!(
            parallel(&[0.0, 6.0, 1.0], 0.5, ContentionRule::BusyStreams),
            12.0
        );
        // Older logs divide whether or not there is work.
        assert_eq!(
            parallel(&[0.0, 6.0], 0.5, ContentionRule::AlwaysDivide),
            12.0
        );
    }

    #[test]
    fn max_always_divides_and_balanced_takes_the_mean() {
        let children = vec![CostNode::Leaf(0), CostNode::Leaf(1)];
        let (nodes, _) = CostNode::Max {
            overlap: 0.5,
            children,
        }
        .flatten();
        let times = [0.0, 6.0];
        let value = |ranks| {
            aggregate(
                &nodes,
                0,
                ContentionRule::CURRENT,
                ranks,
                |slot| times[slot],
                &mut Vec::new(),
            )
        };
        assert_eq!(value(RankFold::Slowest), 12.0);
        assert_eq!(value(RankFold::Balanced), 6.0);
    }
}
