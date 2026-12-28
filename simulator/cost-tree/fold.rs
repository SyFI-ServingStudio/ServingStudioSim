//! Bottom-up evaluation. [`combine`] is the only rule for a node's value from its children, [`contention_divisor`] the
//! only divisor, [`crate::node::StreamContention::window`] the only contention formula; [`aggregate`] (one backward pass over the array, no recursion or allocation) and
//! [`subtree_value`] (recursion over one subtree) only walk differently.
//!
//! The caller chooses the value type ([`NodeValue`]): f32 `LeafMetrics` in the simulator; integer nanoseconds, f64 or
//! several f64 at once in the analyzer.

use crate::node::{ContentionRule, FlatCostNode, StreamContention};

/// How a `Max` over ranks folds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankFold {
    /// Wall time: the slowest rank.
    Slowest,
    /// What if the load were balanced: the average over ranks. `Parallel` stays (its children do different work).
    Balanced,
}

/// What the slowest of the children running together is divided by; `busy` counts children with time above 0. `Max`
/// (ranks) always divides by its overlap. `Parallel` (streams on one GPU) does so only under the rules of older logs;
/// now see [`contention_of`].
#[inline]
pub fn contention_divisor(node: &FlatCostNode, rule: ContentionRule, busy: u32) -> f32 {
    match node {
        FlatCostNode::Parallel { .. } if busy < 2 && rule == ContentionRule::BusyStreams => 1.0,
        FlatCostNode::Parallel { .. } if rule == ContentionRule::OverlapOnly => 1.0,
        FlatCostNode::Max { overlap, .. } | FlatCostNode::Parallel { overlap, .. } => {
            overlap.max(1e-9)
        }
        FlatCostNode::Leaf(_) | FlatCostNode::Sum { .. } | FlatCostNode::Scale { .. } => 1.0,
    }
}

/// The contention to evaluate a `Parallel` with, if it has any under this rule.
#[inline]
pub(crate) fn contention_of(
    node: &FlatCostNode,
    rule: ContentionRule,
) -> Option<&StreamContention> {
    match node {
        FlatCostNode::Parallel { contention, .. } if rule == ContentionRule::OverlapOnly => {
            contention.as_ref()
        }
        _ => None,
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

/// A duration: milliseconds as f32 or f64, nanoseconds as i64.
pub trait Duration: Copy + PartialOrd {
    const ZERO: Self;
    fn longer(self, other: Self) -> Self;
    fn over(self, divisor: f32) -> Self;
    fn to_ms(self) -> f64;
    fn from_ms(ms: f64) -> Self;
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
    #[inline]
    fn to_ms(self) -> f64 {
        f64::from(self)
    }
    #[inline]
    fn from_ms(ms: f64) -> f32 {
        ms as f32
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
    #[inline]
    fn to_ms(self) -> f64 {
        self
    }
    #[inline]
    fn from_ms(ms: f64) -> f64 {
        ms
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
    #[inline]
    fn to_ms(self) -> f64 {
        self as f64 / 1e6
    }
    #[inline]
    fn from_ms(ms: f64) -> i64 {
        (ms * 1e6).round() as i64
    }
}

/// The children running together: the slowest before the last, the last (a `Parallel`'s default stream), and how many
/// have work.
#[derive(Clone, Copy, Debug)]
pub struct Slowest<T> {
    before_last: T,
    last: T,
    busy: u32,
}

impl<T: Duration> Slowest<T> {
    pub const NONE: Slowest<T> = Slowest {
        before_last: T::ZERO,
        last: T::ZERO,
        busy: 0,
    };

    #[inline]
    pub fn observe(&mut self, time: T) {
        self.before_last = self.before_last.longer(self.last);
        self.last = time;
        self.busy += u32::from(time > T::ZERO);
    }

    /// Wall time after contention.
    #[inline]
    pub fn wallclock(self, node: &FlatCostNode, rule: ContentionRule) -> T {
        if let Some(contention) = contention_of(node, rule) {
            let window = contention.window(self.before_last.to_ms(), self.last.to_ms());
            return T::from_ms(window.wall_ms);
        }
        self.before_last
            .longer(self.last)
            .over(contention_divisor(node, rule, self.busy))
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

    fn evaluate(nodes: &[FlatCostNode], times: &[f64], rule: ContentionRule) -> f64 {
        let by_pass = aggregate(
            nodes,
            0,
            rule,
            RankFold::Slowest,
            |slot| times[slot],
            &mut Vec::new(),
        );
        assert_eq!(by_pass, subtree_value(nodes, 0, rule, &|slot| times[slot]));
        by_pass
    }

    /// A `Parallel` of leaves as older logs hold it.
    fn parallel_with_overlap(leaves: usize) -> Vec<FlatCostNode> {
        let parallel = FlatCostNode::Parallel {
            overlap: 0.5,
            contention: None,
            children: 1..1 + leaves,
        };
        std::iter::once(parallel)
            .chain((0..leaves).map(FlatCostNode::Leaf))
            .collect()
    }

    #[test]
    fn older_rules_divide_the_whole_window() {
        let two = |times: [f64; 2], rule| evaluate(&parallel_with_overlap(2), &times, rule);
        assert_eq!(two([4.0, 6.0], ContentionRule::BusyStreams), 12.0);
        assert_eq!(two([0.0, 6.0], ContentionRule::BusyStreams), 6.0);
        assert_eq!(two([0.0, 6.0], ContentionRule::AlwaysDivide), 12.0);
        let three = evaluate(
            &parallel_with_overlap(3),
            &[0.0, 6.0, 1.0],
            ContentionRule::BusyStreams,
        );
        assert_eq!(three, 12.0);
    }

    fn contended(times: &[f64], async_slowdowns: &'static [(f32, f32)]) -> f64 {
        let (nodes, _) = CostNode::Parallel {
            contention: Some(StreamContention {
                main_slowdown: 1.25,
                async_slowdowns: async_slowdowns.into(),
            }),
            children: (0..times.len()).map(CostNode::Leaf).collect(),
        }
        .flatten();
        let wall = evaluate(&nodes, times, ContentionRule::CURRENT);
        let ns: Vec<i64> = times.iter().map(|ms| (ms * 1e6) as i64).collect();
        let in_ns = subtree_value(&nodes, 0, ContentionRule::CURRENT, &|slot| ns[slot]);
        assert_eq!(in_ns, (wall * 1e6).round() as i64);
        wall
    }

    #[test]
    fn contention_slows_only_the_overlap() {
        const TWICE: &[(f32, f32)] = &[(0.0, 2.0)];
        // Async: 20 of work takes 40. Main does 40 / 1.25 = 32 meanwhile and the other 68 at its original speed.
        assert_eq!(contended(&[20.0, 100.0], TWICE), 108.0);
        // Main first: 20 takes 25, async does 12.5 meanwhile.
        assert_eq!(contended(&[100.0, 20.0], TWICE), 112.5);
        // One side idle: nothing contends.
        assert_eq!(contended(&[0.0, 100.0], TWICE), 100.0);
        assert_eq!(contended(&[100.0, 0.0], TWICE), 100.0);
        // Several async branches count as the longest one.
        assert_eq!(contended(&[20.0, 5.0, 100.0], TWICE), 108.0);
    }

    #[test]
    fn async_slowdown_follows_the_main_branch() {
        const TABLE: &[(f32, f32)] = &[(100.0, 1.0), (200.0, 3.0)];
        // The default stream gains 0.2 of the slowed async time: 20 × 1, 20 × 2 and 20 × 3.
        assert_eq!(contended(&[20.0, 50.0], TABLE), 54.0);
        assert_eq!(contended(&[20.0, 150.0], TABLE), 158.0);
        assert_eq!(contended(&[20.0, 300.0], TABLE), 312.0);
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

    /// What cannot be evaluated is refused where the tree is built, not in the middle of a run.
    #[test]
    fn invalid_nodes_do_not_flatten() {
        use crate::node::CostNode;
        let leaf = || vec![CostNode::Leaf(0)];
        let contention = |main_slowdown, curve: &'static [(f32, f32)]| Some(StreamContention { main_slowdown, async_slowdowns: curve.into() });
        let flattens = |node: CostNode| std::panic::catch_unwind(|| node.flatten()).is_ok();
        assert!(flattens(CostNode::Max { overlap: 0.5, children: leaf() }));
        assert!(!flattens(CostNode::Max { overlap: 0.0, children: leaf() }));
        assert!(!flattens(CostNode::Max { overlap: 1.0, children: vec![] }));
        assert!(!flattens(CostNode::Parallel { contention: None, children: vec![] }));
        assert!(flattens(CostNode::Parallel { contention: contention(1.1, &[(1.0, 1.2), (2.0, 1.1)]), children: leaf() }));
        for invalid in [contention(0.0, &[(1.0, 1.2)]), contention(1.1, &[]), contention(1.1, &[(2.0, 1.1), (1.0, 1.2)]), contention(1.1, &[(1.0, f32::NAN)])] {
            assert!(!flattens(CostNode::Parallel { contention: invalid, children: leaf() }));
        }
    }
}
