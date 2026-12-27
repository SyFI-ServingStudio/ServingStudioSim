//! 自底向上求值。[`combine`] 是一个节点由它的孩子算出来的唯一规则，[`contention_divisor`] 是争用规则的唯一实现；
//! [`aggregate`]（整个数组反向走一遍，不递归不分配）和 [`subtree_value`]（只递归一棵子树）只是两种走法。
//!
//! 值的类型由调用方定（[`NodeValue`]）：simulator 是 f32 的 `LeafMetrics`，analyzer 是整数纳秒、f64 或一次几份的 f64。

use crate::node::{ContentionRule, FlatCostNode};

/// 各 rank 的 `Max` 怎么折。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankFold {
    /// 墙钟：最慢的 rank。
    Slowest,
    /// 负载均衡的假想：各 rank 平分，取平均。`Parallel` 不受影响（孩子是不同的活，没有可均衡的）。
    Balanced,
}

/// 同时跑的几个孩子，最慢的那个再除以多少。`busy` 是时间大于 0 的孩子数。
/// `Max`（rank）总是除以它的 overlap；`Parallel`（同一块 GPU 上的 stream）至少两个孩子有活才除，没有活的 stream 不和谁争。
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

/// [`RankFold::Balanced`]：各 rank 的时间之和除以多少（rank 数 × overlap）。
#[inline]
pub(crate) fn balanced_divisor(
    node: &FlatCostNode,
    rule: ContentionRule,
    rank_count: usize,
) -> f64 {
    rank_count.max(1) as f64 * f64::from(contention_divisor(node, rule, rank_count as u32))
}

/// 一个时长。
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

/// 整数纳秒。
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

/// 同时跑的孩子里最慢的时长，和有活的孩子数。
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

    /// 争用之后的墙钟。
    #[inline]
    pub fn wallclock(self, node: &FlatCostNode, rule: ContentionRule) -> T {
        self.time.over(contention_divisor(node, rule, self.busy))
    }
}

/// 树上流动的值：至少有时间，也可以带着工作量（只相加，INV-4）或一次几份。
pub trait NodeValue: Copy {
    /// 求 `Max` / `Parallel` 时每份时间的 [`Slowest`]。
    type Slowest: Copy;
    const ZERO: Self;
    const NONE_RUNNING: Self::Slowest;

    /// 各字段相加。
    fn add(&mut self, child: Self);
    /// 各字段乘 n。
    fn repeat(&mut self, n: u32);
    /// 把孩子的时间记进 slowest。
    fn observe(slowest: &mut Self::Slowest, child: &Self);
    /// 把（已经相加的）时间换成同时跑的墙钟；工作量不动。
    fn set_wallclock(&mut self, slowest: Self::Slowest, node: &FlatCostNode, rule: ContentionRule);
    /// 把（已经相加的）时间除以 divisor；工作量不动。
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

/// 一次求 R 份互相独立的时间（analyzer 的各档）。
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

/// 一个复合节点的值，由它的孩子算出。
#[inline(always)]
fn combine<V: NodeValue>(
    node: &FlatCostNode,
    rule: ContentionRule,
    ranks: RankFold,
    children: impl ExactSizeIterator<Item = V>,
) -> V {
    let mut total = V::ZERO;
    match node {
        FlatCostNode::Leaf(_) => unreachable!("叶子没有孩子"),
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

/// 反向走一遍 `nodes[root..]`，把每个节点的值写进 `values`（同下标），返回 `nodes[root]` 的值。父节点的下标总在孩子前面，
/// 所以走到父节点时孩子都已算好。`values` 只在树变大时分配；每个 worker 迭代都走这里（百万次）。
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

/// 只求 `root` 下面这棵子树的值，不用缓冲。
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
        // 旧日志：有没有活都除。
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
