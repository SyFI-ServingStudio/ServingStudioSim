//! 自顶向下归因：总时间由哪些叶子占着。先按 [`crate::fold`] 求出每个节点的值，再把权重从根往下推：`Sum` 原样给每个孩子，
//! `Scale{n}` 乘 n，`Max` / `Parallel` 只给占着关键路径的（最慢的）孩子，并除以同一个争用除数。叶子的贡献 = 权重 × 自己的值，
//! 各叶子的贡献之和等于总时间。

use crate::fold::{aggregate, balanced_divisor, contention_divisor, RankFold};
use crate::node::{ContentionRule, FlatCostNode};

/// 几个孩子一样慢时，关键路径归谁。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TieBreak {
    /// 平分。相差不超过 [`TIE_TOLERANCE`] 算一样慢（同样的数按不同顺序相加会差最后几位）。
    Split,
    /// 归第一个（下标最小的）。analyzer 的对齐视图用：各 EP rank 完全对称时固定看 rank 0 的 slot。
    First,
}

/// 相对误差；最慢的时间不到 1 时按绝对误差算。
pub const TIE_TOLERANCE: f64 = 1e-9;

/// 把 weight 分给一组候选：最慢的拿全部，并列时按 ties。`give(序号, 权重)` 只对拿到的调用。
#[inline]
pub(crate) fn split_to_slowest(
    times: impl Iterator<Item = f64> + Clone,
    weight: f64,
    ties: TieBreak,
    mut give: impl FnMut(usize, f64),
) {
    let slowest = times.clone().fold(0.0_f64, f64::max);
    if ties == TieBreak::First {
        if let Some(position) = times.clone().position(|time| time == slowest) {
            give(position, weight);
        }
        return;
    }
    let tolerance = TIE_TOLERANCE * slowest.max(1.0);
    let ties_for_slowest = move |time: f64| (time - slowest).abs() <= tolerance;
    let count = times.clone().filter(|time| ties_for_slowest(*time)).count();
    for (position, _) in times
        .enumerate()
        .filter(|(_, time)| ties_for_slowest(*time))
    {
        give(position, weight / count as f64);
    }
}

/// 归因用的缓冲，一次做 R 份互相独立的归因。反复用同一个，只在树变大时分配。
#[derive(Clone, Debug, Default)]
pub struct Attribution<const R: usize> {
    pub(crate) values: Vec<[f64; R]>,
    pub(crate) weights: Vec<[f64; R]>,
}

impl<const R: usize> Attribution<R> {
    /// 求 `nodes[root]` 这棵子树的值（乘 scale），并归因：对每个叶子调用 `visit(slot, 贡献)`，不在关键路径上的贡献是 0
    /// （子树之外的叶子也会以 0 调到）。返回值等于各贡献之和。
    #[allow(clippy::too_many_arguments)]
    pub fn attribute(
        &mut self,
        nodes: &[FlatCostNode],
        root: usize,
        rule: ContentionRule,
        ranks: RankFold,
        ties: TieBreak,
        scale: f64,
        leaf: impl Fn(usize) -> [f64; R],
        visit: impl FnMut(usize, [f64; R]),
    ) -> [f64; R] {
        if nodes.is_empty() {
            return [0.0; R];
        }
        let value = aggregate(nodes, root, rule, ranks, leaf, &mut self.values);
        self.clear_weights(nodes.len());
        self.weights[root] = [scale; R];
        self.push_down(nodes, root, rule, ranks, ties, visit);
        value.map(|value| value * scale)
    }

    pub(crate) fn clear_weights(&mut self, node_count: usize) {
        self.weights.clear();
        self.weights.resize(node_count, [0.0; R]);
    }

    /// 正向走一遍 `nodes[root..]`：每个节点的权重在走到它时已经收齐（父节点在前）。
    pub(crate) fn push_down(
        &mut self,
        nodes: &[FlatCostNode],
        root: usize,
        rule: ContentionRule,
        ranks: RankFold,
        ties: TieBreak,
        mut visit: impl FnMut(usize, [f64; R]),
    ) {
        for (index, node) in nodes.iter().enumerate().skip(root) {
            let weight = self.weights[index];
            if let FlatCostNode::Leaf(slot) = node {
                let value = self.values[index];
                visit(*slot, std::array::from_fn(|r| weight[r] * value[r]));
                continue;
            }
            if weight == [0.0; R] {
                continue;
            }
            let children = node.children();
            // 每个孩子拿到同样的权重（乘、除）：串行的、重复的，和取平均的 rank。
            let share = match node {
                FlatCostNode::Sum { .. } => Some((1.0, 1.0)),
                FlatCostNode::Scale { n, .. } => Some((f64::from(*n), 1.0)),
                FlatCostNode::Max { .. } if ranks == RankFold::Balanced => {
                    Some((1.0, balanced_divisor(node, rule, children.len())))
                }
                _ => None,
            };
            if let Some((times, divisor)) = share {
                for child in &mut self.weights[children] {
                    (0..R).for_each(|r| child[r] += weight[r] * times / divisor);
                }
                continue;
            }
            for r in 0..R {
                let times = self.values[children.clone()].iter().map(|value| value[r]);
                let busy = times.clone().filter(|time| *time > 0.0).count() as u32;
                let contended = weight[r] / f64::from(contention_divisor(node, rule, busy));
                split_to_slowest(times, contended, ties, |position, given| {
                    self.weights[children.start + position][r] += given;
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::CostNode;

    fn contributions(
        root: &CostNode,
        times: &[f64],
        ranks: RankFold,
        ties: TieBreak,
    ) -> (f64, Vec<f64>) {
        let (nodes, _) = root.flatten();
        let mut by_slot = vec![0.0; times.len()];
        let [total] = Attribution::<1>::default().attribute(
            &nodes,
            0,
            ContentionRule::CURRENT,
            ranks,
            ties,
            1.0,
            |slot| [times[slot]],
            |slot, [value]| by_slot[slot] += value,
        );
        assert!((by_slot.iter().sum::<f64>() - total).abs() < 1e-9 * total.max(1.0));
        (total, by_slot)
    }

    #[test]
    fn ties_split_or_go_to_the_first_child() {
        let root = CostNode::Max {
            overlap: 1.0,
            children: vec![CostNode::Leaf(0), CostNode::Leaf(1), CostNode::Leaf(2)],
        };
        let times = [5.0, 5.0, 1.0];
        assert_eq!(
            contributions(&root, &times, RankFold::Slowest, TieBreak::Split),
            (5.0, vec![2.5, 2.5, 0.0])
        );
        assert_eq!(
            contributions(&root, &times, RankFold::Slowest, TieBreak::First),
            (5.0, vec![5.0, 0.0, 0.0])
        );
    }

    #[test]
    fn contention_is_attributed_to_the_slowest_stream() {
        // Scale{2}(Parallel{0.5}(a, Sum(b, c)))
        let root = CostNode::Scale {
            n: 2,
            child: Box::new(CostNode::Parallel {
                overlap: 0.5,
                children: vec![
                    CostNode::Leaf(0),
                    CostNode::Sum(vec![CostNode::Leaf(1), CostNode::Leaf(2)]),
                ],
            }),
        };
        assert_eq!(
            contributions(&root, &[2.0, 1.0, 3.0], RankFold::Slowest, TieBreak::Split),
            (16.0, vec![0.0, 4.0, 12.0])
        );
        assert_eq!(
            contributions(&root, &[0.0, 1.0, 3.0], RankFold::Slowest, TieBreak::Split),
            (8.0, vec![0.0, 2.0, 6.0])
        );
    }
}
