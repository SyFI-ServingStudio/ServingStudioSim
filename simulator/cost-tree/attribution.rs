//! Top-down attribution: which leaves the total time is spent in. [`crate::fold`] gives every node's value, then
//! weights go down from the root: `Sum` passes its weight to every child, `Scale{n}` times n, and `Max` / `Parallel`
//! only to the child on the critical path (the slowest), divided by the same divisor. In a `Parallel` with contention the
//! last to end gets the full weight and the other side the time it adds. A leaf contributes weight × value; the
//! contributions add up to the total.

use crate::fold::{aggregate, balanced_divisor, contention_divisor, contention_of, RankFold};
use crate::node::{ContentionRule, FlatCostNode};

/// Who gets the critical path when several children are equally slow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TieBreak {
    /// Split evenly. Within [`TIE_TOLERANCE`] counts as equal: the same numbers added in another order differ in the
    /// last digits.
    Split,
    /// The first (lowest index). For the analyzer's alignment view: with symmetric EP ranks it always shows rank 0's
    /// slots.
    First,
}

/// Relative error; absolute when the slowest time is below 1.
pub const TIE_TOLERANCE: f64 = 1e-9;

/// Splits weight among candidates: the slowest gets all, ties as in ties. Calls `give(index, weight)` only for those
/// who get some.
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

/// Buffers for R independent attributions at once. Reuse one: it allocates only when the tree grows.
#[derive(Clone, Debug, Default)]
pub struct Attribution<const R: usize> {
    pub(crate) values: Vec<[f64; R]>,
    pub(crate) weights: Vec<[f64; R]>,
}

impl<const R: usize> Attribution<R> {
    /// Evaluates the subtree at `nodes[root]` (times scale) and attributes it: calls `visit(slot, contribution)` for
    /// every leaf, with 0 off the critical path (leaves outside the subtree may also get a 0). Returns the sum of the
    /// contributions.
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

    /// Walks `nodes[root..]` forward: parents come first, so a node's weight is complete when it is reached.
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
            // Every child gets the same (multiplier, divisor): serial or repeated children, and averaged ranks.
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
            if let Some(contention) = contention_of(node, rule) {
                let main = children.end - 1;
                for r in 0..R {
                    let branches = self.values[children.start..main].iter().map(|v| v[r]);
                    let longest = branches.clone().fold(0.0, f64::max);
                    let (async_weight, main_weight) =
                        contention.window(longest, self.values[main][r]).weights();
                    self.weights[main][r] += weight[r] * main_weight;
                    split_to_slowest(
                        branches,
                        weight[r] * async_weight,
                        ties,
                        |position, given| {
                            self.weights[children.start + position][r] += given;
                        },
                    );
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
    use crate::node::{CostNode, StreamContention};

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
    fn contention_is_attributed_to_the_last_to_end_and_what_slows_it() {
        // Scale{2}(Parallel(a, Sum(b, c)))
        let root = CostNode::Scale {
            n: 2,
            child: Box::new(CostNode::Parallel {
                contention: Some(StreamContention {
                    main_slowdown: 1.25,
                    async_slowdowns: vec![(0.0, 2.0)].into(),
                }),
                children: vec![
                    CostNode::Leaf(0),
                    CostNode::Sum(vec![CostNode::Leaf(1), CostNode::Leaf(2)]),
                ],
            }),
        };
        let split = |times: &[f64]| contributions(&root, times, RankFold::Slowest, TieBreak::Split);
        // The default stream ends last: 100 + 20 × 2 × (1 - 1/1.25).
        let (total, by_slot) = split(&[20.0, 40.0, 60.0]);
        assert!((total - 216.0).abs() < 1e-5);
        assert!((by_slot[0] - 16.0).abs() < 1e-5 && by_slot[1..] == [80.0, 120.0]);
        // The async stream ends last: 100 + 20 × 1.25 × (1 - 1/2).
        let (total, by_slot) = split(&[100.0, 8.0, 12.0]);
        assert!((total - 225.0).abs() < 1e-5);
        assert_eq!(by_slot, [200.0, 10.0, 15.0]);
        assert_eq!(split(&[0.0, 40.0, 60.0]), (200.0, vec![0.0, 80.0, 120.0]));
    }
}
