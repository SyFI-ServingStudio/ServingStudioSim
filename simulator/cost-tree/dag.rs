//! DAG of blocks: a program cut at its async starts and waits, each block a cost tree. A block starts at the latest end
//! of the blocks it waits for (0 if none) and ends after its tree's value. An inference program is one block.
//!
//! Blocks are in topological order (a block waits only for lower indices). Equal blocks share a tree, evaluated once
//! per evaluation. Contention is only inside trees (`Parallel`); between blocks there is only waiting.

use std::collections::HashMap;

use crate::attribution::{split_to_slowest, Attribution, TieBreak};
use crate::fold::{aggregate, contention_of, RankFold};
use crate::node::{ContentionRule, CostNode, FlatCostNode, StreamClock};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    /// Index of its tree, from [`BlockDag::add_tree`].
    pub tree: usize,
    /// The blocks it waits for.
    pub after: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct BlockDag {
    /// All trees, flattened one after another.
    nodes: Vec<FlatCostNode>,
    /// Each tree's root, an index into `nodes`.
    roots: Vec<usize>,
    blocks: Vec<Block>,
    /// Tree contents → its index.
    tree_index: HashMap<String, usize>,
}

/// The result of one evaluation.
#[derive(Clone, Debug, Default)]
pub struct BlockTimes {
    /// Duration of each node, indexed like [`BlockDag::nodes`].
    pub node_ms: Vec<f64>,
    pub start_ms: Vec<f64>,
    pub end_ms: Vec<f64>,
    /// The latest end over all blocks.
    pub total_ms: f64,
}

impl BlockTimes {
    /// When all these blocks have ended; 0 (the program's start) for none.
    pub fn finish_ms(&self, blocks: &[usize]) -> f64 {
        blocks
            .iter()
            .map(|&block| self.end_ms[block])
            .fold(0.0, f64::max)
    }
}

impl BlockDag {
    /// Adds a tree, storing equal ones once. Returns its index.
    pub fn add_tree(&mut self, tree: &CostNode) -> usize {
        let key = format!("{tree:?}");
        if let Some(&existing) = self.tree_index.get(&key) {
            return existing;
        }
        self.roots
            .push(tree.flatten_into(&mut self.nodes, &mut Vec::new()));
        self.tree_index.insert(key, self.roots.len() - 1);
        self.roots.len() - 1
    }

    /// Adds a block and returns its index. The blocks in `after` must already be there.
    pub fn add_block(&mut self, tree: usize, mut after: Vec<usize>) -> usize {
        after.sort_unstable();
        after.dedup();
        assert!(tree < self.roots.len(), "no tree {tree}");
        assert!(
            after.last().is_none_or(|last| *last < self.blocks.len()),
            "a block can only wait for blocks already added"
        );
        self.blocks.push(Block { tree, after });
        self.blocks.len() - 1
    }

    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    pub fn nodes(&self) -> &[FlatCostNode] {
        &self.nodes
    }

    pub fn tree_count(&self) -> usize {
        self.roots.len()
    }

    /// Where a tree's root is in [`Self::nodes`].
    pub fn root(&self, tree: usize) -> usize {
        self.roots[tree]
    }

    /// Writes every block's start and end into `times` (reuse it to avoid allocating).
    pub fn evaluate(&self, leaf_ms: impl Fn(usize) -> f64, times: &mut BlockTimes) {
        aggregate(
            &self.nodes,
            0,
            ContentionRule::CURRENT,
            RankFold::Slowest,
            leaf_ms,
            &mut times.node_ms,
        );
        let node_ms = std::mem::take(&mut times.node_ms);
        self.chain_blocks(|root| node_ms[root], times);
        times.node_ms = node_ms;
    }

    fn chain_blocks(&self, tree_ms: impl Fn(usize) -> f64, times: &mut BlockTimes) {
        times.start_ms.clear();
        times.end_ms.clear();
        times.total_ms = 0.0;
        for block in &self.blocks {
            let start_ms = times.finish_ms(&block.after);
            let end_ms = start_ms + tree_ms(self.roots[block.tree]);
            times.start_ms.push(start_ms);
            times.end_ms.push(end_ms);
            times.total_ms = times.total_ms.max(end_ms);
        }
    }

    /// Each node's (start, end) within its tree (the root starts at 0): `Sum` runs its children one after another, `Max` /
    /// `Parallel` start them together, `Scale` shows its first pass. The branches of a `Parallel` with contention run
    /// slower while they overlap.
    pub fn node_spans_ms(&self, times: &BlockTimes) -> Vec<(f64, f64)> {
        // A contended branch counts its own work from 0 on a clock, which starts at a time of the clock outside it.
        struct Branch {
            clock: StreamClock,
            start_ms: f64,
            outside: Option<usize>,
        }
        let mut branches: Vec<Branch> = Vec::new();
        // Each node's start on its innermost clock.
        let mut starts: Vec<(f64, Option<usize>)> = vec![(0.0, None); self.nodes.len()];
        let mut spans = Vec::with_capacity(self.nodes.len());
        for (index, node) in self.nodes.iter().enumerate() {
            let (start_ms, clock) = starts[index];
            let in_tree = |mut ms: f64| {
                let mut clock = clock;
                while let Some(branch) = clock.map(|clock| &branches[clock]) {
                    ms = branch.start_ms + branch.clock.at(ms);
                    clock = branch.outside;
                }
                ms
            };
            spans.push((in_tree(start_ms), in_tree(start_ms + times.node_ms[index])));
            let children = node.children();
            if let Some(contention) = contention_of(node, ContentionRule::CURRENT) {
                let main = children.end - 1;
                let longest = times.node_ms[children.start..main]
                    .iter()
                    .copied()
                    .fold(0.0, f64::max);
                let window = contention.window(longest, times.node_ms[main]);
                for child in children {
                    starts[child] = (0.0, Some(branches.len()));
                    branches.push(Branch {
                        clock: if child == main {
                            window.main_clock
                        } else {
                            window.async_clock
                        },
                        start_ms,
                        outside: clock,
                    });
                }
                continue;
            }
            let mut next = start_ms;
            for child in children {
                starts[child] = (next, clock);
                if matches!(node, FlatCostNode::Sum { .. }) {
                    next += times.node_ms[child];
                }
            }
        }
        spans
    }

    /// Attribution: which leaves the total time is spent in. Goes backward from the last block to end: a block gives
    /// its weight to its own tree and to the last to end of the blocks it waits for (ties split evenly). Blocks that
    /// share a tree add their weights before it goes to the leaves. Calls `visit(slot, contribution)` per leaf and
    /// returns the total, their sum. `RankFold::Balanced` averages only the rank `Max` inside trees; joins between
    /// blocks still take the latest.
    pub fn attribute(
        &self,
        ranks: RankFold,
        leaf_ms: impl Fn(usize) -> f64,
        mut visit: impl FnMut(usize, f64),
    ) -> f64 {
        const RULE: ContentionRule = ContentionRule::CURRENT;
        let mut trees = Attribution::<1>::default();
        aggregate(
            &self.nodes,
            0,
            RULE,
            ranks,
            |slot| [leaf_ms(slot)],
            &mut trees.values,
        );
        let mut times = BlockTimes::default();
        self.chain_blocks(|root| trees.values[root][0], &mut times);

        let mut block_weights = vec![0.0; self.blocks.len()];
        split_to_slowest(
            times.end_ms.iter().copied(),
            1.0,
            TieBreak::Split,
            |block, given| block_weights[block] += given,
        );
        trees.clear_weights(self.nodes.len());
        for (index, block) in self.blocks.iter().enumerate().rev() {
            let weight = block_weights[index];
            if weight == 0.0 {
                continue;
            }
            trees.weights[self.roots[block.tree]][0] += weight;
            let ends = block.after.iter().map(|&earlier| times.end_ms[earlier]);
            split_to_slowest(ends, weight, TieBreak::Split, |position, given| {
                block_weights[block.after[position]] += given;
            });
        }
        trees.push_down(
            &self.nodes,
            0,
            RULE,
            ranks,
            TieBreak::Split,
            |slot, [value]| visit(slot, value),
        );
        times.total_ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::StreamContention;

    fn leaf(slot: usize) -> CostNode {
        CostNode::Leaf(slot)
    }

    fn attributed(dag: &BlockDag, ranks: RankFold, times: &[f64]) -> (f64, Vec<f64>) {
        let mut by_slot = vec![0.0; times.len()];
        let total = dag.attribute(
            ranks,
            |slot| times[slot],
            |slot, value| by_slot[slot] += value,
        );
        assert!((by_slot.iter().sum::<f64>() - total).abs() < 1e-9);
        (total, by_slot)
    }

    /// Compute 0 → compute 0 (the same tree); communication 1 from the start; compute 2 waits for both.
    #[test]
    fn blocks_wait_for_the_latest_and_share_trees() {
        let mut dag = BlockDag::default();
        let compute = dag.add_tree(&leaf(0));
        let first = dag.add_block(compute, vec![]);
        let again = dag.add_tree(&leaf(0));
        assert_eq!(compute, again);
        let second = dag.add_block(again, vec![first]);
        let communication = dag.add_tree(&leaf(1));
        let communication = dag.add_block(communication, vec![]);
        let tail = dag.add_tree(&leaf(2));
        dag.add_block(tail, vec![second, communication]);

        let mut times = BlockTimes::default();
        dag.evaluate(|slot| [2.0, 5.0, 1.0][slot], &mut times);
        assert_eq!(
            (times.start_ms.clone(), times.total_ms),
            (vec![0.0, 2.0, 0.0, 5.0], 6.0)
        );
        // Longer communication gets the time; longer compute gives both blocks to slot 0; a tie splits it.
        assert_eq!(
            attributed(&dag, RankFold::Slowest, &[2.0, 5.0, 1.0]),
            (6.0, vec![0.0, 5.0, 1.0])
        );
        assert_eq!(
            attributed(&dag, RankFold::Slowest, &[3.0, 5.0, 1.0]),
            (7.0, vec![6.0, 0.0, 1.0])
        );
        assert_eq!(
            attributed(&dag, RankFold::Slowest, &[2.5, 5.0, 1.0]),
            (6.0, vec![2.5, 2.5, 1.0])
        );
    }

    /// Balanced: ranks inside a tree are averaged, joins between blocks still take the latest.
    #[test]
    fn balanced_averages_ranks_but_not_joins() {
        let mut dag = BlockDag::default();
        let ranks = dag.add_tree(&CostNode::Max {
            overlap: 1.0,
            children: vec![leaf(0), leaf(1)],
        });
        let ranks = dag.add_block(ranks, vec![]);
        let communication = dag.add_tree(&leaf(2));
        let communication = dag.add_block(communication, vec![]);
        let tail = dag.add_tree(&leaf(3));
        dag.add_block(tail, vec![ranks, communication]);
        let times = [2.0, 6.0, 5.0, 1.0];
        assert_eq!(
            attributed(&dag, RankFold::Slowest, &times),
            (7.0, vec![0.0, 6.0, 0.0, 1.0])
        );
        assert_eq!(
            attributed(&dag, RankFold::Balanced, &times),
            (6.0, vec![0.0, 0.0, 5.0, 1.0])
        );
        assert_eq!(
            attributed(&dag, RankFold::Balanced, &[2.0, 6.0, 3.0, 1.0]),
            (5.0, vec![1.0, 3.0, 0.0, 1.0])
        );
    }

    /// Nested windows: a node inside both is slowed by both, and the spans end where the block does.
    #[test]
    fn spans_stretch_only_in_the_overlap() {
        let slowed = |main: f32, aside: f32| {
            Some(StreamContention {
                main_slowdown: main,
                async_slowdowns: vec![(0.0, aside)].into(),
            })
        };
        let inner = CostNode::Parallel {
            contention: slowed(1.25, 2.0),
            children: vec![leaf(1), leaf(2)],
        };
        let outer = CostNode::Parallel {
            contention: slowed(2.0, 4.0),
            children: vec![leaf(0), CostNode::Sum(vec![inner, leaf(3)])],
        };
        let mut dag = BlockDag::default();
        let tree = dag.add_tree(&outer);
        dag.add_block(tree, vec![]);
        let mut times = BlockTimes::default();
        // Inner window: 20 + 5 × 2 × (1 - 1/1.25) = 22. Main: 22 + 8 = 30. Outer: async 10 × 4 = 40, main 30 + 20 = 50.
        dag.evaluate(|slot| [10.0, 5.0, 20.0, 8.0][slot], &mut times);
        assert!((times.total_ms - 50.0).abs() < 1e-5);
        let spans = dag.node_spans_ms(&times);
        let of_leaf = |slot: usize| {
            let node = dag
                .nodes()
                .iter()
                .position(|node| *node == FlatCostNode::Leaf(slot));
            spans[node.unwrap()]
        };
        let expected = [(0.0, 40.0), (0.0, 20.0), (0.0, 42.0), (42.0, 50.0)];
        for (slot, (start, end)) in expected.into_iter().enumerate() {
            let (from, to) = of_leaf(slot);
            assert!(
                (from - start).abs() < 1e-5 && (to - end).abs() < 1e-5,
                "slot {slot}: {from}..{to}"
            );
        }
    }
}
