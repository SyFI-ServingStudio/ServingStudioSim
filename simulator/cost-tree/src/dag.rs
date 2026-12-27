//! 块级 DAG：程序被 async 的发出点和 wait 切成块，每个块是一棵 cost tree。块开始 = 所等各块结束的最大值（什么都不等就是 0），
//! 块结束 = 开始 + 这棵树的值。推理程序就是单个块。
//!
//! 块按拓扑序存放（只能等下标更小的块）。相同的块共用一棵树，每次求值每棵树只算一次。争用只在树里（`Parallel`），块之间只有
//! 等待。

use std::collections::HashMap;

use crate::attribution::{split_to_slowest, Attribution, TieBreak};
use crate::fold::{aggregate, RankFold};
use crate::node::{ContentionRule, CostNode, FlatCostNode};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    /// 第几棵树（[`BlockDag::add_tree`] 的返回值）。
    pub tree: usize,
    /// 等哪些块。
    pub after: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct BlockDag {
    /// 各棵树铺平后接在一起。
    nodes: Vec<FlatCostNode>,
    /// 每棵树的根在 `nodes` 里的下标。
    roots: Vec<usize>,
    blocks: Vec<Block>,
    /// 树的内容 → 第几棵。
    tree_index: HashMap<String, usize>,
}

/// 一次求值的结果。
#[derive(Clone, Debug, Default)]
pub struct BlockTimes {
    /// 每个节点的时长，下标同 [`BlockDag::nodes`]。
    pub node_ms: Vec<f64>,
    pub start_ms: Vec<f64>,
    pub end_ms: Vec<f64>,
    /// 所有块结束的最大值。
    pub total_ms: f64,
}

impl BlockTimes {
    /// 一组块都结束的时刻；空组是 0（程序开始）。
    pub fn finish_ms(&self, blocks: &[usize]) -> f64 {
        blocks
            .iter()
            .map(|&block| self.end_ms[block])
            .fold(0.0, f64::max)
    }
}

impl BlockDag {
    /// 放进一棵树，内容相同的只存一份。返回第几棵。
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

    /// 放进一个块，返回它的下标。`after` 里的块必须已经放进来。
    pub fn add_block(&mut self, tree: usize, mut after: Vec<usize>) -> usize {
        after.sort_unstable();
        after.dedup();
        assert!(tree < self.roots.len(), "没有第 {tree} 棵树");
        assert!(
            after.last().is_none_or(|last| *last < self.blocks.len()),
            "块只能等已经放进来的块"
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

    /// 第几棵树的根在 [`Self::nodes`] 里的下标。
    pub fn root(&self, tree: usize) -> usize {
        self.roots[tree]
    }

    /// 求每个块的开始和结束，写进 `times`（反复用同一个就不分配）。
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

    /// 每个节点在它那棵树里的开始时刻（树的根从 0 开始）：`Sum` 的孩子依次接着，`Max` / `Parallel` 的孩子同时开始，
    /// `Scale` 取第一遍。`Parallel` 因争用多出的时间排在孩子之后。
    pub fn node_offsets_ms(&self, times: &BlockTimes) -> Vec<f64> {
        let mut offsets = vec![0.0; self.nodes.len()];
        for (index, node) in self.nodes.iter().enumerate() {
            let mut next = offsets[index];
            for child in node.children() {
                offsets[child] = next;
                if matches!(node, FlatCostNode::Sum { .. }) {
                    next += times.node_ms[child];
                }
            }
        }
        offsets
    }

    /// 归因：总时间由哪些叶子占着。从最后结束的块按拓扑逆序走：块拿到的权重先给自己的树，再传给它所等的块里最后结束的那个
    /// （并列平分）。同一棵树的各个块权重相加后一起推给叶子。对每个叶子节点调用 `visit(slot, 贡献)`，返回总时间（等于各贡献
    /// 之和）。`RankFold::Balanced` 只把树里的 rank `Max` 换成平均，块之间的汇合仍取最大。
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

    /// 计算 0 → 计算 0（同一棵树），通信 1 从头开始，计算 2 等两者。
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
        // 通信长：归通信；计算长：两个计算块都归 slot 0；一样长：平分。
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

    /// 均衡口径：树里的 rank 取平均，块之间的汇合仍取最大。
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
}
