//! cost tree 的节点：编译时的递归形式 [`CostNode`]，和求值用的铺平形式 [`FlatCostNode`]。

use std::collections::VecDeque;
use std::ops::Range;

use serde::{Deserialize, Serialize};

/// A node of the recursive cost structure (the build-time form). Composites are
/// anonymous — the dotted leaf names in the slot list carry identity.
#[derive(Clone, Debug, PartialEq)]
pub enum CostNode {
    /// A materialized leaf = one L1 primitive; the `usize` indexes the slot list
    /// and the per-iter leaf buffer.
    Leaf(usize),
    /// `Σ children` (serial composition; time/flops/bytes all sum).
    Sum(Vec<CostNode>),
    /// Rank fan-out: each child is the same section on a different rank (DP/EP/TP
    /// shard); wallclock `= max(children)/overlap`, the slowest rank. A gap between
    /// the ranks is load imbalance.
    Max {
        overlap: f32,
        children: Vec<CostNode>,
    },
    /// Concurrent streams on one device: the children run at the same time on the
    /// same GPU (e.g. an auxiliary-stream shared expert beside the routed experts).
    /// Wallclock is `max(children)/overlap` when at least two children take time,
    /// and plain `max(children)` otherwise: a stream with nothing to run contends
    /// with nobody. Work is summed. A gap between the children is overlap, not
    /// imbalance.
    Parallel {
        overlap: f32,
        children: Vec<CostNode>,
    },
    /// Fold: `n ×` an identical child subtree — the homogeneous-layer repeat,
    /// evaluated once and scaled, never materialized `n` times (INV-3).
    Scale { n: u32, child: Box<CostNode> },
    /// Render-only wrapper: a composite identity line (worklet type + partition
    /// annotation, the model header, …) attached to its child. Cost-transparent —
    /// [`CostNode::flatten`] unwraps it (the label never reaches the flat array or
    /// the hot-path aggregate, honoring INV-5).
    Labeled { label: String, child: Box<CostNode> },
}

/// Flat, topologically-laid-out form (the lowered product of [`CostNode::flatten`]).
/// Each composite references its *direct* children by a contiguous range into the
/// same array; a parent's index always precedes its children's, so aggregate is a
/// single bottom-up (reverse) pass with no recursion or allocation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FlatCostNode {
    Leaf(usize),
    Sum {
        children: Range<usize>,
    },
    Max {
        overlap: f32,
        children: Range<usize>,
    },
    Parallel {
        overlap: f32,
        children: Range<usize>,
    },
    Scale {
        n: u32,
        children: Range<usize>,
    },
}

/// 一份树按哪条争用规则求值。写进 manifest（字段缺省 = 旧日志），让每份 cost_log 都按写它时的规则重算。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentionRule {
    /// 旧规则：`Parallel` 总是除以 overlap，哪怕有一条 stream 没有活。没有 `contention_rule` 字段的 manifest 都是它写的。
    #[default]
    AlwaysDivide,
    /// 现在的规则：`Parallel` 至少有两个孩子时间大于 0 才除以 overlap。
    BusyStreams,
}

impl ContentionRule {
    /// simulator 现在用的规则。
    pub const CURRENT: ContentionRule = ContentionRule::BusyStreams;
}

impl FlatCostNode {
    /// 直接孩子的下标；叶子为空。
    #[inline]
    pub fn children(&self) -> Range<usize> {
        match self {
            FlatCostNode::Leaf(_) => 0..0,
            FlatCostNode::Sum { children }
            | FlatCostNode::Max { children, .. }
            | FlatCostNode::Parallel { children, .. }
            | FlatCostNode::Scale { children, .. } => children.clone(),
        }
    }
}

impl CostNode {
    /// Lower the recursive tree to the flat array plus the composite labels it
    /// drops. BFS layout: each composite reserves a contiguous block for its direct
    /// children, so `children` is a valid `Range` and every parent index precedes
    /// its children's. One BFS produces both so the label vec can never drift out
    /// of index-alignment: `labels[i]` is the [`CostNode::Labeled`] line wrapping
    /// the node now at flat index `i`, else `None`.
    pub fn flatten(&self) -> (Vec<FlatCostNode>, Vec<Option<String>>) {
        let mut nodes = Vec::new();
        let mut labels = Vec::new();
        self.flatten_into(&mut nodes, &mut labels);
        (nodes, labels)
    }

    /// 同 [`Self::flatten`]，接在 `nodes` 后面（块级 DAG 的各棵树放在同一个数组里）。返回根的下标。
    pub fn flatten_into(
        &self,
        nodes: &mut Vec<FlatCostNode>,
        labels: &mut Vec<Option<String>>,
    ) -> usize {
        let root = nodes.len();
        nodes.push(PENDING);
        labels.resize(nodes.len(), None);
        let mut queue: VecDeque<(&CostNode, usize)> = VecDeque::from([(self, root)]);
        while let Some((node, index)) = queue.pop_front() {
            let flat = match node {
                CostNode::Leaf(slot) => FlatCostNode::Leaf(*slot),
                CostNode::Sum(children) => FlatCostNode::Sum {
                    children: reserve_children(nodes, labels, &mut queue, children),
                },
                CostNode::Max { overlap, children } => FlatCostNode::Max {
                    overlap: *overlap,
                    children: reserve_children(nodes, labels, &mut queue, children),
                },
                CostNode::Parallel { overlap, children } => FlatCostNode::Parallel {
                    overlap: *overlap,
                    children: reserve_children(nodes, labels, &mut queue, children),
                },
                CostNode::Scale { n, child } => FlatCostNode::Scale {
                    n: *n,
                    children: reserve_children(
                        nodes,
                        labels,
                        &mut queue,
                        std::slice::from_ref(child),
                    ),
                },
                // Render-only for the flat tree: splice the child into this slot.
                // Keep the label on this index for the manifest; outermost wins if
                // labels ever nest (set only when the index is still empty).
                CostNode::Labeled { label, child } => {
                    if labels[index].is_none() {
                        labels[index] = Some(label.clone());
                    }
                    queue.push_back((child, index));
                    continue;
                }
            };
            nodes[index] = flat;
        }
        root
    }
}

/// 占位，出队时填上真正的节点。
const PENDING: FlatCostNode = FlatCostNode::Leaf(usize::MAX);

/// Reserve a contiguous block for `children` (growing `labels` in lockstep so it
/// stays index-aligned) and enqueue each child to be filled.
fn reserve_children<'a>(
    nodes: &mut Vec<FlatCostNode>,
    labels: &mut Vec<Option<String>>,
    queue: &mut VecDeque<(&'a CostNode, usize)>,
    children: &'a [CostNode],
) -> Range<usize> {
    let start = nodes.len();
    nodes.resize(start + children.len(), PENDING);
    labels.resize(nodes.len(), None);
    queue.extend(
        children
            .iter()
            .enumerate()
            .map(|(offset, child)| (child, start + offset)),
    );
    start..start + children.len()
}
