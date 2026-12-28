//! Cost tree nodes: the recursive build form [`CostNode`] and the flat form for evaluation, [`FlatCostNode`].

use std::borrow::Cow;
use std::collections::VecDeque;
use std::fmt;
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
    /// The last child is the default stream's work, the others are async streams.
    /// Wallclock is the last to end; `contention` slows both sides while they
    /// overlap (`None`: no modeled contention). Work is summed. A gap between the
    /// children is overlap, not imbalance.
    Parallel {
        contention: Option<StreamContention>,
        children: Vec<CostNode>,
    },
    /// Fold: `n ×` an identical child subtree — the homogeneous-layer repeat,
    /// evaluated once and scaled, never materialized `n` times (INV-3).
    Scale { n: u32, child: Box<CostNode> },
    /// Render-only wrapper: a composite identity line (block name + partition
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
        /// Only older logs have a value other than 1: see [`ContentionRule::BusyStreams`].
        overlap: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        contention: Option<StreamContention>,
        children: Range<usize>,
    },
    Scale {
        n: u32,
        children: Range<usize>,
    },
}

/// How an async stream and the default stream slow each other while both run. Afterwards the one left runs at its
/// original speed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamContention {
    /// The default stream takes this many times as long.
    pub main_slowdown: f32,
    /// The async stream too: (the default stream's work in the window, in ms when it runs alone; slowdown), by rising
    /// time. Linear in between, constant beyond the ends. Its time stands for the batch size, which a log row lacks.
    pub async_slowdowns: Cow<'static, [(f32, f32)]>,
}

/// One stream's progress through a window: slowed until `slowed_ms` of its work is done, then at its original speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamClock {
    pub slowdown: f64,
    pub slowed_ms: f64,
}

impl StreamClock {
    /// When `work_ms` of the stream's work is done, from the start of the window.
    #[inline]
    pub fn at(&self, work_ms: f64) -> f64 {
        work_ms + work_ms.min(self.slowed_ms) * (self.slowdown - 1.0)
    }
}

/// A window with contention: `async_ms` (the longest async branch) and `main_ms` of work, each timed alone.
#[derive(Clone, Copy, Debug)]
pub struct ContendedWindow {
    pub async_clock: StreamClock,
    pub main_clock: StreamClock,
    /// The async stream ends after the default stream.
    pub async_ends_last: bool,
    pub wall_ms: f64,
}

impl StreamContention {
    /// Panics unless [`Self::window`] can use it: slowdowns finite and at least 1, over one or more rising times.
    fn assert_valid(&self) {
        let slows = |slowdown: f32| slowdown.is_finite() && slowdown >= 1.0;
        let curve = &self.async_slowdowns;
        assert!(slows(self.main_slowdown), "a stream cannot run {}x as long beside another", self.main_slowdown);
        assert!(!curve.is_empty() && curve.iter().all(|&(ms, slowdown)| ms.is_finite() && slows(slowdown)), "invalid async slowdowns {curve:?}");
        assert!(curve.windows(2).all(|pair| pair[0].0 < pair[1].0), "async slowdowns are not in rising time: {curve:?}");
    }

    fn async_slowdown(&self, main_ms: f64) -> f64 {
        let point = |index: usize| {
            let (ms, slowdown) = self.async_slowdowns[index];
            (f64::from(ms), f64::from(slowdown))
        };
        let above = self
            .async_slowdowns
            .partition_point(|(ms, _)| f64::from(*ms) < main_ms);
        if above == 0 {
            return point(0).1;
        }
        if above == self.async_slowdowns.len() {
            return point(above - 1).1;
        }
        let ((low, from), (high, to)) = (point(above - 1), point(above));
        from + (to - from) * (main_ms - low) / (high - low)
    }

    /// Several async branches do not slow each other, and slow the default stream as one: only pairs were measured.
    pub fn window(&self, async_ms: f64, main_ms: f64) -> ContendedWindow {
        let (async_slowdown, main_slowdown) =
            (self.async_slowdown(main_ms), f64::from(self.main_slowdown));
        let (async_end, main_end) = (async_ms * async_slowdown, main_ms * main_slowdown);
        let overlap_ms = async_end.min(main_end);
        let clock = |slowdown: f64| StreamClock {
            slowdown,
            slowed_ms: overlap_ms / slowdown,
        };
        let (async_clock, main_clock) = (clock(async_slowdown), clock(main_slowdown));
        let async_ends_last = async_end > main_end;
        ContendedWindow {
            async_clock,
            main_clock,
            async_ends_last,
            wall_ms: if async_ends_last {
                async_clock.at(async_ms)
            } else {
                main_clock.at(main_ms)
            },
        }
    }
}

impl ContendedWindow {
    /// (async, main) weights with `wall_ms` = async weight × async_ms + main weight × main_ms: the last to end counts
    /// in full, the other for the time it adds.
    pub fn weights(&self) -> (f64, f64) {
        let added = |first: f64, last: f64| first * (1.0 - 1.0 / last);
        let (async_slowdown, main_slowdown) = (self.async_clock.slowdown, self.main_clock.slowdown);
        if self.async_ends_last {
            (1.0, added(main_slowdown, async_slowdown))
        } else {
            (added(async_slowdown, main_slowdown), 1.0)
        }
    }
}

impl fmt::Display for StreamContention {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let slowdowns = self.async_slowdowns.iter().map(|(_, slowdown)| *slowdown);
        let least = slowdowns.clone().fold(f32::INFINITY, f32::min);
        let most = slowdowns.fold(0.0, f32::max);
        write!(f, "main ×{}, async ×{least}", self.main_slowdown)?;
        if most > least {
            write!(f, "–{most}")?;
        }
        Ok(())
    }
}

/// The contention rule a tree is evaluated with. It is in the manifest (missing = older log), so every cost_log is
/// recomputed with the rule it was written under.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentionRule {
    /// The old rule: `Parallel` always divides by overlap, even if a stream has no work. Manifests without
    /// `contention_rule` used it.
    #[default]
    AlwaysDivide,
    /// `Parallel` divides by overlap only if at least two children take time.
    BusyStreams,
    /// The current rule: each side of a `Parallel` is slowed only while the two overlap ([`StreamContention`]).
    OverlapOnly,
}

impl ContentionRule {
    /// The rule the simulator uses now.
    pub const CURRENT: ContentionRule = ContentionRule::OverlapOnly;
}

impl FlatCostNode {
    /// Indices of the direct children; empty for a leaf.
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

    /// [`Self::flatten`] appended to `nodes` (the DAG of blocks keeps all its trees in one array). Returns the root's
    /// index.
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
                CostNode::Max { overlap, children } => {
                    assert!(!children.is_empty(), "a Max needs at least one rank");
                    assert!(overlap.is_finite() && *overlap > 0.0, "a Max divides by its overlap, which cannot be {overlap}");
                    FlatCostNode::Max {
                        overlap: *overlap,
                        children: reserve_children(nodes, labels, &mut queue, children),
                    }
                }
                CostNode::Parallel {
                    contention,
                    children,
                } => {
                    assert!(!children.is_empty(), "a Parallel needs at least the default stream");
                    contention.iter().for_each(StreamContention::assert_valid);
                    FlatCostNode::Parallel {
                        overlap: 1.0,
                        contention: contention.clone(),
                        children: reserve_children(nodes, labels, &mut queue, children),
                    }
                }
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

/// A placeholder, replaced when the node leaves the queue.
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
