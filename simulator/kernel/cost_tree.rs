//! CostTree — compile the cost-model *structure* once, separate from the
//! per-iter numbers. See `COST_TREE.md`.
//!
//! The structure of a cost query (which primitives, how they compose, the
//! homogeneous-layer repeat) is stable across iterations; only the leaf metrics
//! vary with batch shape. So we compile the structure once into a `CostTree`,
//! stream per-iter [`LeafMetrics`] into a flat `buf[slot]`, and aggregate the
//! flat nodes with a caller-owned scratch buffer. The same slot order backs the
//! per-worker `CostManifest` sidecar and the `slot_input` cost-log column.
//!
//! The structure is assembled as a recursive [`CostNode`] tree, then lowered by
//! [`CostTree::flatten`] to the doc's flat [`FlatCostNode`] array with contiguous
//! child ranges. [`CostTree::aggregate`] consumes that flat form in one reverse
//! pass with no allocation when the caller reuses `scratch`. The node types, the
//! timing rules and the manifest format live in the `cost-tree` crate, which the
//! analyzer shares.
//!
//! Names live only here (compile time / the slot list), never on the hot path or
//! in log rows (INV-5). `Max`/`Parallel`/`Scale` are defined for the full algebra
//! even though the dense vertical only emits `Leaf`/`Sum`/`Scale`.

use std::fmt::Write;
use std::ops::Range;

pub use cost_tree::{
    ContentionRule, CostManifest, CostManifestDoc, CostManifestSection, CostNode, FlatCostNode,
    LeafDesc, SlotOrigin,
};
use cost_tree::{NodeValue, RankFold, Slowest};

use crate::slot_input::SlotInput;
use crate::LeafMetrics;

impl NodeValue for LeafMetrics {
    type Slowest = Slowest<f32>;
    const ZERO: LeafMetrics = LeafMetrics::ZERO;
    const NONE_RUNNING: Slowest<f32> = Slowest::NONE;

    #[inline]
    fn add(&mut self, child: LeafMetrics) {
        LeafMetrics::add(self, child);
    }
    #[inline]
    fn repeat(&mut self, n: u32) {
        self.scale(n as f32);
    }
    #[inline]
    fn observe(slowest: &mut Slowest<f32>, child: &LeafMetrics) {
        slowest.observe(child.m.time_ms);
    }
    #[inline]
    fn set_wallclock(&mut self, slowest: Slowest<f32>, node: &FlatCostNode, rule: ContentionRule) {
        self.m.time_ms = slowest.wallclock(node, rule);
    }
    #[inline]
    fn divide_time(&mut self, divisor: f64) {
        self.m.time_ms = (f64::from(self.m.time_ms) / divisor) as f32;
    }
}

/// Compiled-once structure: the recursive node tree plus the ordered leaf slots
/// it indexes (slot index = compile traversal order, INV-2).
#[derive(Clone, Debug)]
pub struct CostTree {
    pub root: CostNode,
    pub slots: Vec<LeafDesc>,
}

/// Mints leaf slots in visit order while the per-layer `compile` methods assemble
/// the [`CostNode`] tree around them. One builder threads through the whole
/// compile walk so slot indices are assigned by the order leaves are visited
/// (INV-2).
#[derive(Default)]
pub struct CostTreeBuilder {
    slots: Vec<LeafDesc>,
}

impl CostTreeBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocate the next slot for a materialized leaf and return its [`CostNode`].
    /// `kind` + `kernel_config` are the complete kernel identity. In particular,
    /// `kernel_config.backends` defines the `slot_backend` index space and each
    /// rich `Dim` embeds its own formula bindings.
    pub fn leaf(
        &mut self,
        name: impl Into<String>,
        kind: impl Into<String>,
        kernel_config: serde_json::Value,
    ) -> CostNode {
        let slot = self.slots.len();
        self.slots.push(LeafDesc {
            name: name.into(),
            kind: kind.into(),
            kernel_config,
        });
        CostNode::Leaf(slot)
    }

    /// Slots minted so far.
    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// Close the build: pair the assembled `root` with the slots minted along the way.
    pub fn finish(self, root: CostNode) -> CostTree {
        CostTree {
            root,
            slots: self.slots,
        }
    }
}

/// Fills the per-iter leaf buffer in visit order, the eval-time counterpart of
/// [`CostTreeBuilder`]: where the builder mints slots as `compile` walks the
/// children, the evaluator writes them as `eval` walks the same children in the
/// same order (INV-2). Threading one `&mut Evaluator` down the eval recursion
/// replaces the parallel `buf` + `cursor` pair (mirrors `compile`'s `&mut
/// CostTreeBuilder`); `push` hides the slot-cursor bookkeeping.
pub struct Evaluator<'a> {
    buf: &'a mut [LeafMetrics],
    cursor: usize,
    /// `Some` only on the input-capturing path ([`Self::with_inputs`]); each leaf's
    /// input is pushed here in slot/visit order. `None` on the no-logger path, so
    /// [`Self::push`] never invokes its closure → no clone.
    inputs: Option<&'a mut Vec<SlotInput>>,
}

impl<'a> Evaluator<'a> {
    pub fn new(buf: &'a mut [LeafMetrics]) -> Self {
        Self {
            buf,
            cursor: 0,
            inputs: None,
        }
    }

    /// Input-capturing evaluator: like [`Self::new`] but also records each leaf's
    /// typed input into `inputs` (cleared first), aligned to the slot buffer, for
    /// the `cost_log` `slot_input` column.
    pub fn with_inputs(buf: &'a mut [LeafMetrics], inputs: &'a mut Vec<SlotInput>) -> Self {
        inputs.clear();
        Self {
            buf,
            cursor: 0,
            inputs: Some(inputs),
        }
    }

    /// Write the next leaf's metrics into its slot and advance. Slot index =
    /// visit order, so `eval` must push in the order `compile` minted slots.
    /// Every leaf supplies its typed input here; `make_input` is invoked **only**
    /// when recording, so the no-logger path (`inputs: None`) does not clone.
    pub fn push(&mut self, metrics: LeafMetrics, make_input: impl FnOnce() -> SlotInput) {
        self.buf[self.cursor] = metrics;
        if let Some(inputs) = self.inputs.as_deref_mut() {
            inputs.push(make_input());
        }
        self.cursor += 1;
    }

    /// Slots filled so far — used to assert the eval walk covered every slot.
    pub fn filled(&self) -> usize {
        self.cursor
    }

    /// The already-written slots from `first` on (a mark from [`Self::filled`]).
    pub fn written_since(&self, first: usize) -> &[LeafMetrics] {
        &self.buf[first..self.cursor]
    }

    /// Zero the already-written slots `range` (marks from [`Self::filled`]).
    pub fn zero_range(&mut self, range: Range<usize>) {
        assert!(range.end <= self.cursor, "zeroing unwritten slots");
        self.buf[range].fill(LeafMetrics::ZERO);
    }

    /// Write a copy of the already-written slots `range` (metrics and recorded
    /// inputs) as the next slots: a section compiled twice, one copy of which
    /// is zeroed, is evaluated once.
    pub fn push_copy(&mut self, range: Range<usize>) {
        assert!(range.end <= self.cursor, "copying unwritten slots");
        for slot in range {
            self.buf[self.cursor] = self.buf[slot];
            if let Some(inputs) = self.inputs.as_deref_mut() {
                inputs.push(inputs[slot].clone());
            }
            self.cursor += 1;
        }
    }
}

impl CostTree {
    /// Number of materialized leaf slots = the per-iter `buf` length. A folded
    /// (`Scale`) subtree is counted once, not `×n`.
    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// Serializable manifest for the `cost_log` sidecar: the ordered slots plus
    /// the flattened aggregation nodes and the contention rule in force. Lets a
    /// consumer reproduce `total_time_ms` from a row's per-slot `slot_time_ms`.
    pub fn manifest(&self) -> CostManifest {
        CostManifest::of_tree(self.slots.clone(), &self.root)
    }

    /// Lower the recursive tree to the flat [`FlatCostNode`] array the hot-path
    /// aggregate consumes ([`CostNode::flatten`] without the labels, INV-5).
    pub fn flatten(&self) -> Vec<FlatCostNode> {
        self.root.flatten().0
    }

    /// Aggregate a per-iter leaf buffer up the flattened tree to one
    /// [`LeafMetrics`] (doc §6, INV-4/6). `buf[slot]` holds each leaf's metrics +
    /// coverage for this iteration; `flat` is [`Self::flatten`]'s output.
    /// Composites combine:
    ///   - `Sum`  — field-wise sum of children (coverage flags unioned);
    ///   - `Scale{n}` — child subtree × `n` (the homogeneous-layer fold);
    ///   - `Max{overlap}` — `time = max(child.time)/overlap`, other fields summed
    ///     (flops/bytes/energy always add — work doesn't overlap away, INV-4);
    ///   - `Parallel{contention}` — the last stream to end, each slowed while they
    ///     overlap (`cost_tree::StreamContention`); other fields summed.
    ///
    /// Coverage flags always OR up the tree, so a warning anywhere surfaces at
    /// the root.
    ///
    /// The rule itself lives in the `cost-tree` crate, shared with the analyzer;
    /// this fixes the simulator's choices. `buf` holds the per-leaf metrics
    /// (`buf[slot]`); `scratch` is a caller-owned node-metrics buffer reused across
    /// calls (contents not meaningful on return). This runs once per worker
    /// iteration (millions of times); steady-state aggregation is allocation-free.
    pub fn aggregate(
        flat: &[FlatCostNode],
        buf: &[LeafMetrics],
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        cost_tree::aggregate(
            flat,
            0,
            ContentionRule::CURRENT,
            RankFold::Slowest,
            |slot| buf[slot],
            scratch,
        )
    }

    /// Indented render of the compiled structure for inspection ("print after
    /// build"). Leaves show `Leaf#<slot> <name>`; composites show their op.
    pub fn describe(&self) -> String {
        let mut out = String::new();
        self.write_node(&self.root, 0, &mut out);
        out
    }

    fn write_node(&self, node: &CostNode, depth: usize, out: &mut String) {
        let ind = "│  ".repeat(depth);
        match node {
            CostNode::Leaf(slot) => {
                let d = &self.slots[*slot];
                writeln!(
                    out,
                    "{ind}Leaf#{slot} {} ({}) {}",
                    d.name, d.kind, d.kernel_config
                )
                .unwrap()
            }
            CostNode::Sum(children) => {
                writeln!(out, "{ind}Sum").unwrap();
                for c in children {
                    self.write_node(c, depth + 1, out);
                }
            }
            CostNode::Max { overlap, children } => {
                writeln!(out, "{ind}Max{{overlap={overlap}}}").unwrap();
                for c in children {
                    self.write_node(c, depth + 1, out);
                }
            }
            CostNode::Parallel {
                contention,
                children,
            } => {
                match contention {
                    Some(contention) => writeln!(out, "{ind}Parallel{{{contention}}}").unwrap(),
                    None => writeln!(out, "{ind}Parallel").unwrap(),
                }
                for c in children {
                    self.write_node(c, depth + 1, out);
                }
            }
            CostNode::Scale { n, child } => {
                writeln!(out, "{ind}Scale{{n={n}}}").unwrap();
                self.write_node(child, depth + 1, out);
            }
            CostNode::Labeled { label, child } => {
                writeln!(out, "{ind}{label}").unwrap();
                self.write_node(child, depth + 1, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use cost_tree::StreamContention;

    use super::*;

    /// Build `Sum( leaf a, Scale{3}( Sum(leaf b, leaf c) ), leaf d )` by hand —
    /// the dense shape in miniature (a fold wrapping a 2-leaf subtree).
    fn sample() -> CostTree {
        let mut b = CostTreeBuilder::new();
        let a = b.leaf("a", "ka", serde_json::json!({"x": 1}));
        let layer = CostNode::Scale {
            n: 3,
            child: Box::new(CostNode::Sum(vec![
                b.leaf("b", "kb", serde_json::json!({"x": 2})),
                b.leaf("c", "kc", serde_json::json!({"x": 3})),
            ])),
        };
        let d = b.leaf("d", "kd", serde_json::json!({"x": 4}));
        b.finish(CostNode::Sum(vec![a, layer, d]))
    }

    #[test]
    fn leaf_desc_carries_only_structured_kernel_config() {
        let mut b = CostTreeBuilder::new();
        b.leaf(
            "m.qkv",
            "single_gemm",
            serde_json::json!({"backends": ["torch"], "n": {"value": 64}}),
        );
        let tree = b.finish(CostNode::Leaf(0));
        let value = serde_json::to_value(&tree.slots[0]).unwrap();
        assert_eq!(value["kernel_config"]["n"]["value"], 64);
        assert!(value.get("config").is_none());
        assert!(value.get("backends").is_none());
        assert!(value.get("symbols").is_none());
    }

    #[test]
    fn slots_minted_in_visit_order() {
        let t = sample();
        // a, b, c, d — folded subtree leaves counted once, not ×3.
        assert_eq!(t.n_slots(), 4);
        let names: Vec<&str> = t.slots.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["a", "b", "c", "d"]);
    }

    #[test]
    fn describe_renders_fold_and_leaves() {
        let expected = "\
Sum
│  Leaf#0 a (ka) {\"x\":1}
│  Scale{n=3}
│  │  Sum
│  │  │  Leaf#1 b (kb) {\"x\":2}
│  │  │  Leaf#2 c (kc) {\"x\":3}
│  Leaf#3 d (kd) {\"x\":4}
";
        assert_eq!(sample().describe(), expected);
    }

    #[test]
    fn describe_renders_labeled_header_then_child() {
        // A `Labeled` wrapper prints its identity line (block header / partition
        // annotation) above its child — the "no less than describe" guard: the
        // leaf still carries its kernel kind + config.
        let mut b = CostTreeBuilder::new();
        let leaf = b.leaf(
            "w.norm",
            "rms_norm",
            serde_json::json!({"hidden": 4096, "dtype": "bf16"}),
        );
        let tree = b.finish(CostNode::Labeled {
            label: "w (pre-attention block) [local (1 GPU); qkv n=6144, k=4096]".to_string(),
            child: Box::new(CostNode::Sum(vec![leaf])),
        });
        let expected = "\
w (pre-attention block) [local (1 GPU); qkv n=6144, k=4096]
│  Sum
│  │  Leaf#0 w.norm (rms_norm) {\"hidden\":4096,\"dtype\":\"bf16\"}
";
        assert_eq!(tree.describe(), expected);
        // Labeled is cost-transparent: flatten drops it, leaving Sum→Leaf only.
        let flat = tree.flatten();
        assert!(matches!(flat[0], FlatCostNode::Sum { .. }));
        assert_eq!(
            flat.iter()
                .filter(|n| matches!(n, FlatCostNode::Leaf(_)))
                .count(),
            1
        );
        // …but the manifest recovers the label at the index the Labeled spliced
        // into (the Sum took flat index 0), index-aligned to `nodes`.
        let manifest = tree.manifest();
        assert_eq!(manifest.node_labels.len(), manifest.nodes.len());
        assert_eq!(
            manifest.node_labels[0].as_deref(),
            Some("w (pre-attention block) [local (1 GPU); qkv n=6144, k=4096]")
        );
    }

    #[test]
    fn manifest_labels_tag_composite_subtrees_not_leaves() {
        // Mirror the real dense tree: a labeled "attn" composite wrapping its
        // leaves, so the analyzer can find the attention subtree structurally.
        let mut b = CostTreeBuilder::new();
        let pre = CostNode::Labeled {
            label: "m.pre_attn (pre-attention block)".to_string(),
            child: Box::new(CostNode::Sum(vec![b.leaf(
                "m.pre_attn.norm",
                "rms_norm",
                serde_json::json!({}),
            )])),
        };
        let attn = CostNode::Labeled {
            label: "m.attn (attention block)".to_string(),
            child: Box::new(CostNode::Sum(vec![
                b.leaf(
                    "m.attn.prefill",
                    "flashinfer_attn_prefill",
                    serde_json::json!({}),
                ),
                b.leaf(
                    "m.attn.decode",
                    "flashinfer_attn_decode",
                    serde_json::json!({}),
                ),
            ])),
        };
        let tree = b.finish(CostNode::Sum(vec![pre, attn]));
        let m = tree.manifest();
        assert_eq!(m.node_labels.len(), m.nodes.len());
        // The labels sit on the composite Sum nodes, never on leaves.
        for (node, label) in m.nodes.iter().zip(&m.node_labels) {
            if matches!(node, FlatCostNode::Leaf(_)) {
                assert!(label.is_none(), "leaf nodes carry no composite label");
            }
        }
        // Exactly the two block labels are present, somewhere on Sum nodes.
        let labels: Vec<&str> = m.node_labels.iter().flatten().map(String::as_str).collect();
        assert!(labels.contains(&"m.pre_attn (pre-attention block)"));
        assert!(labels.contains(&"m.attn (attention block)"));
        assert_eq!(labels.len(), 2);
    }

    use crate::{CoverageFlags, Metrics4};

    fn leaf(time_ms: f32, flops: f32, bytes: f32) -> LeafMetrics {
        LeafMetrics {
            m: Metrics4 {
                time_ms,
                flops,
                bytes,
                energy_j: 0.0,
            },
            coverage: CoverageFlags::EMPTY,
            backend_index: LeafMetrics::NO_BACKEND,
            routing_imbalance_ms: 0.0,
        }
    }

    /// Catches a copied section losing its metrics or inputs, or a zeroed range
    /// spilling into its neighbours.
    #[test]
    fn push_copy_duplicates_a_section_and_zero_range_clears_one_copy() {
        use crate::kernels::ElementwiseKernelInput;
        let mut buf = [LeafMetrics::ZERO; 5];
        let mut inputs = Vec::new();
        let mut ev = Evaluator::with_inputs(&mut buf, &mut inputs);
        for (t, n) in [(1.0, 1), (2.0, 2)] {
            ev.push(leaf(t, 0.0, 0.0), || {
                ElementwiseKernelInput { num_tokens: n }.into()
            });
        }
        ev.push(leaf(5.0, 0.0, 0.0), || {
            ElementwiseKernelInput { num_tokens: 5 }.into()
        });
        ev.push_copy(0..2);
        ev.zero_range(0..2);
        assert_eq!(ev.filled(), 5);
        drop(ev);
        let times: Vec<f32> = buf.iter().map(|m| m.m.time_ms).collect();
        assert_eq!(times, [0.0, 0.0, 5.0, 1.0, 2.0]);
        let tokens = |i: usize| match &inputs[i] {
            SlotInput::Elementwise(input) => input.num_tokens,
            _ => unreachable!(),
        };
        assert_eq!((0..5).map(tokens).collect::<Vec<_>>(), [1, 2, 5, 1, 2]);
    }

    #[test]
    fn manifest_round_trips_and_reproduces_total() {
        // The sidecar must let a consumer reproduce the aggregate from the per-slot
        // buffer alone: serialize → deserialize the manifest, then re-run
        // `aggregate` over the same slot buffer and check it matches the direct
        // total (the `Scale{3}` fold is what slot names alone can't reconstruct).
        let tree = sample();
        let json = serde_json::to_string(&tree.manifest()).unwrap();
        let back: CostManifest = serde_json::from_str(&json).unwrap();
        let buf = [
            leaf(1.0, 0.0, 0.0), // a
            leaf(2.0, 0.0, 0.0), // b
            leaf(3.0, 0.0, 0.0), // c
            leaf(4.0, 0.0, 0.0), // d
        ];
        let mut scratch = Vec::new();
        let from_manifest = CostTree::aggregate(&back.nodes, &buf, &mut scratch)
            .m
            .time_ms;
        let direct = CostTree::aggregate(&tree.flatten(), &buf, &mut scratch)
            .m
            .time_ms;
        assert_eq!(from_manifest, direct);
        assert_eq!(from_manifest, 1.0 + 3.0 * (2.0 + 3.0) + 4.0);
        // The manifest carries the fold + slot names (reproducibility, not just labels).
        assert!(back
            .nodes
            .iter()
            .any(|n| matches!(n, FlatCostNode::Scale { n: 3, .. })));
        assert_eq!(back.slots.len(), 4);
    }

    #[test]
    fn aggregate_folds_scale_and_sums_siblings() {
        // sample = Sum( a, Scale{3}(Sum(b, c)), d ); slots [a, b, c, d].
        let flat = sample().flatten();
        let buf = [
            leaf(1.0, 10.0, 100.0), // a
            leaf(2.0, 20.0, 200.0), // b
            leaf(3.0, 30.0, 300.0), // c
            leaf(4.0, 40.0, 400.0), // d
        ];
        let mut scratch = Vec::new();
        let total = CostTree::aggregate(&flat, &buf, &mut scratch).m;
        // time/flops/bytes = a + 3·(b+c) + d (the fold multiplies the layer).
        assert_eq!(total.time_ms, 1.0 + 3.0 * (2.0 + 3.0) + 4.0);
        assert_eq!(total.flops, 10.0 + 3.0 * (20.0 + 30.0) + 40.0);
        assert_eq!(total.bytes, 100.0 + 3.0 * (200.0 + 300.0) + 400.0);
    }

    #[test]
    fn aggregate_max_takes_overlapped_time_but_sums_work() {
        // Max{overlap=2}( leaf x, leaf y ): time = max(x,y)/2, flops/bytes sum.
        let mut b = CostTreeBuilder::new();
        let root = CostNode::Max {
            overlap: 2.0,
            children: vec![
                b.leaf("x", "kx", serde_json::json!({})),
                b.leaf("y", "ky", serde_json::json!({})),
            ],
        };
        let flat = b.finish(root).flatten();
        let buf = [leaf(4.0, 10.0, 100.0), leaf(6.0, 20.0, 200.0)];
        let mut scratch = Vec::new();
        let total = CostTree::aggregate(&flat, &buf, &mut scratch).m;
        assert_eq!(total.time_ms, 6.0 / 2.0); // max(4, 6)/overlap
        assert_eq!(total.flops, 30.0); // work still sums (INV-4)
        assert_eq!(total.bytes, 300.0);
    }

    #[test]
    fn parallel_contends_only_when_two_streams_are_busy() {
        // Parallel( async leaf x, main leaf y ): x takes 8, y does 4 of its 6 meanwhile;
        // plain max when one is empty. The flat node and its JSON tag stay
        // `Parallel` so a consumer can tell streams from ranks.
        let contention = StreamContention {
            main_slowdown: 2.0,
            async_slowdowns: vec![(0.0, 2.0)].into(),
        };
        let mut b = CostTreeBuilder::new();
        let root = CostNode::Parallel {
            contention: Some(contention.clone()),
            children: vec![
                b.leaf("x", "kx", serde_json::json!({})),
                b.leaf("y", "ky", serde_json::json!({})),
            ],
        };
        let tree = b.finish(root);
        let flat = tree.flatten();
        assert_eq!(
            flat[0],
            FlatCostNode::Parallel {
                overlap: 1.0,
                contention: Some(contention),
                children: 1..3
            }
        );
        let buf = [leaf(4.0, 10.0, 100.0), leaf(6.0, 20.0, 200.0)];
        let mut scratch = Vec::new();
        let total = CostTree::aggregate(&flat, &buf, &mut scratch).m;
        assert_eq!(total.time_ms, 10.0);
        assert_eq!(total.flops, 30.0);
        assert_eq!(total.bytes, 300.0);
        let one_empty = [leaf(0.0, 0.0, 0.0), leaf(6.0, 20.0, 200.0)];
        let total = CostTree::aggregate(&flat, &one_empty, &mut scratch).m;
        assert_eq!(total.time_ms, 6.0);
        let json = serde_json::to_value(&tree.manifest().nodes[0]).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"Parallel": {
                "overlap": 1.0,
                "contention": {"main_slowdown": 2.0, "async_slowdowns": [[0.0, 2.0]]},
                "children": {"start": 1, "end": 3},
            }})
        );
        assert!(tree.describe().starts_with("Parallel{main ×2, async ×2}"));
    }

    #[test]
    fn aggregate_unions_coverage_flags_up_the_tree() {
        // One extrapolated leaf deep in the folded layer must surface at the root.
        let flat = sample().flatten();
        let mut buf = [
            leaf(1.0, 0.0, 0.0),
            leaf(2.0, 0.0, 0.0),
            leaf(3.0, 0.0, 0.0),
            leaf(4.0, 0.0, 0.0),
        ];
        buf[2].coverage = CoverageFlags::EXTRAPOLATED; // leaf c, inside Scale{3}
        let mut scratch = Vec::new();
        let total = CostTree::aggregate(&flat, &buf, &mut scratch);
        assert!(total.coverage.contains(CoverageFlags::EXTRAPOLATED));
        // A clean buffer leaves the root flag empty.
        buf[2].coverage = CoverageFlags::EMPTY;
        assert!(CostTree::aggregate(&flat, &buf, &mut scratch)
            .coverage
            .is_empty());
    }

    #[test]
    fn flatten_child_ranges_are_contiguous_and_forward() {
        let nodes = sample().flatten();
        // root Sum has 3 direct children in one contiguous block, all after root.
        let FlatCostNode::Sum { children } = &nodes[0] else {
            panic!("root must be Sum, got {:?}", nodes[0]);
        };
        assert_eq!(children.len(), 3);
        assert!(children.start > 0, "children come after the parent");
        // Exactly one Scale{n=3}; one leaf per slot.
        let scales = nodes
            .iter()
            .filter(|n| matches!(n, FlatCostNode::Scale { n: 3, .. }))
            .count();
        assert_eq!(scales, 1);
        let leaves = nodes
            .iter()
            .filter(|n| matches!(n, FlatCostNode::Leaf(_)))
            .count();
        assert_eq!(leaves, 4);
        // Every child range is in-bounds and strictly after its parent (BFS).
        for (i, node) in nodes.iter().enumerate() {
            let range = match node {
                FlatCostNode::Sum { children }
                | FlatCostNode::Max { children, .. }
                | FlatCostNode::Parallel { children, .. }
                | FlatCostNode::Scale { children, .. } => children.clone(),
                FlatCostNode::Leaf(_) => continue,
            };
            assert!(
                range.start > i,
                "parent {i} precedes its children {range:?}"
            );
            assert!(range.end <= nodes.len(), "child range {range:?} in bounds");
        }
    }
}
