//! Reading a worker's cost manifest. The format, the node types and every timing
//! rule (fold, contention, attribution) live in the `cost-tree` crate, which the
//! simulator evaluates with too; this module only names the pieces the analyzer
//! uses and adds the critical-child pick its views share.

use std::ops::Range;

pub(crate) use cost_tree::{Attribution, RankFold, TieBreak};
pub use cost_tree::{
    CostManifest as Manifest, CostManifestDoc as ManifestDoc,
    CostManifestSection as ManifestSection, FlatCostNode,
};

/// The child of a `Max`/`Parallel` that takes longest: the critical path through
/// it. On an exact tie the last such child, as `max_by_key` picks. Placement, the
/// worker CostTree's `critical` and every other critical-path pick share this so
/// they name the same child.
pub(crate) fn critical_child(m: &Manifest, children: Range<usize>, slot_ns: &[i64]) -> usize {
    children
        .max_by_key(|&c| m.node_time_ns(c, slot_ns))
        .expect("Max/Parallel node has at least one child")
}

#[cfg(test)]
mod tests {
    use super::*;
    use cost_tree::ContentionRule;

    /// A trimmed but structurally real per-worker cost manifest doc (dense Llama3,
    /// a single `iter` section, 2 slots + a Scale fold), pinning the exact JSON the
    /// sim emits. If the sim's serde representation drifts (the `sections` wrapper,
    /// the flattened section tag, enum tag style, Range shape, field names), this
    /// fails — that's the drift guard.
    const SAMPLE: &str = r#"{
      "sections": [
        {
          "section": "iter",
          "slots": [
            {"name": "m.embedding", "kind": "elementwise", "kernel_config": {"hidden": {"value": 4096, "expression": "hidden", "bindings": {"hidden": 4096}}, "backends": ["torch"]}},
            {"name": "m.lm_head", "kind": "single_gemm", "kernel_config": {"n": {"value": 128256, "expression": null, "bindings": {}}, "k": {"value": 4096, "expression": null, "bindings": {}}, "backends": ["torch_linear"]}}
          ],
          "nodes": [
            {"Sum": {"children": {"start": 1, "end": 3}}},
            {"Leaf": 0},
            {"Scale": {"n": 32, "children": {"start": 3, "end": 4}}},
            {"Leaf": 1}
          ],
          "node_labels": ["m [dense local, 32 layers]", null, null, null]
        }
      ]
    }"#;

    #[test]
    fn sample_manifest_round_trips() {
        let doc: ManifestDoc =
            serde_json::from_str(SAMPLE).expect("deserialize sample manifest doc");
        assert_eq!(doc.sections.len(), 1);
        assert_eq!(doc.sections[0].section, "iter");
        let m = doc.section("iter").expect("iter section present");
        assert!(doc.section("missing").is_none());
        assert_eq!(m.slots.len(), 2);
        assert_eq!(m.slots[1].kind, "single_gemm");
        assert_eq!(m.slots[0].backends(), vec!["torch".to_owned()]);
        assert_eq!(m.slots[1].backends(), vec!["torch_linear".to_owned()]);
        assert_eq!(
            m.nodes[0],
            FlatCostNode::Sum { children: 1..3 },
            "Sum children must deserialize from {{start,end}}"
        );
        assert_eq!(m.nodes[1], FlatCostNode::Leaf(0));
        assert_eq!(
            m.nodes[2],
            FlatCostNode::Scale {
                n: 32,
                children: 3..4
            }
        );
        assert_eq!(
            m.node_labels[0].as_deref(),
            Some("m [dense local, 32 layers]")
        );
    }

    #[test]
    fn balanced_fold_takes_the_mean_over_ranks() {
        // Sum[ Max{overlap:1}[ Leaf0, Leaf1 ], Scale{n:3}[ Leaf2 ] ].
        let m = Manifest {
            slots: Vec::new(), // slot descs unused by the fold
            nodes: vec![
                FlatCostNode::Sum { children: 1..3 },
                FlatCostNode::Max {
                    overlap: 1.0,
                    children: 3..5,
                },
                FlatCostNode::Scale {
                    n: 3,
                    children: 5..6,
                },
                FlatCostNode::Leaf(0),
                FlatCostNode::Leaf(1),
                FlatCostNode::Leaf(2),
            ],
            node_labels: Vec::new(),
            contention_rule: ContentionRule::CURRENT,
            slot_origins: Vec::new(),
        };
        let slot_ns = [10i64, 20, 5];
        let mut contribution = [0.0f64; 3];
        let [balanced] = m.attribute(
            &mut Attribution::<1>::default(),
            0,
            RankFold::Balanced,
            TieBreak::Split,
            1.0,
            |slot| [slot_ns[slot] as f64],
            |slot, [c]| contribution[slot] += c,
        );
        // Mean over the Max pair: 0.5·t0 + 0.5·t1 + 3·t2, attributed per leaf,
        // whereas node_time takes the Max (straggler) → max(t0,t1) + 3·t2.
        assert_eq!(balanced, 0.5 * 10.0 + 0.5 * 20.0 + 3.0 * 5.0); // 30.0
        assert_eq!(contribution, [5.0, 10.0, 15.0]);
        assert_eq!(m.node_time_ns(0, &slot_ns), 20 + 3 * 5); // 35 (max branch)
    }

    #[test]
    fn balanced_fold_keeps_parallel_streams_at_their_wallclock_per_rung() {
        // Scale{2}[ Sum[ Parallel{overlap:0.5}[ Leaf0, Sum[Leaf1, Leaf2] ], Leaf3 ] ].
        let m = Manifest {
            slots: Vec::new(),
            nodes: vec![
                FlatCostNode::Scale {
                    n: 2,
                    children: 1..2,
                },
                FlatCostNode::Sum { children: 2..4 },
                FlatCostNode::Parallel {
                    overlap: 0.5,
                    children: 4..6,
                },
                FlatCostNode::Leaf(3),
                FlatCostNode::Leaf(0),
                FlatCostNode::Sum { children: 6..8 },
                FlatCostNode::Leaf(1),
                FlatCostNode::Leaf(2),
            ],
            node_labels: Vec::new(),
            contention_rule: ContentionRule::CURRENT,
            slot_origins: Vec::new(),
        };
        // Rung 0: stream A (slot 0) = 8 is slower than B (1+2 = 3).
        // Rung 1: A drops to 1, so B (3) becomes the critical stream.
        // Rung 2: an exact tie (3 vs 3) splits evenly.
        let leaf = [
            [8.0, 1.0, 3.0],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [4.0, 4.0, 4.0],
        ];
        let mut contribution = [[0.0f64; 3]; 4];
        let value = m.attribute(
            &mut Attribution::<3>::default(),
            0,
            RankFold::Balanced,
            TieBreak::Split,
            1.0,
            |slot| leaf[slot],
            |slot, c| {
                for r in 0..3 {
                    contribution[slot][r] += c[r];
                }
            },
        );
        assert_eq!(
            value,
            [
                2.0 * (8.0 / 0.5 + 4.0),
                2.0 * (3.0 / 0.5 + 4.0),
                2.0 * (3.0 / 0.5 + 4.0)
            ]
        );
        // The node equals node_time's wallclock: Parallel never reads as imbalance.
        let slot_ns = [8i64, 1, 2, 4];
        assert_eq!(m.node_time_ns(0, &slot_ns) as f64, value[0]);
        // An empty stream contends with nobody: no overlap in either fold.
        let one_empty = [0i64, 1, 2, 4];
        let [alone] = m.attribute(
            &mut Attribution::<1>::default(),
            0,
            RankFold::Balanced,
            TieBreak::Split,
            1.0,
            |slot| [one_empty[slot] as f64],
            |_, _| {},
        );
        assert_eq!(alone, 2.0 * (3.0 + 4.0));
        assert_eq!(m.node_time_ns(0, &one_empty) as f64, alone);
        assert_eq!(contribution[0], [32.0, 0.0, 6.0]);
        assert_eq!(contribution[1], [0.0, 4.0, 2.0]);
        assert_eq!(contribution[2], [0.0, 8.0, 4.0]);
        assert_eq!(contribution[3], [8.0, 8.0, 8.0]);
        for r in 0..3 {
            let total: f64 = contribution.iter().map(|c| c[r]).sum();
            assert_eq!(total, value[r], "rung {r} contributions reconcile");
        }
    }
}
