//! The format of `cost_manifest/worker_<pool_tag>_<worker_id>.json`: the simulator writes it and the analyzer reads it,
//! with the same types. Reading also accepts two older forms (see [`LeafDesc`]'s deserialization and
//! [`CostManifest::contention_rule`]).

use std::ops::Range;

use serde::{de, Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use crate::attribution::{Attribution, TieBreak};
use crate::fold::{contention_of, subtree_value, Duration, RankFold};
use crate::node::{ContentionRule, CostNode, FlatCostNode};

/// Per-slot manifest entry: the dotted leaf name plus its kernel identity. Slot
/// index = position in the `slot_*` parquet list columns. `kernel_config` is
/// authoritative machine-readable input; display summaries are derived at
/// presentation boundaries rather than duplicated here.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LeafDesc {
    pub name: String,
    pub kind: String,
    pub kernel_config: Value,
}

#[derive(Deserialize)]
struct WireLeafDesc {
    name: String,
    kind: String,
    #[serde(default)]
    kernel_config: Option<Value>,
    #[serde(default)]
    config: Option<String>,
    #[serde(default)]
    backends: Vec<String>,
}

impl<'de> Deserialize<'de> for LeafDesc {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = WireLeafDesc::deserialize(deserializer)?;
        let mut kernel_config = match wire.kernel_config {
            Some(Value::Object(config)) => config,
            Some(_) => {
                return Err(de::Error::custom(
                    "field `kernel_config` must be a JSON object",
                ));
            }
            None => {
                let legacy_config = wire.config.ok_or_else(|| {
                    de::Error::custom("missing field `kernel_config` (or legacy `config`)")
                })?;
                let mut config = Map::new();
                // The retired field is display text, not a parseable identity. Keep
                // it verbatim so archived manifests remain inspectable without
                // guessing structure from strings such as `n=... k=...`.
                config.insert("config".to_owned(), Value::String(legacy_config));
                config
            }
        };

        // Some transition-era manifests carry a structured kernel config but
        // still keep the slot-backend index space at the old top level. Normalize
        // that representation at the read boundary; current manifests remain
        // authoritative when they already contain `kernel_config.backends`.
        if !kernel_config.contains_key("backends") && !wire.backends.is_empty() {
            kernel_config.insert(
                "backends".to_owned(),
                Value::Array(wire.backends.into_iter().map(Value::String).collect()),
            );
        }

        Ok(Self {
            name: wire.name,
            kind: wire.kind,
            kernel_config: Value::Object(kernel_config),
        })
    }
}

impl LeafDesc {
    /// Ordered best-of-N candidates. Their JSON array position is the index space
    /// of `cost_log.slot_backend`; no duplicate manifest field is maintained.
    pub fn backends(&self) -> Vec<String> {
        self.kernel_config
            .get("backends")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect()
    }
}

/// Which recorded calls one slot prices. Slots of a tree compiled from a recording
/// carry it; a call that mints several leaves appears on each of them, and the
/// slot's name holds the leaf's role: `<model>.<call>[.<leaf>]`.
///
/// Layers are numbers only. Which kind of layer a number is belongs to the model
/// definition (`model/work`), not to how the compiler folded them. Rows of
/// `cost_log` and the tree's `Scale` already cover every call: `calls` explains the
/// `Scale` and must never be multiplied in again.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotOrigin {
    pub call: String,
    /// Layers the calls ran in, in recording order; empty outside any layer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<u32>,
    /// Recorded calls folded into this slot.
    pub calls: u32,
    /// Rank index in each enclosing rank region, outermost first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ranks: Vec<u32>,
    /// CUDA stream, when it is not the default one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<String>,
    /// Priced but left out of the total (`Scale{0}` in the tree).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub excluded: bool,
}

/// Serializable description of one compiled cost tree. Pairs the ordered leaf
/// [`slots`](Self::slots) (the position→name/kind/config map for the parquet
/// `slot_*` list columns) with the flattened aggregation [`nodes`](Self::nodes), so
/// a consumer reading a `cost_log/` row can fold that row's `slot_time_ms` back to
/// `total_time_ms` with [`Self::node_time_ns`].
///
/// [`node_labels`](Self::node_labels) recovers the composite identity that
/// flattening drops: `node_labels[i]` is the [`CostNode::Labeled`] line (worklet
/// kind + partition annotation) that wrapped the node now at flat index `i`, or
/// `None`. This is what lets a downstream analyzer group slots into semantic
/// subtrees (e.g. "the attention composite") *structurally*, without parsing dotted
/// slot names. The label rides only this sidecar — never [`FlatCostNode`] or the
/// hot-path aggregate (INV-5: names stay off the hot path).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CostManifest {
    pub slots: Vec<LeafDesc>,
    pub nodes: Vec<FlatCostNode>,
    pub node_labels: Vec<Option<String>>,
    /// The contention rule of the simulator that wrote this log. Older logs lack the field and are recomputed with the
    /// old rule.
    #[serde(default)]
    pub contention_rule: ContentionRule,
    /// Per slot, the recorded calls it prices; empty for a tree built without a recording.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slot_origins: Vec<SlotOrigin>,
}

impl CostManifest {
    /// A tree compiled by the current simulator.
    pub fn of_tree(slots: Vec<LeafDesc>, root: &CostNode) -> Self {
        let (nodes, node_labels) = root.flatten();
        CostManifest {
            slots,
            nodes,
            node_labels,
            contention_rule: ContentionRule::CURRENT,
            slot_origins: Vec::new(),
        }
    }

    pub fn with_slot_origins(self, slot_origins: Vec<SlotOrigin>) -> Self {
        assert!(slot_origins.is_empty() || slot_origins.len() == self.slots.len());
        CostManifest {
            slot_origins,
            ..self
        }
    }

    /// A model that compiled no tree.
    pub fn empty() -> Self {
        CostManifest {
            slots: Vec::new(),
            nodes: Vec::new(),
            node_labels: Vec::new(),
            contention_rule: ContentionRule::CURRENT,
            slot_origins: Vec::new(),
        }
    }

    /// Duration (ns) of the subtree rooted at node `index`, folded the way the sim
    /// folded it. Ancestor `Scale`s are NOT applied (this is the node's own local
    /// fold). The root's value reproduces `total_time_ms` up to per-leaf ns
    /// rounding. A slot missing from `slot_ns` counts as 0.
    pub fn node_time_ns(&self, index: usize, slot_ns: &[i64]) -> i64 {
        subtree_value(&self.nodes, index, self.contention_rule, &|slot| {
            slot_ns.get(slot).copied().unwrap_or(0)
        })
    }

    /// The child of `Max` / `Parallel` node `index` that ends last; the last of equals.
    pub fn critical_child(&self, index: usize, slot_ns: &[i64]) -> usize {
        let node = &self.nodes[index];
        let time_ns = |child: usize| self.node_time_ns(child, slot_ns);
        let longest = |children: Range<usize>| {
            let fallback = children.start;
            children
                .max_by_key(|&child| time_ns(child))
                .unwrap_or(fallback)
        };
        let children = node.children();
        let Some(contention) = contention_of(node, self.contention_rule) else {
            return longest(children);
        };
        let main = children.end - 1;
        let slowest_async = longest(children.start..main);
        let window = contention.window(time_ns(slowest_async).to_ms(), time_ns(main).to_ms());
        if window.async_ends_last {
            slowest_async
        } else {
            main
        }
    }

    /// [`Attribution::attribute`] with this log's contention rule.
    #[allow(clippy::too_many_arguments)]
    pub fn attribute<const R: usize>(
        &self,
        buffers: &mut Attribution<R>,
        root: usize,
        ranks: RankFold,
        ties: TieBreak,
        scale: f64,
        leaf: impl Fn(usize) -> [f64; R],
        visit: impl FnMut(usize, [f64; R]),
    ) -> [f64; R] {
        buffers.attribute(
            &self.nodes,
            root,
            self.contention_rule,
            ranks,
            ties,
            scale,
            leaf,
            visit,
        )
    }
}

/// One named section of a [`CostManifestDoc`]. `manifest` is `#[serde(flatten)]`,
/// so a section serializes as `{"section": "attn", "slots": [...], "nodes": [...],
/// ...}` — the [`CostManifest`] fields sit alongside `section`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CostManifestSection {
    pub section: String,
    #[serde(flatten)]
    pub manifest: CostManifest,
}

/// The per-worker sidecar: one or more named building-block **sections**, each a
/// [`CostManifest`]. The iter-wise path writes a single `iter` section (the whole
/// fused iteration); the AFD layer-wise path writes one section per cost group
/// (`attn` on the attn side; `prologue` / `pre_attn` / `post_attn` / `epilogue` on
/// the ffn side), because those are distinct compiled trees with different slot
/// sets. A `cost_log` row's `section` field selects which section interprets that
/// row's `slot_*` lists — so different-shaped sections coexist in one per-worker
/// stream (the `slot_time_ms` list is already variable-length per row).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CostManifestDoc {
    pub sections: Vec<CostManifestSection>,
}

impl CostManifestDoc {
    /// A single-section doc — the iter-wise form (`section = "iter"`), and the
    /// back-compat wrapper for any model exposing one tree.
    pub fn single(section: impl Into<String>, manifest: CostManifest) -> Self {
        let mut doc = Self::empty();
        doc.push(section, manifest);
        doc
    }

    /// An empty doc — a model with no compiled tree (cost_log disabled).
    pub fn empty() -> Self {
        Self {
            sections: Vec::new(),
        }
    }

    /// Append a named section (the AFD ffn side builds up `prologue` / `pre_attn`
    /// / `post_attn` / `epilogue`).
    pub fn push(&mut self, section: impl Into<String>, manifest: CostManifest) {
        self.sections.push(CostManifestSection {
            section: section.into(),
            manifest,
        });
    }

    /// The sub-manifest for `section`, or `None` if this worker has no such
    /// section (a `cost_log` row tagged with a section its manifest lacks).
    pub fn section(&self, name: &str) -> Option<&CostManifest> {
        self.sections
            .iter()
            .find(|s| s.section == name)
            .map(|s| &s.manifest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::StreamContention;

    /// A manifest from before the contention fix (no `contention_rule`): it divided by overlap even when the shared
    /// expert's stream was empty.
    const BEFORE_CONTENTION_FIX: &str = r#"{"sections": [{
      "section": "iter",
      "slots": [
        {"name": "m.shared", "kind": "single_gemm", "kernel_config": {"n": {"value": 128256}, "backends": ["torch_linear"]}},
        {"name": "m.routed", "kind": "grouped_gemm", "kernel_config": {"backends": ["torch"]}}
      ],
      "nodes": [
        {"Scale": {"n": 2, "children": {"start": 1, "end": 2}}},
        {"Parallel": {"overlap": 0.5, "children": {"start": 2, "end": 4}}},
        {"Leaf": 0},
        {"Leaf": 1}
      ],
      "node_labels": ["layer", null, null, null]
    }]}"#;

    #[test]
    fn a_manifest_without_the_rule_field_folds_with_the_old_rule() {
        let doc: CostManifestDoc = serde_json::from_str(BEFORE_CONTENTION_FIX).unwrap();
        let old = doc.section("iter").unwrap();
        assert!(doc.section("missing").is_none());
        assert_eq!(old.slots[0].backends(), ["torch_linear"]);
        assert_eq!(old.contention_rule, ContentionRule::AlwaysDivide);
        assert_eq!(old.node_time_ns(0, &[0, 10]), 40);
        assert_eq!(old.node_time_ns(0, &[1, 10]), 40);
    }

    /// Rule `busy_streams`: divides by overlap only when both streams have work.
    #[test]
    fn a_busy_streams_manifest_keeps_its_rule() {
        let written = BEFORE_CONTENTION_FIX.replace(
            r#""node_labels""#,
            r#""contention_rule": "busy_streams", "node_labels""#,
        );
        let doc: CostManifestDoc = serde_json::from_str(&written).unwrap();
        let old = doc.section("iter").unwrap();
        assert_eq!(old.node_time_ns(0, &[0, 10]), 20);
        assert_eq!(old.node_time_ns(0, &[1, 10]), 40);
    }

    #[test]
    fn a_new_manifest_records_the_current_rule_and_round_trips() {
        let root = CostNode::Parallel {
            contention: Some(StreamContention {
                main_slowdown: 2.0,
                async_slowdowns: vec![(0.0, 4.0)].into(),
            }),
            children: vec![CostNode::Leaf(0), CostNode::Leaf(1)],
        };
        let slot = |name: &str| LeafDesc {
            name: name.to_owned(),
            kind: "k".to_owned(),
            kernel_config: serde_json::json!({}),
        };
        let doc = CostManifestDoc::single(
            "iter",
            CostManifest::of_tree(vec![slot("a"), slot("b")], &root),
        );
        let json = serde_json::to_value(&doc).unwrap();
        assert_eq!(json["sections"][0]["contention_rule"], "overlap_only");
        let back: CostManifestDoc = serde_json::from_value(json).unwrap();
        assert_eq!(back, doc);
        assert_eq!(back.sections[0].manifest.node_time_ns(0, &[0, 10]), 10);
        // 10 + 1 × 4 × (1 - 1/2)
        assert_eq!(back.sections[0].manifest.node_time_ns(0, &[1, 10]), 12);
        // Alone the default stream is longer, but the slowed async stream ends last.
        assert_eq!(back.sections[0].manifest.critical_child(0, &[1, 10]), 2);
        assert_eq!(back.sections[0].manifest.critical_child(0, &[8, 10]), 1);
    }

    #[test]
    fn legacy_leaf_normalizes_config_and_top_level_backends() {
        let leaf: LeafDesc = serde_json::from_str(
            r#"{
                "name": "m.qkv",
                "kind": "single_gemm",
                "config": "backends=torch,torch_linear n=6144 k=4096",
                "backends": ["torch", "torch_linear"]
            }"#,
        )
        .expect("deserialize legacy leaf");

        assert_eq!(
            leaf.kernel_config,
            serde_json::json!({
                "config": "backends=torch,torch_linear n=6144 k=4096",
                "backends": ["torch", "torch_linear"],
            })
        );
        assert_eq!(leaf.backends(), ["torch", "torch_linear"]);
    }

    #[test]
    fn structured_config_wins_while_legacy_backends_fill_only_a_missing_list() {
        let transitional: LeafDesc = serde_json::from_str(
            r#"{
                "name": "m.qkv",
                "kind": "single_gemm",
                "kernel_config": {"n": 6144},
                "config": "retired display text",
                "backends": ["torch_linear"]
            }"#,
        )
        .expect("deserialize transitional leaf");
        assert_eq!(
            transitional.kernel_config,
            serde_json::json!({"n": 6144, "backends": ["torch_linear"]})
        );

        let current: LeafDesc = serde_json::from_str(
            r#"{
                "name": "m.qkv",
                "kind": "single_gemm",
                "kernel_config": {"n": 6144, "backends": ["cutlass"]},
                "backends": ["torch_linear"]
            }"#,
        )
        .expect("deserialize current leaf with a redundant legacy field");
        assert_eq!(current.backends(), ["cutlass"]);
    }
}
