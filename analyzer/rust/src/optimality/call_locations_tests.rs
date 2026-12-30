//! Joining recorded calls with a location map: what must match, and what must fail.

use std::collections::BTreeMap;

use cost_tree::{
    Attribution, ContentionRule, FlatCostNode, LeafDesc, RankFold, SlotOrigin, TieBreak,
};
use serde_json::json;

use super::super::floors::LayerStack;
use super::super::location::LocationMap;
use super::{join_doc, CallMap, CallRule, ManifestDoc};
use crate::trace::manifest::{Manifest, ManifestSection};

fn stack(tag: &str, layers: Option<&[u32]>) -> LayerStack {
    LayerStack {
        tag: tag.to_string(),
        layers: layers.map(<[u32]>::to_vec),
    }
}

/// Two dense layers and three MoE layers.
fn stacks() -> [LayerStack; 2] {
    [
        stack("dense", Some(&[0, 1])),
        stack("moe", Some(&[2, 3, 4])),
    ]
}

/// `(calls, semantic rows)` per location, and the calls without work.
fn map(rules: &[(&[&str], &[&str])], no_work: &[&str]) -> CallMap {
    let strings = |names: &[&str]| names.iter().map(|name| name.to_string()).collect();
    let rule = |(calls, semantics): &(&[&str], &[&str])| CallRule {
        calls: strings(calls),
        semantics: strings(semantics),
        optional: false,
    };
    CallMap {
        schema_version: 2,
        mapping_id: "test".to_string(),
        arch_types: vec!["test".to_string()],
        locations: rules.iter().map(rule).collect(),
        no_work: no_work.iter().map(|call| call.to_string()).collect(),
    }
}

type Call<'a> = (&'a str, &'a str, &'a [u32]);

/// `(call, leaf, layers)` per slot; every slot under one root.
fn doc(label: &str, calls: &[Call]) -> ManifestDoc {
    let slot = |(call, leaf, _): &Call| LeafDesc {
        name: format!("unified.{call}{leaf}"),
        kind: if call.contains("all_reduce") {
            "all_reduce"
        } else {
            "single_gemm"
        }
        .to_string(),
        kernel_config: json!({}),
    };
    let origin = |(call, _, layers): &Call| SlotOrigin {
        call: call.to_string(),
        layers: layers.to_vec(),
        calls: layers.len().max(1) as u32,
        ..SlotOrigin::default()
    };
    let mut nodes = vec![FlatCostNode::Sum {
        children: 1..calls.len() + 1,
    }];
    nodes.extend((0..calls.len()).map(FlatCostNode::Leaf));
    ManifestDoc {
        sections: vec![ManifestSection {
            section: "iter".to_string(),
            manifest: Manifest {
                slots: calls.iter().map(slot).collect(),
                node_labels: std::iter::once(Some(label.to_string()))
                    .chain(calls.iter().map(|_| None))
                    .collect(),
                nodes,
                contention_rule: ContentionRule::CURRENT,
                slot_origins: calls.iter().map(origin).collect(),
            },
        }],
    }
}

fn names(doc: &ManifestDoc) -> Vec<String> {
    let slots = &doc.sections[0].manifest.slots;
    slots.iter().map(|slot| slot.name.clone()).collect()
}

const UNIFIED: &str = "unified [forward]";

fn join(
    label: &str,
    map: CallMap,
    stacks: &[LayerStack],
    calls: &[Call],
) -> Result<(Vec<String>, LocationMap), String> {
    let mut doc = doc(label, calls);
    let before = names(&doc);
    match join_doc(&mut doc, "test", &[map], stacks) {
        Ok(joined) => Ok((names(&doc), joined)),
        Err(error) => {
            assert_eq!(names(&doc), before, "a failed join must not rename");
            Err(format!("{error:#}"))
        }
    }
}

fn rows<'a>(map: &'a LocationMap, location: &str) -> Vec<&'a str> {
    let rule = map.locations.iter().find(|rule| rule.location == location);
    let rule = rule.unwrap_or_else(|| panic!("no location {location:?} in {map:?}"));
    rule.semantics.iter().map(String::as_str).collect()
}

fn assert_fails(result: Result<(Vec<String>, LocationMap), String>, expected: &str) {
    match result {
        Ok(joined) => panic!("must fail with {expected:?}, joined {joined:?}"),
        Err(error) => assert!(error.contains(expected), "{error}"),
    }
}

/// One norm per layer kind.
fn norms() -> CallMap {
    map(
        &[
            (&["norm"], &["dense.norm"]),
            (&["norm"], &["moe.norm"]),
            (&["head"], &["head"]),
        ],
        &["copy"],
    )
}

const HEAD: Call = ("head", "", &[]);

#[test]
fn slots_with_one_name_go_to_their_own_layer_kinds() {
    let calls = [("norm", "", &[0, 1][..]), ("norm", "", &[2, 3, 4]), HEAD];
    let (names, map) = join(UNIFIED, norms(), &stacks(), &calls).unwrap();
    assert_eq!(
        names,
        ["unified.norm [dense]", "unified.norm [moe]", "unified.head"]
    );
    assert_eq!(rows(&map, "unified.norm [moe]"), ["moe.norm"]);
}

/// Pricing folds the kinds, so the map gives them one location.
#[test]
fn one_location_covers_two_layer_kinds_and_two_calls() {
    let rules: &[(&[&str], &[&str])] = &[(&["first", "norm"], &["dense.norm", "moe.norm"])];
    let calls: &[Call] = &[("first", "", &[]), ("norm", "", &[0, 1, 2, 3, 4])];
    let (names, joined) = join(UNIFIED, map(rules, &[]), &stacks(), calls).unwrap();
    let location = "unified.first + norm [dense, moe]";
    assert_eq!(names, [location; 2]);
    assert_eq!(rows(&joined, location), ["dense.norm", "moe.norm"]);
    assert_eq!(joined.locations.len(), 1);
}

#[test]
fn a_lost_call_or_layer_fails() {
    let dense: Call = ("norm", "", &[0, 1]);
    let fails = |calls: &[Call], expected| {
        assert_fails(join(UNIFIED, norms(), &stacks(), calls), expected);
    };
    fails(
        &[dense, HEAD],
        "no call reaches \"moe.norm\" in layers [2, 3, 4]",
    );
    fails(
        &[dense, ("norm", "", &[2, 4]), HEAD],
        "no call reaches \"moe.norm\" in layers [3]",
    );
    fails(
        &[dense, ("norm", "", &[2, 3, 4, 5]), HEAD],
        "no location in layers [5]",
    );
    // Folded over kinds the map keeps apart.
    fails(&[("norm", "", &[0, 1, 2, 3, 4]), HEAD], "several locations");
}

#[test]
fn an_optional_location_may_be_absent() {
    let mut rules = norms();
    rules.locations[1].optional = true;
    let calls = [("norm", "", &[0, 1][..]), HEAD];
    let (names, _) = join(UNIFIED, rules, &stacks(), &calls).unwrap();
    assert_eq!(names, ["unified.norm [dense]", "unified.head"]);
}

/// Communication needs no entry; any other call does.
#[test]
fn a_call_outside_every_location_must_be_listed() {
    let norm: &[Call] = &[("norm", "", &[0, 1]), ("norm", "", &[2, 3, 4]), HEAD];
    let layers: &[u32] = &[2, 3, 4];
    let calls = [norm, &[("copy", "", layers), ("all_reduce", "", layers)]].concat();
    let (names, joined) = join(UNIFIED, norms(), &stacks(), &calls).unwrap();
    assert_eq!(names[3..], ["unified.copy [moe]", "unified.all_reduce"]);
    assert!(rows(&joined, "unified.copy [moe]").is_empty());

    let calls = [norm, &[("indexer", ".topk", layers)]].concat();
    assert_fails(
        join(UNIFIED, norms(), &stacks(), &calls),
        "call \"indexer.topk\" has no location",
    );
}

/// The target's and the proposer's calls may share a name: the layers past the decoder's
/// are the proposer's.
#[test]
fn a_call_outside_the_layers_is_the_targets() {
    let rules: &[(&[&str], &[&str])] = &[(&["mixer"], &["mixer"]), (&["mixer"], &["draft.mixer"])];
    let draft = [stack("draft", Some(&[5]))];
    let calls: &[Call] = &[("mixer", "", &[]), ("mixer", "", &[5])];
    let (names, _) = join(UNIFIED, map(rules, &[]), &draft, calls).unwrap();
    assert_eq!(names, ["unified.mixer", "unified.mixer [draft]"]);
    assert_fails(
        join(UNIFIED, map(rules, &[]), &draft, &calls[..1]),
        "no call reaches",
    );
}

/// A proposer that names no layers matches by the call alone, whatever layer numbers its
/// recording gives it.
#[test]
fn a_stack_without_layers_matches_by_the_call() {
    let rules: &[(&[&str], &[&str])] =
        &[(&["norm"], &["dense.norm"]), (&["down"], &["draft.down"])];
    let stacks = [stack("dense", Some(&[0, 1])), stack("draft", None)];
    let calls: &[Call] = &[("norm", "", &[0, 1]), ("down", "", &[0, 1])];
    let (names, _) = join(UNIFIED, map(rules, &[]), &stacks, calls).unwrap();
    assert_eq!(names, ["unified.norm [dense]", "unified.down [draft]"]);
    assert_fails(
        join(UNIFIED, map(rules, &[]), &stacks, &calls[..1]),
        "no call reaches \"draft.down\"",
    );
}

/// The rows of a stack this deployment never runs are not its locations'.
#[test]
fn an_idle_stack_leaves_its_locations() {
    let rules: &[(&[&str], &[&str])] = &[(&["down"], &["first.down"]), (&["down"], &["next.down"])];
    let stacks = [stack("first", Some(&[5])), stack("next", Some(&[]))];
    let calls: &[Call] = &[("down", "", &[5])];
    let (names, joined) = join(UNIFIED, map(rules, &[]), &stacks, calls).unwrap();
    assert_eq!(names, ["unified.down [first]"]);
    assert_eq!(joined.locations.len(), 1);
}

#[test]
fn one_map_must_fit() {
    let mut doc = doc(UNIFIED, &[("norm", "", &[0, 1]), ("norm", "", &[2, 3, 4])]);
    let error = join_doc(&mut doc, "test", &[norms(), norms()], &stacks()).unwrap_err();
    assert!(format!("{error}").contains("all fit"), "{error}");
    let error = join_doc(&mut doc, "other", &[norms()], &stacks()).unwrap_err();
    assert!(
        format!("{error}").contains("no semantic location map"),
        "{error}"
    );
}

#[test]
fn a_pipeline_stage_answers_for_its_own_layers() {
    let label = "unified pipeline stage 1 of 2 [layers 3..5]";
    let calls: [Call; 2] = [("norm", "", &[3, 4]), HEAD];
    let (names, joined) = join(label, norms(), &stacks(), &calls).unwrap();
    assert_eq!(names, ["unified.norm [moe]", "unified.head"]);
    assert_eq!(joined.locations.len(), 2);
    let calls: [Call; 2] = [("norm", "", &[4]), HEAD];
    assert_fails(join(label, norms(), &stacks(), &calls), "in layers [3]");

    // One location over both kinds has only this stage's rows.
    let both: &[(&[&str], &[&str])] = &[(&["norm"], &["dense.norm", "moe.norm"])];
    let calls: &[Call] = &[("norm", "", &[3, 4])];
    let (names, joined) = join(label, map(both, &[]), &stacks(), calls).unwrap();
    assert_eq!(names, ["unified.norm [moe]"]);
    assert_eq!(rows(&joined, "unified.norm [moe]"), ["moe.norm"]);
}

/// An excluded call keeps its location and adds no time; so does a call whose `when` does
/// not hold, whose slot reads zero.
#[test]
fn excluded_and_skipped_slots_are_joined_and_add_nothing() {
    let rules = map(
        &[
            (&["norm"], &["dense.norm"]),
            (&["prefill"], &["dense.prefill"]),
        ],
        &["proxy"],
    );
    let calls: &[(&str, &str, &[u32])] = &[
        ("norm", "", &[0, 1]),
        ("proxy", "", &[0, 1]),
        ("prefill", "", &[0, 1]),
    ];
    let mut doc = doc("unified [forward]", calls);
    let manifest = &mut doc.sections[0].manifest;
    manifest.slot_origins[1].excluded = true;
    manifest.nodes = vec![
        FlatCostNode::Scale {
            n: 2,
            children: 1..2,
        },
        FlatCostNode::Sum { children: 2..5 },
        FlatCostNode::Leaf(0),
        FlatCostNode::Scale {
            n: 0,
            children: 5..6,
        },
        FlatCostNode::Leaf(2),
        FlatCostNode::Leaf(1),
    ];
    manifest.node_labels = vec![None; 6];
    join_doc(&mut doc, "test", &[rules], &stacks()[..1]).unwrap();
    let manifest = &doc.sections[0].manifest;
    let times = [3.0, 7.0, 0.0];
    let mut time_by_location = BTreeMap::new();
    let [total] = manifest.attribute(
        &mut Attribution::<1>::default(),
        0,
        RankFold::Slowest,
        TieBreak::First,
        1.0,
        |slot| [times[slot]],
        |slot, [time]| {
            *time_by_location
                .entry(manifest.slots[slot].name.as_str())
                .or_insert(0.0) += time;
        },
    );
    assert_eq!(total, 6.0);
    assert_eq!(
        time_by_location,
        BTreeMap::from([
            ("unified.norm [dense]", 6.0),
            ("unified.proxy [dense]", 0.0),
            ("unified.prefill [dense]", 0.0),
        ])
    );
}
