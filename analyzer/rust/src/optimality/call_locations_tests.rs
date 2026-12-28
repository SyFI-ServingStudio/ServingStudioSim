//! Joining recorded calls with a location map: what must match, and what must fail.

use std::collections::BTreeMap;

use cost_tree::{
    Attribution, ContentionRule, FlatCostNode, LeafDesc, RankFold, SlotOrigin, TieBreak,
};
use serde_json::json;

use super::super::floors::{LayerStack, SemanticWork};
use super::super::location::{validate_mapping, LocationMap, LocationRule};
use super::super::prepare::KernelLocation;
use super::{join_doc, ManifestDoc};
use crate::trace::manifest::{Manifest, ManifestSection};

fn stack(tag: &str, layers: Option<&[u32]>) -> LayerStack {
    LayerStack {
        tag: tag.to_string(),
        staged: layers.is_none(),
        layers: layers.map(<[u32]>::to_vec),
    }
}

/// Two dense layers, three MoE layers and a proposer that runs twice: those of them that
/// have a row in `map`.
fn stacks(map: &LocationMap) -> Vec<LayerStack> {
    let mut stacks = vec![
        stack("dense", Some(&[0, 1])),
        stack("moe", Some(&[2, 3, 4])),
        stack("draft_first", None),
        stack("draft_next", None),
    ];
    let rows: Vec<&String> = map
        .locations
        .iter()
        .flat_map(|rule| &rule.semantics)
        .collect();
    stacks.retain(|stack| rows.iter().any(|row| super::owns(stack, row)));
    stacks
}

fn map(rules: &[(&str, &[&str])]) -> LocationMap {
    LocationMap {
        schema_version: 1,
        mapping_id: "test".to_string(),
        arch_types: vec!["test".to_string()],
        locations: rules
            .iter()
            .map(|(location, semantics)| LocationRule {
                location: location.to_string(),
                semantics: semantics.iter().map(|name| name.to_string()).collect(),
            })
            .collect(),
    }
}

/// `(call, leaf, layers)` per slot; every slot under one root.
fn doc(label: &str, calls: &[(&str, &str, &[u32])]) -> ManifestDoc {
    let slot = |(call, leaf, _): &(&str, &str, &[u32])| LeafDesc {
        name: format!("unified.{call}{leaf}"),
        kind: if call.contains("all_reduce") {
            "all_reduce"
        } else {
            "single_gemm"
        }
        .to_string(),
        kernel_config: json!({}),
    };
    let origin = |(call, _, layers): &(&str, &str, &[u32])| SlotOrigin {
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

fn join(
    map: &LocationMap,
    calls: &[(&str, &str, &[u32])],
) -> Result<(Vec<String>, LocationMap), String> {
    join_labeled("unified [forward]", map, calls, &[])
}

fn join_labeled(
    label: &str,
    map: &LocationMap,
    calls: &[(&str, &str, &[u32])],
    spelled: &[(&str, &[&str])],
) -> Result<(Vec<String>, LocationMap), String> {
    let spelled: BTreeMap<&str, Vec<String>> = spelled
        .iter()
        .map(|(call, endings)| (*call, endings.iter().map(|name| name.to_string()).collect()))
        .collect();
    let spelled = spelled
        .iter()
        .map(|(call, endings)| (*call, endings.as_slice()));
    let mut doc = doc(label, calls);
    let before = doc.clone();
    match join_doc(&mut doc, "test", &[map], &spelled.collect(), &stacks(map)) {
        Ok(joined) => {
            let slots = &doc.sections[0].manifest.slots;
            Ok((slots.iter().map(|slot| slot.name.clone()).collect(), joined))
        }
        Err(error) => {
            assert_eq!(names(&doc), names(&before), "a failed join must not rename");
            Err(format!("{error:#}"))
        }
    }
}

fn names(doc: &ManifestDoc) -> Vec<String> {
    let slots = &doc.sections[0].manifest.slots;
    slots.iter().map(|slot| slot.name.clone()).collect()
}

fn rows<'a>(map: &'a LocationMap, location: &str) -> Vec<&'a str> {
    let rule = map.locations.iter().find(|rule| rule.location == location);
    rule.unwrap_or_else(|| panic!("no location {location:?} in {map:?}"))
        .semantics
        .iter()
        .map(String::as_str)
        .collect()
}

fn assert_fails(result: Result<(Vec<String>, LocationMap), String>, expected: &str) {
    match result {
        Ok(joined) => panic!("must fail with {expected:?}, joined {joined:?}"),
        Err(error) => assert!(error.contains(expected), "{error}"),
    }
}

/// One norm per layer kind.
fn norms() -> LocationMap {
    map(&[
        ("unified.dense.norm", &["dense.norm"]),
        ("unified.moe.norm", &["moe.norm"]),
        ("unified.head", &["head"]),
    ])
}

#[test]
fn slots_with_one_name_go_to_their_own_layer_kinds() {
    let (names, map) = join(
        &norms(),
        &[
            ("norm", "", &[0, 1]),
            ("norm", "", &[2, 3, 4]),
            ("head", "", &[]),
        ],
    )
    .unwrap();
    assert_eq!(
        names,
        ["unified.dense.norm", "unified.moe.norm", "unified.head"]
    );
    assert_eq!(rows(&map, "unified.moe.norm"), ["moe.norm"]);
}

/// Pricing folded across the kinds: the time cannot be divided, so neither is the row.
#[test]
fn a_slot_over_two_layer_kinds_merges_their_locations() {
    let (names, map) = join(
        &norms(),
        &[("norm", "", &[0, 1, 2, 3, 4]), ("head", "", &[])],
    )
    .unwrap();
    let merged = "unified.dense.norm + unified.moe.norm";
    assert_eq!(names, [merged, "unified.head"]);
    assert_eq!(rows(&map, merged), ["dense.norm", "moe.norm"]);
    assert_eq!(map.locations.len(), 2);
}

#[test]
fn a_lost_call_or_layer_fails() {
    let dense: (&str, &str, &[u32]) = ("norm", "", &[0, 1]);
    let head: (&str, &str, &[u32]) = ("head", "", &[]);
    assert_fails(
        join(&norms(), &[dense, head]),
        "no call reaches \"unified.moe.norm\"",
    );
    assert_fails(
        join(&norms(), &[dense, ("norm", "", &[2, 4]), head]),
        "no call reaches \"unified.moe.norm\" in layers [3]",
    );
    assert_fails(
        join(&norms(), &[dense, ("norm", "", &[2, 3, 4, 5]), head]),
        "no location in layers [5]",
    );
}

/// Its layers choose among the locations a call may be named by; a call outside the layers
/// stands for all of them.
#[test]
fn a_call_spelled_several_ways() {
    let rules = map(&[
        ("unified.dense.input_norm", &["dense.input_norm"]),
        ("unified.moe.input_norm", &["moe.input_norm"]),
        ("unified.final_norm", &["final_norm"]),
    ]);
    let calls: &[(&str, &str, &[u32])] = &[("first", "", &[]), ("next", "", &[0, 1])];
    let calls = &[calls, &[("next", "", &[2, 3, 4])]].concat();
    let join = |spelled| join_labeled("unified [forward]", &rules, calls, spelled);
    let every = "unified.dense.input_norm + unified.moe.input_norm + unified.final_norm";
    let (names, joined) = join(&[
        ("first", &["input_norm", "final_norm"]),
        ("next", &["input_norm"]),
    ])
    .unwrap();
    assert_eq!(names, [every; 3]);
    assert_eq!(rows(&joined, every).len(), 3);

    let (names, _) = join(&[
        ("first", &["final_norm"]),
        ("next", &["other_norm", "input_norm"]),
    ])
    .unwrap();
    assert_eq!(
        names,
        [
            "unified.final_norm",
            "unified.dense.input_norm",
            "unified.moe.input_norm"
        ]
    );
}

/// A hand-written arch lists an alternative apart (the same kernels off the auxiliary
/// stream); the recording has no other name for it, or does not run it.
#[test]
fn an_unreached_location_without_rows_is_dropped() {
    let rules = map(&[
        ("unified.dense.norm", &["dense.norm"]),
        ("unified.dense.serial.norm", &[]),
    ]);
    let (names, joined) = join(&rules, &[("dense.norm", "", &[0, 1])]).unwrap();
    assert_eq!(names, ["unified.dense.norm"]);
    assert_eq!(joined.locations.len(), 1);
}

/// An empty row states that a kernel does no necessary work; a kernel no row names is an
/// error. Communication needs neither.
#[test]
fn one_call_with_two_leaves_needs_a_location_for_each() {
    let calls: &[(&str, &str, &[u32])] = &[
        ("indexer", ".logits", &[2, 3, 4]),
        ("indexer", ".topk", &[2, 3, 4]),
        ("moe_all_reduce", "", &[2, 3, 4]),
    ];
    let logits: (&str, &[&str]) = ("unified.moe.indexer.logits", &["moe.indexer"]);
    let (names, joined) = join(&map(&[logits, ("unified.moe.indexer.topk", &[])]), calls).unwrap();
    assert_eq!(
        names,
        [
            "unified.moe.indexer.logits",
            "unified.moe.indexer.topk",
            "unified.moe_all_reduce"
        ]
    );
    assert!(rows(&joined, "unified.moe.indexer.topk").is_empty());
    assert_fails(
        join(&map(&[logits]), calls),
        "call \"indexer.topk\" has no location",
    );
}

fn segment(name: &str) -> SemanticWork {
    SemanticWork {
        name: name.to_string(),
        flops: 1.0,
        bytes: 1.0,
        necessary_gpu_s: 1.0,
        compute_dtype: None,
    }
}

fn locations(names: &[String]) -> Vec<KernelLocation> {
    names
        .iter()
        .map(|name| KernelLocation {
            name: name.clone(),
            kind: "single_gemm".to_string(),
            is_communication: false,
        })
        .collect()
}

#[test]
fn one_leaf_over_two_rows_takes_both_and_no_row_is_billed_twice() {
    let calls: &[(&str, &str, &[u32])] = &[("fused_qkv_a", "", &[0, 1]), ("q_b", "", &[0, 1])];
    let labels = [
        segment("dense.q_a"),
        segment("dense.kv_a"),
        segment("dense.q_b"),
    ];
    let fused: (&str, &[&str]) = ("unified.dense.fused_qkv_a", &["dense.q_a", "dense.kv_a"]);
    let (names, joined) =
        join(&map(&[fused, ("unified.dense.q_b", &["dense.q_b"])]), calls).unwrap();
    assert_eq!(names.len(), 2);
    assert_eq!(rows(&joined, &names[0]), ["dense.q_a", "dense.kv_a"]);
    validate_mapping(&joined, &locations(&names), &labels).unwrap();

    let twice = map(&[fused, ("unified.dense.q_b", &["dense.q_b", "dense.kv_a"])]);
    let (names, joined) = join(&twice, calls).unwrap();
    let error = validate_mapping(&joined, &locations(&names), &labels).unwrap_err();
    assert!(format!("{error}").contains("more than once"), "{error}");
}

#[test]
fn an_ambiguous_call_fails() {
    let rules: &[(&str, &[&str])] = &[
        ("unified.prologue.copy", &["embedding"]),
        ("unified.epilogue.copy", &["head"]),
    ];
    assert_fails(
        join(&map(rules), &[("copy", "", &[])]),
        "fits several locations",
    );
}

/// `draft.lm_head` ends in `lm_head` too, and is the draft's.
#[test]
fn the_longest_call_owns_a_location() {
    let rules = map(&[
        ("unified.epilogue.lm_head", &["head"]),
        ("unified.draft.lm_head", &["draft_first.head"]),
    ]);
    let (names, _) = join(&rules, &[("lm_head", "", &[]), ("draft.lm_head", "", &[])]).unwrap();
    assert_eq!(names, ["unified.epilogue.lm_head", "unified.draft.lm_head"]);
    // Without the draft's call its location is not silently the target's.
    assert_fails(join(&rules, &[("lm_head", "", &[])]), "no call reaches");
}

/// A map that names a first layer apart, though its rows are the embedding's only.
#[test]
fn a_location_apart_without_layer_rows_joins_the_layers_it_repeats() {
    let rules = map(&[
        ("unified.first.norm", &["embedding"]),
        ("unified.dense.norm", &["dense.norm"]),
    ]);
    let (names, joined) = join(&rules, &[("norm", "", &[0]), ("norm", "", &[1])]).unwrap();
    let merged = "unified.first.norm + unified.dense.norm";
    assert_eq!(names, [merged, merged]);
    assert_eq!(rows(&joined, merged), ["embedding", "dense.norm"]);
}

#[test]
fn two_maps_fit_only_when_they_join_alike() {
    let calls: &[(&str, &str, &[u32])] = &[("norm", "", &[0, 1]), ("head", "", &[])];
    let one = map(&[
        ("unified.dense.norm", &["dense.norm"]),
        ("unified.head", &["head"]),
    ]);
    let same = map(&[("pp.dense.norm", &["dense.norm"]), ("pp.head", &["head"])]);
    let other = map(&[
        ("unified.dense.norm", &["dense.norm", "head"]),
        ("unified.head", &[]),
    ]);
    let join = |maps: &[&LocationMap]| {
        join_doc(
            &mut doc("unified [forward]", calls),
            "test",
            maps,
            &BTreeMap::new(),
            &stacks(maps[0]),
        )
    };
    join(&[&one, &same]).unwrap();
    let error = join(&[&one, &other]).unwrap_err();
    assert!(format!("{error}").contains("both fit"), "{error}");
}

/// A map written for one draft pass is not the map of a run with more.
#[test]
fn a_map_without_the_rows_of_a_stack_does_not_fit() {
    let single = map(&[("unified.draft.step_0.down", &["draft_first.down"])]);
    let mut run = stacks(&single);
    run.push(stack("draft_next", None));
    let mut doc = doc(
        "unified [forward]",
        &[("down", "", &[5]), ("down", "", &[6, 7])],
    );
    let error = join_doc(&mut doc, "test", &[&single], &BTreeMap::new(), &run).unwrap_err();
    assert!(
        format!("{error}").contains("no row of \"draft_next\""),
        "{error}"
    );
}

/// Nor is a map written for more passes the map of a run with one.
#[test]
fn a_map_with_the_rows_of_an_idle_stack_does_not_fit() {
    let several = map(&[
        ("unified.draft.step_0.down", &["draft_first.down"]),
        ("unified.draft.recurrent.down", &["draft_next.down"]),
    ]);
    let run = [
        stack("draft_first", Some(&[5])),
        stack("draft_next", Some(&[])),
    ];
    let mut doc = doc("unified [forward]", &[("down", "", &[5])]);
    let error = join_doc(&mut doc, "test", &[&several], &BTreeMap::new(), &run).unwrap_err();
    assert!(
        format!("{error}").contains("rows of the idle \"draft_next\""),
        "{error}"
    );
}

/// The target's and the proposer's calls may share a name: layers past the decoder's
/// are the proposer's.
#[test]
fn a_call_past_the_decoder_layers_is_the_proposers() {
    let rules = map(&[
        ("unified.mixer.down", &["mixer"]),
        ("unified.draft.mixer.down", &["draft_first.down"]),
    ]);
    let (names, _) = join(&rules, &[("mixer.down", "", &[]), ("mixer.down", "", &[5])]).unwrap();
    assert_eq!(names, ["unified.mixer.down", "unified.draft.mixer.down"]);
    assert_fails(join(&rules, &[("mixer.down", "", &[])]), "no call reaches");
}

/// A proposer's passes are not decoder layers, whatever numbers its recording gives them.
#[test]
fn proposer_calls_match_by_name_alone() {
    let rules = map(&[
        ("unified.dense.norm", &["dense.norm"]),
        ("unified.draft.step_0.down", &["draft_first.down"]),
        ("unified.draft.next.down", &["draft_next.down"]),
    ]);
    let (names, _) = join(&rules, &[("norm", "", &[0, 1]), ("down", "", &[0, 1])]).unwrap();
    assert_eq!(
        names[1],
        "unified.draft.step_0.down + unified.draft.next.down"
    );
}

#[test]
fn a_pipeline_stage_answers_for_its_own_layers() {
    let label = "unified pipeline stage 1 of 2 [layers 3..5]";
    let head: (&str, &str, &[u32]) = ("head", "", &[]);
    let (names, map) = join_labeled(label, &norms(), &[("norm", "", &[3, 4]), head], &[]).unwrap();
    assert_eq!(names, ["unified.moe.norm", "unified.head"]);
    assert_eq!(map.locations.len(), 2);
    assert_fails(
        join_labeled(label, &norms(), &[("norm", "", &[4]), head], &[]),
        "in layers [3]",
    );
}

/// An excluded call keeps its location and adds no time; so does a call whose `when` does
/// not hold, whose slot reads zero.
#[test]
fn excluded_and_skipped_slots_are_joined_and_add_nothing() {
    let rules = map(&[
        ("unified.dense.norm", &["dense.norm"]),
        ("unified.dense.proxy", &[]),
        ("unified.dense.prefill", &["dense.prefill"]),
    ]);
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
    join_doc(
        &mut doc,
        "test",
        &[&rules],
        &BTreeMap::new(),
        &stacks(&rules),
    )
    .unwrap();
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
            ("unified.dense.norm", 6.0),
            ("unified.dense.proxy", 0.0),
            ("unified.dense.prefill", 0.0),
        ])
    );
}
