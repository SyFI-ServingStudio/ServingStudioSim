//! Semantic location names for the slots of a recorded (Unison DSL) tree.
//!
//! A hand-written arch names its slots after the locations of its location map,
//! layer kind included (`unified.kda_moe.kda.in_proj`). A recording names a slot
//! `<model>.<call>[.<leaf>]`, and layers priced alike are one slot, so neither the
//! layer kind nor its semantic rows can be read from the name. The slot's origin
//! (`CostManifest::slot_origins`) says which layers it stands for, the model
//! definition (`model.work`) says which layers each semantic row covers, and this
//! module joins the two: each slot takes the name of the location that ends in its
//! call and leaf and covers its layers.
//!
//! - The longest call a location ends in owns it.
//! - A call the recording spells differently is translated by
//!   `model/work/call_names/*.json`, once per model family. A call outside the
//!   layers that is spelled several ways stands for all those locations, and they
//!   become one like the merged ones below.
//! - Pricing may fold layers the map keeps apart, and the map may keep apart layers
//!   the model definition does not. The slot's time cannot be divided between those
//!   locations, so they become one: `a + b`, with the semantic rows of both.
//! - The join must be total: a slot without a location (a location with no semantic
//!   rows is one), a location with rows no call reaches, or a layer of a row no call
//!   covers leaves the worker unattributed.
//!
//! A manifest without origins is untouched.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;

use crate::trace::manifest::ManifestDoc;

use super::floors::{self, LayerStack};
use super::location::{read_json_directory, LocationCatalog, LocationMap, LocationRule};
use super::pipeline::{manifest_stage, PipelineStage};
use super::prepare::is_communication_kind;

type WorkerKey = (String, u16);

/// The location map of each recorded worker, or why it has none. Workers whose
/// manifests carry no origins are absent.
#[derive(Default)]
pub(super) struct CallMaps(BTreeMap<WorkerKey, Result<LocationMap, String>>);

impl CallMaps {
    pub(super) fn get(&self, pool_tag: &str, worker_id: u16) -> Option<Result<&LocationMap>> {
        let map = self.0.get(&(pool_tag.to_string(), worker_id))?;
        Some(map.as_ref().map_err(|reason| anyhow!("{reason}")))
    }
}

/// How one model family's recording spells the calls of its location maps.
#[derive(Deserialize)]
struct CallNames {
    arch_types: Vec<String>,
    /// `<call>[.<leaf>]` -> the end of the location's name.
    calls: BTreeMap<String, Endings>,
}

/// Several endings: the maps of one family name the call differently, or a call outside
/// the layers does the work of several locations (SGLang's first input norm: every
/// later one is computed by the layer before). Such a call makes them one location.
#[derive(Deserialize)]
#[serde(untagged)]
enum Endings {
    One(String),
    Several(Vec<String>),
}

impl Endings {
    fn as_slice(&self) -> &[String] {
        match self {
            Endings::One(ending) => std::slice::from_ref(ending),
            Endings::Several(endings) => endings,
        }
    }
}

/// The endings of each call that is spelled differently.
type CallEndings<'a> = BTreeMap<&'a str, &'a [String]>;

/// One priced, non-communication slot.
struct Slot<'a> {
    name: &'a str,
    /// `<call>[.<leaf>]`: the name without the model's.
    call: &'a str,
    layers: &'a [u32],
    /// It stands for every location it could belong to ([`Endings::Several`]).
    takes_all: bool,
}

/// What a location's semantic rows cover.
struct Reach {
    /// `None` when no row belongs to a stack that names its layers.
    layers: Option<BTreeSet<u32>>,
    /// Some row belongs to a staged stack (a proposer), outside the decoder.
    staged: bool,
}

/// Rename every recorded worker's slots to their semantic locations and return each
/// worker's map. A worker that cannot be joined keeps its call names.
pub(super) fn name_call_locations(
    repo_root: Option<&Path>,
    log_dir: &Path,
    manifests_by_worker: &mut BTreeMap<WorkerKey, ManifestDoc>,
) -> CallMaps {
    let recorded: Vec<WorkerKey> = manifests_by_worker
        .iter()
        .filter(|(_, doc)| {
            let mut sections = doc.sections.iter();
            sections.any(|section| !section.manifest.slot_origins.is_empty())
        })
        .map(|(worker_key, _)| worker_key.clone())
        .collect();
    if recorded.is_empty() {
        return CallMaps::default();
    }
    let inputs = (|| -> Result<_> {
        let repo_root = repo_root.context("repo root unavailable for semantic-location maps")?;
        let pools: BTreeSet<&str> = recorded.iter().map(|(pool, _)| pool.as_str()).collect();
        let directory = repo_root.join("model/work/call_names");
        Ok((
            LocationCatalog::load(repo_root, log_dir)?,
            read_json_directory::<CallNames>(&directory)?,
            floors::layer_stacks(log_dir, &pools.into_iter().collect::<Vec<_>>())?,
        ))
    })();
    let mut call_maps = CallMaps::default();
    for worker_key in recorded {
        let doc = manifests_by_worker
            .get_mut(&worker_key)
            .expect("a recorded worker has a manifest");
        let joined = match &inputs {
            Err(error) => Err(format!("{error:#}")),
            Ok((catalog, call_names, stacks_by_pool)) => (|| {
                let pool_tag = worker_key.0.as_str();
                let stacks = match stacks_by_pool.get(pool_tag) {
                    Some(Ok(stacks)) => stacks,
                    Some(Err(error)) => bail!("model.work layer stacks: {error}"),
                    None => bail!("model.work returned no layer stacks for {pool_tag:?}"),
                };
                let (arch_type, maps) = catalog.maps_of_pool(pool_tag)?;
                let calls = call_names
                    .iter()
                    .filter(|names| names.arch_types.iter().any(|name| name == arch_type))
                    .flat_map(|names| &names.calls)
                    .map(|(call, endings)| (call.as_str(), endings.as_slice()))
                    .collect();
                join_doc(doc, arch_type, &maps, &calls, stacks)
            })()
            .map_err(|error| format!("{error:#}")),
        };
        call_maps.0.insert(worker_key, joined);
    }
    call_maps
}

/// Join one worker's manifest with the one map of its arch that fits, and rename its
/// slots.
fn join_doc(
    doc: &mut ManifestDoc,
    arch_type: &str,
    maps: &[&LocationMap],
    calls: &CallEndings,
    stacks: &[LayerStack],
) -> Result<LocationMap> {
    let stage = manifest_stage(doc)?;
    let mut slots = Vec::new();
    let mut positions = Vec::new();
    for (section_index, section) in doc.sections.iter().enumerate() {
        let manifest = &section.manifest;
        if manifest.slot_origins.len() != manifest.slots.len() {
            bail!("section {:?} has slots without an origin", section.section);
        }
        for (slot_index, (leaf, origin)) in manifest
            .slots
            .iter()
            .zip(&manifest.slot_origins)
            .enumerate()
        {
            if is_communication_kind(&leaf.kind) {
                continue;
            }
            let start = leaf
                .name
                .find(&format!(".{}", origin.call))
                .with_context(|| format!("slot {:?} is not named by its call", leaf.name))?;
            slots.push(Slot {
                name: &leaf.name,
                call: &leaf.name[start + 1..],
                layers: &origin.layers,
                takes_all: origin.layers.is_empty()
                    && calls
                        .get(&leaf.name[start + 1..])
                        .is_some_and(|endings| endings.len() > 1),
            });
            positions.push((section_index, slot_index));
        }
    }
    let mut fits = Vec::new();
    let mut misfits = Vec::new();
    for map in maps {
        match join_map(map, &slots, calls, stacks, stage) {
            Ok(joined) => fits.push(joined),
            Err(error) => misfits.push(format!("{}: {error:#}", map.mapping_id)),
        }
    }
    let mut fits = fits.into_iter();
    let Some((names, map)) = fits.next() else {
        if misfits.is_empty() {
            bail!("no semantic location map for arch type {arch_type:?}");
        }
        bail!(
            "no semantic location map of arch type {arch_type:?} fits the recorded calls ({})",
            misfits.join("; ")
        );
    };
    // Maps that differ only in the model's name (`pp.`, `unified.`) join alike.
    for (other_names, other_map) in fits {
        if rows_by_slot(&names, &map) != rows_by_slot(&other_names, &other_map) {
            bail!(
                "semantic location maps {:?} and {:?} both fit the recorded calls",
                map.mapping_id,
                other_map.mapping_id
            );
        }
    }
    for ((section_index, slot_index), name) in positions.into_iter().zip(names) {
        doc.sections[section_index].manifest.slots[slot_index].name = name;
    }
    Ok(map)
}

/// Each slot's location without the model's name, with its semantic rows.
fn rows_by_slot<'a>(
    names: &'a [String],
    map: &'a LocationMap,
) -> Vec<(Vec<&'a str>, BTreeSet<&'a str>)> {
    let rows: BTreeMap<&str, &Vec<String>> = map
        .locations
        .iter()
        .map(|rule| (rule.location.as_str(), &rule.semantics))
        .collect();
    let unrooted = |name: &'a str| name.split_once('.').map_or(name, |(_, rest)| rest);
    names
        .iter()
        .map(|name| {
            let locations = name.split(" + ").map(unrooted).collect();
            (
                locations,
                rows[name.as_str()].iter().map(String::as_str).collect(),
            )
        })
        .collect()
}

/// The location name of each slot, and `map` restricted to the locations they reach.
fn join_map(
    map: &LocationMap,
    slots: &[Slot],
    calls: &CallEndings,
    stacks: &[LayerStack],
    stage: Option<PipelineStage>,
) -> Result<(Vec<String>, LocationMap)> {
    let rules = &map.locations;
    let reaches: Vec<Reach> = rules
        .iter()
        .map(|rule| reach(rule, rules, stacks))
        .collect();
    let mut problems = BTreeSet::new();
    let has_rows = |stack: &&LayerStack| {
        rules
            .iter()
            .flat_map(|rule| &rule.semantics)
            .any(|row| owns(stack, row))
    };
    for stack in stacks {
        let idle = stack.layers.as_ref().is_some_and(Vec::is_empty);
        match (idle, has_rows(&stack)) {
            (true, true) => problems.insert(format!("it has rows of the idle {:?}", stack.tag)),
            (false, false) => problems.insert(format!("it has no row of {:?}", stack.tag)),
            _ => false,
        };
    }
    // Each rule's merged location, by the first rule of it.
    let mut merged: Vec<usize> = (0..rules.len()).collect();
    // Layers its slots stand for; `None` once a slot outside any layer reached it.
    let mut reached: BTreeMap<usize, Option<BTreeSet<u32>>> = BTreeMap::new();
    let candidates_by_slot = candidates_by_slot(slots, rules, &reaches, calls);
    let mut targets_by_slot = Vec::with_capacity(slots.len());
    for (slot, candidates) in slots.iter().zip(&candidates_by_slot) {
        match targets(slot, candidates, rules, &reaches) {
            Ok(targets) => {
                for &rule in &targets {
                    let layers = reached.entry(rule).or_insert_with(|| Some(BTreeSet::new()));
                    match layers {
                        Some(layers) if !slot.layers.is_empty() => layers.extend(slot.layers),
                        _ => *layers = None,
                    }
                }
                targets_by_slot.push(targets);
            }
            Err(error) => {
                problems.insert(format!("{error:#}"));
            }
        }
    }
    if problems.is_empty() {
        // The map may keep apart a layer whose rows are all counted elsewhere (a first
        // layer that holds the embedding): only calls inside the layers can be its.
        let unreached: Vec<usize> = (0..rules.len())
            .filter(|rule| !reached.contains_key(rule))
            .filter(|&rule| reaches[rule].layers.is_none() && !reaches[rule].staged)
            .collect();
        for ((slot, candidates), targets) in slots
            .iter()
            .zip(&candidates_by_slot)
            .zip(&mut targets_by_slot)
        {
            for &rule in unreached.iter().filter(|rule| candidates.contains(rule)) {
                if !slot.layers.is_empty() {
                    targets.push(rule);
                    reached.insert(rule, None);
                }
            }
        }
    }
    for targets in &targets_by_slot {
        for &rule in targets {
            let (from, to) = (merged[rule], merged[targets[0]]);
            let first = from.min(to);
            for entry in &mut merged {
                if *entry == from || *entry == to {
                    *entry = first;
                }
            }
        }
    }
    for (index, (rule, reach)) in rules.iter().zip(&reaches).enumerate() {
        let owned: Option<BTreeSet<u32>> = reach.layers.as_ref().map(|layers| {
            let in_stage = |layer: &u32| {
                stage.is_none_or(|stage| (stage.layers.0..stage.layers.1).contains(layer))
            };
            layers.iter().copied().filter(in_stage).collect()
        });
        match (reached.get(&index), owned) {
            // Another stage runs it. A row that repeats in no layer is checked
            // against the rows the stage's label owns (`validate_mapping`).
            (None, None) if stage.is_some() => {}
            (None, Some(owned)) if stage.is_some() && owned.is_empty() => {}
            // It has no necessary work to lose: an alternative this deployment does not
            // run, or one the recording gives the same call as its counterpart.
            (None, _) if rule.semantics.is_empty() => {}
            (None, _) => {
                problems.insert(format!("no call reaches {:?}", rule.location));
            }
            (Some(Some(layers)), Some(owned)) if !rule.semantics.is_empty() => {
                let missing: Vec<&u32> = owned.difference(layers).collect();
                if !missing.is_empty() {
                    problems.insert(format!(
                        "no call reaches {:?} in layers {missing:?}",
                        rule.location
                    ));
                }
            }
            _ => {}
        }
    }
    if !problems.is_empty() {
        let count = problems.len();
        let shown: Vec<String> = problems.into_iter().take(8).collect();
        bail!("{count} mismatch(es): {}", shown.join(", "));
    }
    let mut location_by_rule: BTreeMap<usize, LocationRule> = BTreeMap::new();
    for (index, rule) in rules.iter().enumerate() {
        if !reached.contains_key(&index) {
            continue;
        }
        location_by_rule
            .entry(merged[index])
            .and_modify(|location| {
                location.location = format!("{} + {}", location.location, rule.location);
                location.semantics.extend(rule.semantics.iter().cloned());
            })
            .or_insert_with(|| rule.clone());
    }
    let names = targets_by_slot
        .iter()
        .map(|targets| location_by_rule[&merged[targets[0]]].location.clone())
        .collect();
    let map = LocationMap {
        locations: location_by_rule.into_values().collect(),
        ..map.clone()
    };
    Ok((names, map))
}

/// The rules whose location ends in each slot's call. A location that ends in several
/// calls (`draft.lm_head` in `lm_head` too) belongs to the longest.
fn candidates_by_slot(
    slots: &[Slot],
    rules: &[LocationRule],
    reaches: &[Reach],
    calls: &CallEndings,
) -> Vec<Vec<usize>> {
    let endings: Vec<Vec<&str>> = slots
        .iter()
        .map(|slot| match calls.get(slot.call) {
            Some(endings) => endings.iter().map(String::as_str).collect(),
            None => vec![slot.call],
        })
        .collect();
    let mut out = vec![Vec::new(); slots.len()];
    for (rule, reach) in reaches.iter().enumerate() {
        let location = rules[rule].location.as_str();
        let ends_in = |ending: &&str| {
            let group = location.strip_suffix(ending);
            group.is_some_and(|group| group.is_empty() || group.ends_with('.'))
        };
        // Each slot the location could be named by, with the length of its ending.
        let named: Vec<(usize, usize)> = (0..slots.len())
            .filter_map(|slot| {
                let ending = endings[slot].iter().copied().find(ends_in)?;
                Some((slot, ending.len()))
            })
            .collect();
        let shares_layer = |slot: usize| {
            let layers = slots[slot].layers;
            layers.is_empty()
                || reach
                    .layers
                    .as_ref()
                    .is_none_or(|reach| layers.iter().any(|layer| reach.contains(layer)))
        };
        let longest = named
            .iter()
            .filter(|(slot, _)| shares_layer(*slot))
            .map(|(_, length)| *length)
            .max();
        for (slot, length) in named {
            if longest.is_none_or(|longest| length >= longest) {
                out[slot].push(rule);
            }
        }
    }
    out
}

/// The rules one slot's calls belong to: several when its layers, or a proposer's
/// passes, are split over locations.
fn targets(
    slot: &Slot,
    candidates: &[usize],
    rules: &[LocationRule],
    reaches: &[Reach],
) -> Result<Vec<usize>> {
    if candidates.is_empty() {
        bail!("call {:?} has no location", slot.call);
    }
    if slot.takes_all {
        return Ok(candidates.to_vec());
    }
    let layers: BTreeSet<u32> = slot.layers.iter().copied().collect();
    let layers_of = |index: &usize| reaches[*index].layers.as_ref();
    let by_layer: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|index| layers_of(index).is_some_and(|reach| !reach.is_disjoint(&layers)))
        .collect();
    if !by_layer.is_empty() {
        let covered: BTreeSet<u32> = by_layer
            .iter()
            .filter_map(layers_of)
            .flatten()
            .copied()
            .collect();
        let outside: Vec<&u32> = layers.difference(&covered).collect();
        if !outside.is_empty() {
            bail!("call {:?} has no location in layers {outside:?}", slot.call);
        }
        return Ok(by_layer);
    }
    // Outside the decoder layers, or in layers the model definition does not name.
    let mut others: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|index| layers_of(index).is_none())
        .collect();
    if others.is_empty() && layers.is_empty() {
        others = candidates.to_vec();
    }
    if others.is_empty() {
        bail!("call {:?} has no location in layers {layers:?}", slot.call);
    }
    // Layers the decoder does not have are a proposer's. A wrong guess leaves the other
    // location without a call, which is an error.
    let on_its_side = |index: &usize| reaches[*index].staged != layers.is_empty();
    if others.iter().any(on_its_side) {
        others.retain(on_its_side);
    }
    if others.len() > 1 && !others.iter().all(|&index| reaches[index].staged) {
        let names: Vec<&str> = others
            .iter()
            .map(|&index| rules[index].location.as_str())
            .collect();
        bail!(
            "call {:?} ({:?}) fits several locations {names:?}",
            slot.call,
            slot.name
        );
    }
    Ok(others)
}

/// Whether a semantic row (`<stack tag>.<row>`) is one of `stack`'s.
fn owns(stack: &LayerStack, row: &str) -> bool {
    row.strip_prefix(stack.tag.as_str())
        .is_some_and(|row| row.starts_with('.'))
}

/// The layers `rule` covers, from the stacks its semantic rows name. A location whose
/// rows name none covers what the rows beside it do: those of its nearest enclosing
/// group that names any.
fn reach(rule: &LocationRule, rules: &[LocationRule], stacks: &[LayerStack]) -> Reach {
    let owners_of = |rows: &mut dyn Iterator<Item = &String>| -> Vec<&LayerStack> {
        let rows: Vec<&String> = rows.collect();
        stacks
            .iter()
            .filter(|stack| rows.iter().any(|row| owns(stack, row)))
            .collect()
    };
    let mut owners = owners_of(&mut rule.semantics.iter());
    let mut group = rule.location.as_str();
    while owners.is_empty() {
        let Some((outer, _)) = group.rsplit_once('.') else {
            break;
        };
        group = outer;
        // The model's own name groups every location.
        if !group.contains('.') {
            break;
        }
        let prefix = format!("{group}.");
        let beside = rules
            .iter()
            .filter(|other| other.location.starts_with(&prefix));
        owners = owners_of(&mut beside.flat_map(|other| &other.semantics));
    }
    let layers: BTreeSet<u32> = owners
        .iter()
        .filter_map(|stack| stack.layers.as_ref())
        .flatten()
        .copied()
        .collect();
    Reach {
        layers: (!layers.is_empty()).then_some(layers),
        staged: owners.iter().any(|stack| stack.staged),
    }
}

#[cfg(test)]
#[path = "call_locations_tests.rs"]
mod tests;
