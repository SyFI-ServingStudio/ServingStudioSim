//! Semantic location names for the slots of a recorded tree.
//!
//! A recording names a slot `<model>.<call>[.<leaf>]`, and layers priced alike are one
//! slot, so neither the layer kind nor its semantic rows can be read from the name. The
//! slot's origin (`CostManifest::slot_origins`) says which layers it stands for, the
//! model definition (`model.work`) says which layers each semantic row covers, and
//! `model/work/location_maps/*.json` says which calls do the work of which rows. This
//! module joins the three into the worker's locations:
//!
//! - A slot belongs to the one location that lists its call and has rows in its layers,
//!   or else to the one that lists its call and has no rows in any layer.
//! - A call listed in `no_work` may have slots outside every location.
//! - The join must be total: any other slot without a location, or rows of a layer stack
//!   that no call reaches in some layer, leave the worker unattributed.
//!
//! A location is named by the calls that ran and the layer stacks of its rows:
//! `unified.kv_proj + q_proj [moe]`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;

use crate::trace::manifest::ManifestDoc;

use super::floors::{self, LayerStack};
use super::location::{read_pool_specs, LocationMap, LocationRule};
use super::pipeline::manifest_stage;
use super::prepare::is_communication_kind;

type WorkerKey = (String, u16);

/// The locations of each worker, or why it has none.
#[derive(Default)]
pub(super) struct CallMaps(pub(super) BTreeMap<WorkerKey, Result<LocationMap, String>>);

impl CallMaps {
    pub(super) fn get(&self, pool_tag: &str, worker_id: u16) -> Result<&LocationMap> {
        self.0
            .get(&(pool_tag.to_string(), worker_id))
            .with_context(|| format!("worker {pool_tag}/{worker_id} has no cost manifest"))?
            .as_ref()
            .map_err(|reason| anyhow!("{reason}"))
    }
}

/// One `model/work/location_maps/*.json`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CallMap {
    schema_version: u64,
    mapping_id: String,
    arch_types: Vec<String>,
    locations: Vec<CallRule>,
    /// Calls with zero necessary work.
    no_work: BTreeSet<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CallRule {
    /// Every `<call>[.<leaf>]` that may do this work.
    calls: Vec<String>,
    semantics: Vec<String>,
    /// Some deployments of the arch do not have these rows.
    #[serde(default)]
    optional: bool,
}

/// One priced, non-communication slot.
struct Slot<'a> {
    model: &'a str,
    /// `<call>[.<leaf>]`: the name without the model's.
    call: &'a str,
    layers: BTreeSet<u32>,
}

/// Rename every worker's slots to their semantic locations and return each worker's
/// locations. A worker that cannot be joined keeps its call names.
pub(super) fn name_call_locations(
    repo_root: Option<&Path>,
    log_dir: &Path,
    manifests_by_worker: &mut BTreeMap<WorkerKey, ManifestDoc>,
) -> CallMaps {
    if manifests_by_worker.is_empty() {
        return CallMaps::default();
    }
    let inputs = (|| -> Result<_> {
        let repo_root = repo_root.context("repo root unavailable for semantic-location maps")?;
        let pools: BTreeSet<&str> = manifests_by_worker
            .keys()
            .map(|(pool, _)| pool.as_str())
            .collect();
        Ok((
            read_maps(&repo_root.join("model/work/location_maps"))?,
            read_pool_specs(log_dir)?,
            floors::layer_stacks(log_dir, &pools.into_iter().collect::<Vec<_>>())?,
        ))
    })();
    let mut call_maps = CallMaps::default();
    for (worker_key, doc) in manifests_by_worker {
        let pool_tag = worker_key.0.as_str();
        let joined = match &inputs {
            Err(error) => Err(format!("{error:#}")),
            Ok((maps, pool_specs, stacks_by_pool)) => (|| {
                let stacks = match stacks_by_pool.get(pool_tag) {
                    Some(Ok(stacks)) => stacks,
                    Some(Err(error)) => bail!("model.work layer stacks: {error}"),
                    None => bail!("model.work returned no layer stacks for {pool_tag:?}"),
                };
                let spec = pool_specs
                    .get(pool_tag)
                    .with_context(|| format!("semantic attribution missing pool {pool_tag:?}"))?;
                join_doc(doc, &spec.arch_type, maps, stacks)
            })()
            .map_err(|error| format!("{error:#}")),
        };
        call_maps.0.insert(worker_key.clone(), joined);
    }
    call_maps
}

fn read_maps(directory: &Path) -> Result<Vec<CallMap>> {
    let mut maps = Vec::new();
    for entry in std::fs::read_dir(directory)
        .with_context(|| format!("read location-map directory {}", directory.display()))?
    {
        let path = entry?.path();
        if path.extension().is_none_or(|extension| extension != "json") {
            continue;
        }
        let map: CallMap = serde_json::from_slice(&std::fs::read(&path)?)
            .with_context(|| format!("parse location map {}", path.display()))?;
        if map.schema_version != 2 {
            bail!(
                "unsupported location-map schema {} in {}",
                map.schema_version,
                path.display()
            );
        }
        maps.push(map);
    }
    Ok(maps)
}

/// Join one worker's manifest with the one map of its arch that fits, and rename its
/// slots.
fn join_doc(
    doc: &mut ManifestDoc,
    arch_type: &str,
    maps: &[CallMap],
    stacks: &[LayerStack],
) -> Result<LocationMap> {
    let mut stacks = stacks.to_vec();
    if let Some(stage) = manifest_stage(doc)? {
        for layers in stacks.iter_mut().filter_map(|stack| stack.layers.as_mut()) {
            layers.retain(|layer| (stage.layers.0..stage.layers.1).contains(layer));
        }
    }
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
                model: &leaf.name[..start],
                call: &leaf.name[start + 1..],
                layers: origin.layers.iter().copied().collect(),
            });
            positions.push((section_index, slot_index));
        }
    }
    let mut fits = Vec::new();
    let mut misfits = Vec::new();
    for map in maps {
        if !map.arch_types.iter().any(|name| name == arch_type) {
            continue;
        }
        match join_map(map, &slots, &stacks) {
            Ok(joined) => fits.push(joined),
            Err(error) => misfits.push(format!("{}: {error:#}", map.mapping_id)),
        }
    }
    if fits.len() > 1 {
        let ids: Vec<&str> = fits
            .iter()
            .map(|(_, map)| map.mapping_id.as_str())
            .collect();
        bail!("semantic location maps {ids:?} all fit the recorded calls");
    }
    let Some((names, map)) = fits.pop() else {
        if misfits.is_empty() {
            bail!("no semantic location map for arch type {arch_type:?}");
        }
        bail!(
            "no semantic location map of arch type {arch_type:?} fits the recorded calls ({})",
            misfits.join("; ")
        );
    };
    for ((section_index, slot_index), name) in positions.into_iter().zip(names) {
        doc.sections[section_index].manifest.slots[slot_index].name = name;
    }
    Ok(map)
}

/// The rows of one location that this deployment can have.
struct Rows<'a> {
    names: Vec<&'a str>,
    stacks: BTreeSet<&'a str>,
    /// Empty when no row belongs to a stack that names its layers.
    layers: BTreeSet<u32>,
}

/// The location name of each slot, and the locations they reach.
fn join_map(
    map: &CallMap,
    slots: &[Slot],
    stacks: &[LayerStack],
) -> Result<(Vec<String>, LocationMap)> {
    let rows_by_rule: Vec<Rows> = map
        .locations
        .iter()
        .map(|rule| live_rows(rule, stacks))
        .collect();
    let mut problems = BTreeSet::new();
    // The rule of each slot; `None` for a call without work.
    let mut rule_by_slot = Vec::with_capacity(slots.len());
    let mut layers_by_row: BTreeMap<&str, BTreeSet<u32>> = BTreeMap::new();
    for slot in slots {
        let rule = match rule_of(slot, map, &rows_by_rule) {
            Ok(rule) => rule,
            Err(error) => {
                problems.insert(format!("{error:#}"));
                continue;
            }
        };
        rule_by_slot.push(rule);
        let Some(rows) = rule.map(|rule| &rows_by_rule[rule]) else {
            continue;
        };
        let layers = if slot.layers.is_empty() {
            &rows.layers
        } else {
            &slot.layers
        };
        for &row in &rows.names {
            layers_by_row.entry(row).or_default().extend(layers);
        }
    }
    // A row outside every stack is checked against the worker's label
    // (`location::validate_mapping`).
    for (rule, rows) in map.locations.iter().zip(&rows_by_rule) {
        for row in rows.names.iter().filter(|_| !rule.optional) {
            let Some(stack) = owner(row, stacks) else {
                continue;
            };
            let reached = layers_by_row.get(row);
            let missing: Vec<u32> = stack
                .layers
                .iter()
                .flatten()
                .copied()
                .filter(|layer| reached.is_none_or(|reached| !reached.contains(layer)))
                .collect();
            if !missing.is_empty() {
                problems.insert(format!("no call reaches {row:?} in layers {missing:?}"));
            } else if stack.layers.is_none() && reached.is_none() {
                problems.insert(format!("no call reaches {row:?}"));
            }
        }
    }
    if !problems.is_empty() {
        let count = problems.len();
        let shown: Vec<String> = problems.into_iter().take(8).collect();
        bail!("{count} mismatch(es): {}", shown.join(", "));
    }

    let mut calls_by_rule: BTreeMap<usize, Vec<&str>> = BTreeMap::new();
    for (slot, rule) in slots.iter().zip(&rule_by_slot) {
        if let Some(rule) = rule {
            let calls = calls_by_rule.entry(*rule).or_default();
            if !calls.contains(&slot.call) {
                calls.push(slot.call);
            }
        }
    }
    let mut names = Vec::with_capacity(slots.len());
    let mut rule_by_name: BTreeMap<String, Option<usize>> = BTreeMap::new();
    for (slot, rule) in slots.iter().zip(rule_by_slot) {
        let (calls, tags) = match rule {
            Some(rule) => (
                calls_by_rule[&rule].join(" + "),
                rows_by_rule[rule].stacks.clone(),
            ),
            None => (
                slot.call.to_string(),
                stacks_of_layers(stacks, &slot.layers),
            ),
        };
        let mut name = format!("{}.{calls}", slot.model);
        if !tags.is_empty() {
            let tags: Vec<&str> = tags.into_iter().collect();
            name = format!("{name} [{}]", tags.join(", "));
        }
        if *rule_by_name.entry(name.clone()).or_insert(rule) != rule {
            bail!("two locations are named {name:?}");
        }
        names.push(name);
    }
    let locations = rule_by_name
        .into_iter()
        .map(|(location, rule)| LocationRule {
            location,
            semantics: rule.map_or_else(Vec::new, |rule| {
                let rows = rows_by_rule[rule].names.iter();
                rows.map(|row| row.to_string()).collect()
            }),
        })
        .collect();
    let map = LocationMap {
        mapping_id: map.mapping_id.clone(),
        locations,
    };
    Ok((names, map))
}

/// The location of one slot, or `None` for a call without work.
fn rule_of(slot: &Slot, map: &CallMap, rows_by_rule: &[Rows]) -> Result<Option<usize>> {
    let listed: Vec<usize> = (0..map.locations.len())
        .filter(|&rule| !rows_by_rule[rule].names.is_empty())
        .filter(|&rule| {
            map.locations[rule]
                .calls
                .iter()
                .any(|call| call == slot.call)
        })
        .collect();
    let select = |keep: &dyn Fn(&BTreeSet<u32>) -> bool| -> Vec<usize> {
        let rules = listed.iter().copied();
        rules
            .filter(|&rule| keep(&rows_by_rule[rule].layers))
            .collect()
    };
    let mut rules = select(&|layers| !layers.is_disjoint(&slot.layers));
    if rules.is_empty() {
        rules = select(&BTreeSet::is_empty);
    }
    if rules.is_empty() && slot.layers.is_empty() {
        rules = listed;
    }
    match rules.as_slice() {
        [] if map.no_work.contains(slot.call) => Ok(None),
        [] => bail!(
            "call {:?} has no location in layers {:?}",
            slot.call,
            slot.layers
        ),
        [rule] => {
            let layers = &rows_by_rule[*rule].layers;
            if !layers.is_empty() && !slot.layers.is_subset(layers) {
                let outside: Vec<&u32> = slot.layers.difference(layers).collect();
                bail!("call {:?} has no location in layers {outside:?}", slot.call);
            }
            Ok(Some(*rule))
        }
        _ => bail!(
            "call {:?} in layers {:?} belongs to several locations",
            slot.call,
            slot.layers
        ),
    }
}

/// The stack a semantic row (`<stack tag>.<row>`) belongs to.
fn owner<'a>(row: &str, stacks: &'a [LayerStack]) -> Option<&'a LayerStack> {
    stacks.iter().find(|stack| {
        row.strip_prefix(stack.tag.as_str())
            .is_some_and(|row| row.starts_with('.'))
    })
}

/// `rule`'s rows without those of idle stacks: a one-token draft's recurrent passes, the
/// layers of another pipeline stage.
fn live_rows<'a>(rule: &'a CallRule, stacks: &'a [LayerStack]) -> Rows<'a> {
    let mut rows = Rows {
        names: Vec::new(),
        stacks: BTreeSet::new(),
        layers: BTreeSet::new(),
    };
    for row in &rule.semantics {
        if let Some(stack) = owner(row, stacks) {
            if stack.layers.as_ref().is_some_and(Vec::is_empty) {
                continue;
            }
            rows.stacks.insert(&stack.tag);
            rows.layers.extend(stack.layers.iter().flatten());
        }
        rows.names.push(row);
    }
    rows
}

fn stacks_of_layers<'a>(stacks: &'a [LayerStack], layers: &BTreeSet<u32>) -> BTreeSet<&'a str> {
    let meets = |stack: &&LayerStack| {
        let mut owned = stack.layers.iter().flatten();
        owned.any(|layer| layers.contains(layer))
    };
    let stacks = stacks.iter().filter(meets);
    stacks.map(|stack| stack.tag.as_str()).collect()
}

#[cfg(test)]
#[path = "call_locations_tests.rs"]
mod tests;
