//! What a program launches in one iteration, call by call in recorded order: `simulator unison-kernels`.
//!
//! Inside [`collect`], programs keep what the recording says of each call ([`ProgramListing`]), and evaluating one adds an
//! entry. Kernels built without profile.db answer a miss there, never a zero. Programs built outside [`collect`] are priced
//! as always. Models need no code for this.
//!
//! With a rank, the listing is that rank's own program: only the calls it runs, and where the recording goes on with the first
//! rank's output of a region (`dsl::own_rank`), its own output. What the recording does not say is a gap, never a guess.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde_json::{json, Value};

use crate::timing::kernels::engine::answering_misses;
use crate::timing::SlotInput;
use crate::unison::batch::{BatchPath, BatchPredicate, BatchStep, IterationBatch};
use crate::unison::compile::CompiledProgram;
use crate::unison::dsl::{async_scope_of, Approximation, AttachedBuffer, CallKind, Extent, RankChoice, RecordedCall, Recording, Scope, Tensor, TensorInfo, TensorKind};
use crate::unison::export::approximations_json;
use crate::unison::model::query_shard;
use crate::unison::op::math::OpMath;
use crate::unison::op::workspace::{Workspace, WorkspaceParams};
use crate::unison::report;

struct Collector {
    rank: Option<Vec<u32>>,
    params: WorkspaceParams,
    runs: Vec<Value>,
}

thread_local! {
    static COLLECTED: RefCell<Option<Collector>> = const { RefCell::new(None) };
}

/// Runs `run`, which builds models and evaluates them, and returns every program run in it, in order. `rank`: list one rank's
/// own program, by its index in each nested rank region of several ranks; every rank is in a region of one. `params`: what the
/// kernels' workspaces depend on beyond the recording.
pub fn collect<Out>(rank: Option<Vec<u32>>, params: WorkspaceParams, run: impl FnOnce() -> Out) -> (Out, Vec<Value>) {
    struct StopOnExit;
    impl Drop for StopOnExit {
        fn drop(&mut self) {
            COLLECTED.set(None);
        }
    }
    assert!(!is_collecting(), "listing::collect does not nest");
    COLLECTED.set(Some(Collector { rank, params, runs: Vec::new() }));
    let _stop = StopOnExit;
    let out = answering_misses(run);
    (out, COLLECTED.take().unwrap().runs)
}

pub(crate) fn is_collecting() -> bool {
    COLLECTED.with_borrow(Option::is_some)
}

/// (region, rank in it), outermost first.
type RankScopes = Vec<(usize, u32)>;

/// The rank regions of a program: region → its number of ranks and its first call.
struct Regions(BTreeMap<usize, (u32, usize)>);

impl Regions {
    fn all_scopes(call: &RecordedCall) -> impl Iterator<Item = (usize, u32)> + '_ {
        call.scopes.iter().filter_map(|scope| match scope {
            Scope::Rank { region_id, rank_index } => Some((*region_id, *rank_index)),
            Scope::Async { .. } => None,
        })
    }

    fn of<'a>(calls: impl Iterator<Item = (usize, &'a RecordedCall)>) -> Self {
        let mut regions: BTreeMap<usize, (u32, usize)> = BTreeMap::new();
        for (index, call) in calls {
            for (region, rank) in Self::all_scopes(call) {
                let size = &mut regions.entry(region).or_insert((0, index)).0;
                *size = (*size).max(rank + 1);
            }
        }
        Regions(regions)
    }

    fn has_several_ranks(&self, region: usize) -> bool {
        self.0.get(&region).is_some_and(|&(size, _)| size > 1)
    }

    /// The scopes of a call, without the regions of one rank.
    fn scopes(&self, call: &RecordedCall) -> RankScopes {
        Self::all_scopes(call).filter(|&(region, _)| self.has_several_ranks(region)).collect()
    }
}

/// The part of a recording the listing needs, kept by a program built inside [`collect`].
pub(crate) struct ProgramListing {
    model: String,
    /// (segment, chosen, options, the layers it was recorded in) of each `dsl::variant`.
    variants: Vec<(String, String, Vec<String>, Vec<Option<usize>>)>,
    recording: Recording,
    program_index: usize,
    rank: Option<Vec<u32>>,
    /// The program's calls, or those the rank runs, as indices into the recording's.
    calls: Vec<usize>,
    regions: Regions,
    /// What the program goes on with after a rank region: the first rank's tensor → every rank's, and the depth of the region.
    own: HashMap<Tensor, (usize, Vec<Tensor>)>,
    /// The storages first written by a call the rank does not run.
    written_elsewhere: BTreeSet<Tensor>,
    /// The one rank's tensor that stands for all → why.
    representative: HashMap<Tensor, &'static str>,
}

/// A tensor on one batch, and on one rank if the listing is of one.
struct Resolved {
    /// The rank's own tensor in place of the first rank's, else the tensor as recorded.
    tensor: Tensor,
    storage: Tensor,
    choice: Option<(RankChoice, Option<&'static str>)>,
}

/// Where a read comes from.
struct Source {
    resolved: Resolved,
    /// The position of the last call that wrote it.
    written_by: Option<usize>,
    /// Set when it leaves a rank region the reader is not in: whose output the recording names, and what that stands for.
    crossing: Option<(u32, Crossing)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Crossing {
    /// Each rank reads its own.
    Own,
    /// One rank's stands for all.
    Representative(&'static str),
    /// The call names the ranks it reads: a collective joins them, or a rank reads another's.
    Named,
    /// Only one rank's is recorded, and nothing says what the others read.
    Undeclared,
}

impl ProgramListing {
    pub(crate) fn new(recording: &Recording, program_index: usize, model: &str) -> Self {
        let rank = COLLECTED.with_borrow(|collector| collector.as_ref().and_then(|collector| collector.rank.clone()));
        let program_calls = || recording.calls.iter().enumerate().filter(|(_, call)| call.program_index == program_index);
        let regions = Regions::of(program_calls());
        let runs = |call: &RecordedCall| rank.as_ref().is_none_or(|rank| regions.scopes(call).iter().enumerate().all(|(depth, scope)| rank.get(depth) == Some(&scope.1)));
        let calls = program_calls().filter(|(_, call)| runs(call)).map(|(index, _)| index).collect();
        let mut first_writer: HashMap<Tensor, &RecordedCall> = HashMap::new();
        for (_, call) in program_calls() {
            for &written in &call.writes {
                first_writer.entry(recording.storage_of(written)).or_insert(call);
            }
        }
        let written_elsewhere = first_writer.into_iter().filter(|(_, call)| !runs(call)).map(|(storage, _)| storage).collect();
        let mut own = HashMap::new();
        for outputs in recording.own_outputs.iter().filter(|outputs| outputs.ranks.len() > 1) {
            let depth = outputs.enclosing_regions.iter().filter(|&&region| regions.has_several_ranks(region)).count();
            for (index, &first) in outputs.ranks[0].iter().enumerate() {
                // A later region may hand the same tensor on; the first one is where the ranks' tensors differ.
                own.entry(first).or_insert_with(|| (depth, outputs.ranks.iter().filter_map(|rank| rank.get(index).copied()).collect()));
            }
        }
        let representative = program_calls().filter(|(_, call)| call.rank_choice == Some(RankChoice::Representative)).map(|(_, call)| {
            let (Approximation::PriceOnly(reason) | Approximation::Undefined(reason)) = call.approximations.last().expect("one_rank_for_all states a reason").1;
            (call.reads[0], reason)
        }).collect();
        let mut variants: Vec<(String, String, Vec<String>, Vec<Option<usize>>)> = Vec::new();
        for recorded in recording.segment_variants.iter().filter(|recorded| recorded.program_index == program_index) {
            match variants.iter_mut().find(|(segment, chosen, ..)| (segment, chosen) == (&recorded.segment, &recorded.chosen)) {
                Some((.., layers)) => layers.push(recorded.layer_index),
                None => variants.push((recorded.segment.clone(), recorded.chosen.clone(), recorded.options.clone(), vec![recorded.layer_index])),
            }
        }
        ProgramListing { model: model.to_string(), variants, recording: recording.without_ops(), program_index, rank, calls, regions, own, written_elsewhere, representative }
    }

    fn resolve(&self, tensor: Tensor, batch: &IterationBatch) -> Resolved {
        let mut resolved = Resolved { tensor, storage: tensor, choice: None };
        loop {
            let at = resolved.storage;
            if let Some((depth, ranks)) = self.own.get(&at) {
                resolved.choice.get_or_insert((RankChoice::Own, None));
                // By who wrote it, since the program may have joined two nested regions' outputs in one list; the outputs of an inner
                // region left through `own_rank` name its first rank, so those go by their place in the list.
                let own = self.rank.as_ref().and_then(|rank| ranks.iter().find(|&&tensor| !self.written_elsewhere.contains(&self.storage_as_recorded(tensor, batch)))
                    .or_else(|| ranks.get(*rank.get(*depth)? as usize)));
                if let Some(&own) = own.filter(|&&own| own != at) {
                    (resolved.tensor, resolved.storage) = (own, own);
                    continue;
                }
            } else if let Some(&reason) = self.representative.get(&at) {
                resolved.choice.get_or_insert((RankChoice::Representative, Some(reason)));
            }
            match self.recording.viewed_on(at, batch) {
                Some(base) => resolved.storage = base,
                None => return resolved,
            }
        }
    }

    fn is_taken(&self, call: &RecordedCall, batch: &IterationBatch) -> bool {
        call.predicates.iter().all(|(predicate, path)| predicate.is_met(batch.at_path(path)))
    }

    /// Where every read of every listed call comes from. A call whose conditions do not hold writes nothing.
    fn sources(&self, batch: &IterationBatch) -> Vec<Vec<Source>> {
        let position_of: HashMap<usize, usize> = self.calls.iter().enumerate().map(|(position, &index)| (index, position)).collect();
        let mut writers: HashMap<Tensor, usize> = HashMap::new();
        // Where each storage was first written. One from outside a region is on every rank, and a rank that writes it in place in
        // the region changes its own copy only.
        let mut homes: HashMap<Tensor, RankScopes> = HashMap::new();
        let mut sources = Vec::new();
        for (index, call) in self.recording.calls.iter().enumerate().filter(|(_, call)| call.program_index == self.program_index) {
            let own = self.regions.scopes(call);
            if position_of.contains_key(&index) {
                // The outermost region that wrote it and the reader is not in. The same rank of a sibling region is the same rank.
                let left_region = |storage: Tensor| {
                    let scopes = homes.get(&storage)?;
                    let same = |depth: usize, scope: (usize, u32)| own.get(depth).is_some_and(|reader| *reader == scope || (reader.0 != scope.0 && reader.1 == scope.1));
                    scopes.iter().enumerate().find(|&(depth, &scope)| !same(depth, scope)).map(|(depth, &scope)| (depth, scope))
                };
                let resolved: Vec<Resolved> = call.reads.iter().map(|&tensor| self.resolve(tensor, batch)).collect();
                let mut ranks_read: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
                for (_, (region, rank)) in resolved.iter().filter_map(|read| left_region(read.storage)) {
                    ranks_read.entry(region).or_default().insert(rank);
                }
                sources.push(resolved.into_iter().map(|resolved| {
                    let crossing = left_region(resolved.storage).map(|(depth, (region, rank))| {
                        let in_the_region = own.get(depth).is_some_and(|reader| reader.0 == region);
                        (rank, match resolved.choice {
                            Some((RankChoice::Own, _)) => Crossing::Own,
                            Some((RankChoice::Representative, reason)) => Crossing::Representative(reason.unwrap()),
                            None if in_the_region || ranks_read[&region].len() > 1 => Crossing::Named,
                            None => Crossing::Undeclared,
                        })
                    }).or_else(|| Some((self.other_reader(call, &own, resolved.tensor)?, Crossing::Named)));
                    Source { written_by: writers.get(&resolved.storage).copied(), resolved, crossing }
                }).collect());
            }
            if self.is_taken(call, batch) {
                for &tensor in &call.writes {
                    // Another rank's call writes what the recording says; only the listed rank's own calls go by its own tensors.
                    let storage = if position_of.contains_key(&index) { self.resolve(tensor, batch).storage } else { self.storage_as_recorded(tensor, batch) };
                    homes.entry(storage).or_insert_with(|| if self.held_outside(self.recording.tensor_info(storage)).is_some() { Vec::new() } else { own.clone() });
                    if let Some(&position) = position_of.get(&index) {
                        writers.insert(storage, position);
                    }
                }
            }
        }
        sources
    }

    /// The first of the other ranks that alone read this tensor in a launch of the whole group, if the listed rank does not.
    fn other_reader(&self, call: &RecordedCall, scopes: &RankScopes, tensor: Tensor) -> Option<u32> {
        let own = *self.rank.as_ref()?.get(scopes.len())? as usize;
        let reader = call.rank_reads.iter().position(|reads| reads.contains(&tensor))?;
        (!call.rank_reads.get(own)?.contains(&tensor)).then_some(reader as u32)
    }

    fn storage_as_recorded(&self, tensor: Tensor, batch: &IterationBatch) -> Tensor {
        std::iter::successors(Some(tensor), |&at| self.recording.viewed_on(at, batch)).last().unwrap()
    }

    /// Who holds a tensor that outlives the program or is there before it.
    fn held_outside(&self, info: &TensorInfo) -> Option<String> {
        let kind = (info.kind != TensorKind::Activation).then(|| storage_kind(info.kind));
        let other_program = info.program_index.filter(|&program| program != self.program_index);
        other_program.map(|program| format!("written by program {}", self.recording.programs[program].name)).or(kind.map(str::to_string))
    }

    /// The reads of the calls this batch runs that nothing listed wrote, and the regions the rank has no place in.
    fn gaps(&self, sources: &[Vec<Source>], batch: &IterationBatch) -> Vec<Value> {
        let mut gaps: Vec<Value> = self.regions.0.iter().filter_map(|(region, &(size, first_call))| {
            let call = &self.recording.calls[first_call];
            let scopes = self.regions.scopes(call);
            let rank = self.rank.as_ref()?;
            // Of a nested region, only the instance inside the rank's own outer ranks is asked about.
            let depth = scopes.iter().position(|scope| scope.0 == *region)?;
            if scopes[..depth].iter().enumerate().any(|(outer, scope)| rank.get(outer) != Some(&scope.1)) || rank.get(depth).is_some_and(|&index| index < size) {
                return None;
            }
            Some(json!({ "call": call.name, "layer": call.layer_index, "why": format!("its region has {size} ranks at depth {depth}; rank {rank:?} is none of them") }))
        }).collect();
        let mut not_run: HashMap<Tensor, &RecordedCall> = HashMap::new();
        for call in self.calls.iter().map(|&index| &self.recording.calls[index]).filter(|call| !self.is_taken(call, batch)) {
            for &tensor in &call.writes {
                not_run.insert(self.resolve(tensor, batch).storage, call);
            }
        }
        for (&index, reads) in self.calls.iter().zip(sources) {
            let call = &self.recording.calls[index];
            if !self.is_taken(call, batch) {
                continue;
            }
            for source in reads {
                let info = self.recording.tensor_info(source.resolved.storage);
                let why = match source.crossing {
                    Some((rank, Crossing::Representative(reason))) => format!("rank {rank}'s output stands for every rank's: {reason}"),
                    Some((rank, Crossing::Undeclared)) => format!("only rank {rank}'s output is recorded, not what the others read"),
                    Some((_, Crossing::Named)) => continue,
                    _ if source.written_by.is_none() && self.held_outside(info).is_none() => match not_run.get(&source.resolved.storage) {
                        Some(writer) => format!("{} writes it, and does not run in this batch", writer.name),
                        None => "no call of the program writes it".to_string(),
                    },
                    _ => continue,
                };
                gaps.push(json!({ "call": call.name, "layer": call.layer_index, "tensor": self.recording.tensor_info(source.resolved.tensor).name, "why": why }));
            }
        }
        gaps
    }

    fn read_json(&self, source: &Source, recorded: Tensor, batch: &IterationBatch, call_batch: &IterationBatch) -> Value {
        let mut read = self.tensor_json(source.resolved.tensor, batch, call_batch);
        let crossing = source.crossing.map(|(rank, crossing)| {
            let (stands_for, reason) = match crossing {
                Crossing::Own => ("own", None),
                Crossing::Representative(reason) => ("representative", Some(reason)),
                Crossing::Named => ("named", None),
                Crossing::Undeclared => ("undeclared", None),
            };
            json!({ "rank": rank, "stands_for": stands_for, "reason": reason })
        });
        let storage = self.recording.tensor_info(source.resolved.storage);
        read["storage_id"] = json!(source.resolved.storage.0);
        read["written_by"] = json!(source.written_by);
        read["held_outside"] = json!(if source.written_by.is_none() { self.held_outside(storage) } else { None });
        read["from_rank"] = json!(crossing);
        read["recorded_as"] = json!((source.resolved.tensor != recorded).then(|| &self.recording.tensor_info(recorded).name));
        read
    }

    /// Row counts are taken on the batch the dimension was written on; null is one the deployment did not give.
    fn tensor_json(&self, tensor: Tensor, batch: &IterationBatch, call_batch: &IterationBatch) -> Value {
        let info = self.recording.tensor_info(tensor);
        let shape: Vec<Option<u32>> = info.shape.iter().map(|extent| match extent {
            // A request state outlives the iteration, so its rows are the requests of the call that touches it.
            Extent::BatchRows(rows) | Extent::BatchRowsOn(rows, _) if info.kind == TensorKind::RequestState => call_batch.find_row_count(*rows),
            _ => extent.resolve(batch),
        }).collect();
        json!({ "tensor": info.name, "shape": shape, "dtype": info.dtype.as_str() })
    }

    /// One evaluation of the program. `priced` is the Input of each slot as `eval_with_inputs` logged it.
    pub(crate) fn add_run(&self, compiled: &CompiledProgram, batch: &IterationBatch, priced: &[SlotInput]) {
        let launches = compiled.slot_launches(batch);
        let params = COLLECTED.with_borrow(|collected| collected.as_ref().map(|collected| collected.params)).unwrap_or_default();
        let workspaces = compiled.slot_workspaces(batch, params);
        let stated = compiled.slots_with_stated_launches(batch);
        let forwards = compiled.forwarding_slots(batch);
        let call_slots = compiled.call_slot_indices();
        let sources = self.sources(batch);
        let calls: Vec<Value> = self.calls.iter().zip(&sources).map(|(index, sources)| {
            let call = &self.recording.calls[*index];
            let slots = call_slots.get(index).map_or(&[][..], Vec::as_slice);
            let call_batch = batch.at_path(&call.batch_path);
            let predicates: Vec<(String, bool)> = call.predicates.iter().map(|(predicate, path)| (predicate_text(predicate, path), predicate.is_met(batch.at_path(path)))).collect();
            let launched = slots.iter().any(|&slot| launches[slot].is_some());
            let kind = match call.kind { CallKind::Op => "op", CallKind::Identity => "identity", CallKind::Wait { .. } => "wait" };
            let not_launched = (!launched).then(|| match kind {
                "op" if predicates.iter().any(|(_, met)| !met) => "a condition does not hold",
                "op" if !slots.is_empty() && slots.iter().all(|&slot| forwards[slot]) => "the op hands its input on with this backend",
                "op" => "the op launches nothing for this batch",
                kind => kind,
            });
            // A composite op that neither lists a kernel's launches nor rules any kernel out does not say which of them it runs.
            let internals_unknown = slots.len() > 1 && slots.iter().all(|&slot| launches[slot].is_some() && !stated[slot]);
            let no_workspace = call.math.as_ref().is_some_and(OpMath::uses_operands_only).then(Vec::new);
            let slots: Vec<Value> = slots.iter().map(|&slot| {
                let leaf = &compiled.tree().slots[slot];
                let mut config = leaf.kernel_config.clone();
                let candidates = config.as_object_mut().and_then(|config| config.remove("backends")).unwrap_or(Value::Null);
                let launched = launches[slot].as_ref().map(|launches| launches.inputs.iter().enumerate().map(|(index, input)| {
                    json!({ "input": input, "candidate_backends": launches.restricted_to(index).map_or_else(|| candidates.clone(), |backends| json!(backends)) })
                }).collect::<Vec<_>>());
                json!({ "slot": leaf.name, "kind": leaf.kind, "config": plain_dims(&config), "launches": launched.unwrap_or_default(),
                    "repeat": launches[slot].as_ref().map_or(0, |launches| launches.repeat), "priced_input": priced[slot],
                    // null: not known. The backend of a launch priced by its bytes says nothing about the real kernel; its math does.
                    "workspaces": workspaces[slot].as_ref().or(no_workspace.as_ref().filter(|_| leaf.kind == "elementwise")).map(|workspaces| workspaces.iter().map(workspace_json).collect::<Vec<_>>()) })
            }).collect();
            json!({
                "name": call.name, "kind": kind, "layer": call.layer_index, "micro_batch": call.micro_batch_index,
                "ranks": self.regions.scopes(call).iter().map(|&(_, rank)| rank).collect::<Vec<_>>(), "stream": async_scope_of(call).map(|(_, stream)| stream),
                // Of the async region the call is in, or the one a wait ends.
                "async_handle": match call.kind { CallKind::Wait { handle_id } => Some(handle_id), _ => async_scope_of(call).map(|(handle, _)| handle) },
                "batch_path": path_text(&call.batch_path), "in_total": call.include_in_total, "launched": launched, "internals_unknown": internals_unknown, "not_launched_because": not_launched,
                "approximations": approximations_json(call), "note": call.note,
                "row_mismatches": if launched { self.row_mismatches(call, batch) } else { Vec::new() },
                "conditions": predicates.iter().map(|(text, met)| json!({ "when": text, "met": met })).collect::<Vec<_>>(), "kernels": slots,
                "reads": call.reads.iter().zip(sources).map(|(&tensor, source)| self.read_json(source, tensor, batch, call_batch)).collect::<Vec<_>>(),
                "writes": call.writes.iter().map(|&tensor| {
                    let resolved = self.resolve(tensor, batch);
                    let mut written = self.tensor_json(resolved.tensor, batch, call_batch);
                    written["storage_id"] = json!(resolved.storage.0);
                    written
                }).collect::<Vec<_>>(),
            })
        }).collect();
        // Pricing gives every rank the same share of the sharded prefill queries; the ranks' real rows go beside it.
        let sharded_rows = batch.query_shard.map(|rule| (0..rule.tp_size)
            .filter_map(|rank| Some(query_shard::batch_of_rank(batch, rank)?.resolve_row_count(query_shard::SHARED_PREFILL_ROWS))).collect::<Vec<u32>>());
        let run = json!({ "model": self.model, "program": self.recording.programs[self.program_index].name,
            "variants": self.variants.iter().map(|(segment, chosen, options, layers)| json!({ "segment": segment, "chosen": chosen, "options": options, "layers": layers })).collect::<Vec<_>>(),
            "calls": calls, "storages": self.storages(&sources, batch), "rank": self.rank, "gaps": self.gaps(&sources, batch),
            "slots": compiled.tree().slots.iter().map(|slot| &slot.name).collect::<BTreeSet<_>>(),
            "sharded_prefill_rows_by_rank": sharded_rows, "launches_use_one_priced_share": batch.query_shard.is_some() });
        COLLECTED.with_borrow_mut(|collected| {
            collected.as_mut().expect("a program built inside listing::collect is evaluated inside it").runs.push(run);
        });
    }

    fn row_mismatches(&self, call: &RecordedCall, batch: &IterationBatch) -> Vec<Value> {
        report::row_mismatches(&self.recording, call, batch).iter()
            .map(|mismatch| json!({ "tensor": self.recording.tensor_info(mismatch.operand).name, "tensor_rows": mismatch.tensor_rows, "op_batch_rows": mismatch.op_rows }))
            .collect()
    }

    /// Each storage the calls of this batch touch. Names may repeat; `id` is what a call's `storage_id` refers to, and an attached
    /// buffer has none, only `attached_to`. A position is an index into the listed calls. On one rank, what a call reads
    /// of another rank is in that GPU's memory and left out.
    fn storages(&self, sources: &[Vec<Source>], batch: &IterationBatch) -> Vec<Value> {
        let recording = &self.recording;
        let name = |tensor: &Tensor| recording.tensor_info(*tensor).name.clone();
        let (mut on_other_ranks, mut stand_ins) = (BTreeSet::new(), BTreeMap::new());
        for source in sources.iter().flatten().filter(|source| self.rank.is_some() && source.written_by.is_none()) {
            match source.crossing {
                Some((_, Crossing::Named)) => { on_other_ranks.insert(source.resolved.storage); }
                Some((rank, _)) => { stand_ins.insert(source.resolved.storage, rank); }
                None => {}
            }
        }
        // What a call on every rank writes for one of them, e.g. an all-to-all: every other rank only passes it by.
        let mut read_here: BTreeSet<Tensor> = sources.iter().flatten().map(|source| source.resolved.storage).collect();
        read_here.extend(recording.programs[self.program_index].output_ports.iter().flat_map(|(_, values)| values).map(|&value| self.resolve(value, batch).storage));
        let mut read_elsewhere: BTreeMap<Tensor, BTreeSet<u32>> = BTreeMap::new();
        for call in recording.calls.iter().filter(|call| self.rank.is_some() && call.program_index == self.program_index) {
            if let Some(&(_, rank)) = self.regions.scopes(call).first() {
                for storage in call.reads.iter().map(|&tensor| self.storage_as_recorded(tensor, batch)).filter(|storage| !read_here.contains(storage)) {
                    read_elsewhere.entry(storage).or_default().insert(rank);
                }
            }
        }
        let calls = self.calls.iter().map(|&index| &recording.calls[index]).enumerate().filter(|(_, call)| self.is_taken(call, batch));
        let uses = report::storage_uses(calls, |tensor| {
            let resolved = self.resolve(tensor, batch);
            (!on_other_ranks.contains(&resolved.storage)).then_some((resolved.tensor, resolved.storage))
        });
        uses.iter().flat_map(|usage| {
            let info = recording.tensor_info(usage.storage);
            // The cache behind a request state holds every request, not the rows of this batch.
            let size_is_the_caches = info.kind == TensorKind::RequestState && info.shape.iter().any(|extent| !matches!(extent, Extent::Fixed(_)));
            let mut held_by: Vec<String> = self.held_outside(info).into_iter().collect();
            held_by.extend(stand_ins.get(&usage.storage).map(|rank| format!("rank {rank}: its output is recorded in place of this rank's")));
            held_by.extend(read_elsewhere.get(&usage.storage).map(|ranks| format!("only rank {} reads it", ranks.iter().map(u32::to_string).collect::<Vec<_>>().join(", "))));
            held_by.extend(recording.programs[self.program_index].output_ports.iter()
                .filter(|(_, values)| values.iter().any(|&value| self.resolve(value, batch).storage == usage.storage))
                .map(|(port, _)| format!("output port {port}")));
            let last_use = |uses: &BTreeMap<Option<String>, usize>| uses.iter().map(|(stream, position)| json!({ "stream": stream, "call": position })).collect::<Vec<_>>();
            let kind = storage_kind(info.kind);
            let mut listed = vec![json!({ "storage": info.name, "id": usage.storage.0, "kind": kind, "bytes": if size_is_the_caches { None } else { report::value_bytes(info, batch) },
                "aliases": usage.aliases.iter().map(name).collect::<BTreeSet<_>>(), "calls": usage.calls, "first_write": usage.writes.first(),
                "in_place_writes": usage.writes.get(1..).unwrap_or_default(), "last_use": last_use(&usage.last_use), "held_by": held_by, "attached_to": null })];
            // Those a call of this batch writes, and those another rank wrote with the tensor.
            let attached: Vec<(&AttachedBuffer, Option<usize>)> = recording.attached_buffers.iter().filter(|attached| attached.tensor == usage.storage)
                .filter_map(|attached| {
                    let writer = attached.call.and_then(|call| usage.calls.iter().copied().find(|&position| self.calls[position] == call));
                    (writer.is_some() || usage.writes.is_empty()).then_some((attached, writer))
                }).collect();
            for (index, (buffer, writer)) in attached.iter().enumerate() {
                let replaced = attached.get(index + 1).and_then(|(_, writer)| *writer).unwrap_or(usize::MAX);
                let calls: Vec<usize> = usage.calls.iter().copied().filter(|&position| writer.is_none_or(|writer| position >= writer) && position <= replaced).collect();
                let uses = calls.iter().map(|&position| (async_scope_of(&recording.calls[self.calls[position]]).map(|(_, stream)| stream.to_string()), position)).collect();
                let rows = info.shape[0].resolve(batch).map(|rows| u64::from(rows.next_multiple_of(buffer.row_multiple)));
                listed.push(json!({ "storage": buffer.name, "id": null, "kind": kind, "bytes": rows.zip(buffer.bytes_per_row).map(|(rows, bytes)| rows * bytes),
                    "aliases": [], "calls": calls, "first_write": writer, "in_place_writes": [], "last_use": last_use(&uses), "held_by": held_by, "attached_to": usage.storage.0 }));
            }
            listed
        }).collect()
    }
}

fn workspace_json(workspace: &Workspace) -> Value {
    json!({ "name": workspace.name, "bytes": workspace.bytes, "kind": workspace.kind.as_str(), "share_key": workspace.share_key,
        "zero_on_entry": workspace.zero_on_entry })
}

fn storage_kind(kind: TensorKind) -> &'static str {
    match kind {
        TensorKind::Activation => "activation",
        TensorKind::InputPort => "input port",
        TensorKind::Parameter => "parameter",
        TensorKind::ParameterGradient { .. } => "parameter gradient",
        TensorKind::OptimizerState => "optimizer state",
        TensorKind::RequestState => "request state",
    }
}

fn path_text(path: &BatchPath) -> String {
    path.iter().map(|step| match step {
        BatchStep::Rank(rank) => format!("rank {rank}"),
        BatchStep::Named(name) => name.to_string(),
    }).collect::<Vec<_>>().join("/")
}

fn predicate_text(predicate: &BatchPredicate, path: &BatchPath) -> String {
    let negation = if predicate.expected_result { "" } else { "not " };
    let place = if path.is_empty() { String::new() } else { format!(" on {}", path_text(path)) };
    format!("{negation}{:?}{place}", predicate.condition)
}

/// A config's dimensions as numbers, without the formula they came from.
fn plain_dims(config: &Value) -> Value {
    match config {
        Value::Object(fields) if fields.contains_key("value") && fields.contains_key("bindings") => fields["value"].clone(),
        Value::Object(fields) => fields.iter().map(|(key, field)| (key.clone(), plain_dims(field))).collect(),
        Value::Array(items) => items.iter().map(plain_dims).collect(),
        other => other.clone(),
    }
}

/// Checks one training step: these programs ran, every call that launches has its Inputs, and the others say why not.
#[cfg(test)]
pub(crate) fn assert_lists(runs: &[Value], programs: &[&str]) {
    assert_eq!(runs.iter().map(|run| run["program"].as_str().unwrap()).collect::<Vec<_>>(), programs);
    for run in runs {
        let calls = run["calls"].as_array().unwrap();
        assert!(calls.iter().any(|call| call["launched"] == true));
        for call in calls {
            let launches = call["kernels"].as_array().unwrap().iter().any(|kernel| !kernel["launches"].as_array().unwrap().is_empty());
            assert_eq!(call["launched"] == true, launches, "{}", call["name"]);
            assert_eq!(launches, call["not_launched_because"].is_null(), "{}", call["name"]);
            assert_eq!(call["row_mismatches"], json!([]), "{}", call["name"]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::cache::interp::CoverageFlags;
    use crate::timing::dims::Dim;
    use crate::timing::kernels::{ElementwiseSpec, Fp8PerTokenGroupQuantSpec, Nvfp4QuantSpec, SingleGemmSpec};
    use crate::timing::{BackendDefaults, DType, PerfApiBridge};
    use crate::unison::batch::RowCountSource;
    use crate::unison::compile::LayerFolding;
    use crate::unison::dsl;
    use crate::unison::op::{self, GemmOutput};

    fn build(program: &str) -> CompiledProgram {
        let recording = dsl::record("NVIDIA B200", || {
            let weight = dsl::parameter("weight", vec![Dim::lit(64), Dim::lit(64)], DType::Bf16);
            dsl::begin_program(program.into());
            let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
            dsl::output_port("outputs", vec![op::gemm("proj", input, weight.transposed(), GemmOutput::New)]);
            dsl::end_program();
        });
        let backends = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"]);
        CompiledProgram::build(&recording, program, "model", LayerFolding::AdjacentIdentical, &backends, &PerfApiBridge::structure_only()).unwrap()
    }

    fn eval(program: &CompiledProgram) -> crate::timing::cache::interp::LeafMetrics {
        program.eval(&IterationBatch { token_count: 8, ..Default::default() }, &mut Vec::new(), &mut Vec::new())
    }

    #[test]
    fn every_evaluation_is_listed_in_order_and_is_a_miss() {
        let (total, runs) = collect(None, WorkspaceParams::default(), || {
            let programs = [build("forward"), build("backward")];
            programs.iter().map(eval).collect::<Vec<_>>()
        });
        assert_eq!(runs.iter().map(|run| run["program"].as_str().unwrap()).collect::<Vec<_>>(), ["forward", "backward"]);
        assert_eq!(runs[0]["calls"][0]["kernels"][0]["launches"][0]["input"], json!({ "m": 8 }));
        assert!(total.iter().all(|total| total.coverage.contains(CoverageFlags::NO_COVERAGE)));
    }

    /// The mode ends with the scope, also when it is left by a panic; a program built outside lists nothing.
    #[test]
    fn nothing_is_listed_outside_the_scope() {
        assert!(std::panic::catch_unwind(|| collect(None, WorkspaceParams::default(), || panic!("inside"))).is_err());
        assert!(!is_collecting());
        let outside = build("forward");
        let ((), runs) = collect(None, WorkspaceParams::default(), || { eval(&outside); });
        assert!(runs.is_empty());
    }

    /// A storage lasts to its last reader under any name, on any stream, and an `if_else` is the side this batch takes.
    #[test]
    fn storages_last_to_their_last_reader() {
        let few_rows = BatchPredicate::row_count_at_most(RowCountSource::Tokens, 16);
        let recording = dsl::record("NVIDIA B200", || {
            let weight = dsl::parameter("weight", vec![Dim::lit(64), Dim::lit(64)], DType::Bf16);
            let proj = |name: &str, input| op::gemm(name, input, weight.transposed(), GemmOutput::New);
            dsl::begin_program("forward".into());
            let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
            let joined = dsl::if_else(&few_rows, "joined", || proj("when_few", input), || proj("when_many", input));
            let (handle, _) = dsl::start_async(dsl::AsyncStream::new("side"), || proj("side", joined));
            let last = proj("last", input);
            dsl::wait(handle);
            dsl::output_port("outputs", vec![last]);
            dsl::end_program();
        });
        let backends = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"]);
        let ((), runs) = collect(None, WorkspaceParams::default(), || {
            let program = CompiledProgram::build(&recording, "forward", "model", LayerFolding::AdjacentIdentical, &backends, &PerfApiBridge::structure_only()).unwrap();
            for token_count in [8, 32] {
                program.eval(&IterationBatch { token_count, ..Default::default() }, &mut Vec::new(), &mut Vec::new());
            }
        });
        for (run, taken, other, rows) in [(&runs[0], "when_few", "when_many", 8), (&runs[1], "when_many", "when_few", 32)] {
            let find = |name: &str| run["storages"].as_array().unwrap().iter().find(|storage| storage["storage"] == name);
            let call = |name: &str| run["calls"].as_array().unwrap().iter().position(|call| call["name"] == name).unwrap();
            assert!(find(&format!("{other}.output")).is_none());
            let storage = find(&format!("{taken}.output")).unwrap();
            assert_eq!(storage["bytes"], json!(rows * 64 * 2));
            assert_eq!(storage["aliases"], json!(["joined"]));
            assert_eq!(storage["first_write"], json!(call(taken)));
            assert_eq!(storage["held_by"], json!([]));
            assert!(storage["last_use"].as_array().unwrap().contains(&json!({ "stream": "side", "call": call("side") })), "{storage}");
            assert_eq!(find("input").unwrap()["held_by"], json!(["input port"]));
            assert_eq!(find("last.output").unwrap()["held_by"], json!(["output port outputs"]));
        }
    }

    /// The scales of a quantized tensor are a storage of their own, until a transposed copy replaces them, and so are those a weight is
    /// loaded with; a kernel's workspace is listed with it, and null where neither its op nor its math says.
    #[test]
    fn scales_and_workspaces_are_listed() {
        let recording = dsl::record("NVIDIA B200", || {
            let weight = dsl::parameter("weight", vec![Dim::lit(256), Dim::lit(256)], DType::Bf16);
            op::attach_packed_weight_scale(weight);
            dsl::begin_program("forward".into());
            let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(256))], DType::Bf16, false);
            let by_rows = op::fp8_per_token_group_quant("by_rows", input, 128, "ue8m0_row_major");
            op::transpose_block_scale("transpose", by_rows, 128);
            let packed = op::fp8_per_token_group_quant("packed", input, 128, "ue8m0_packed_int32");
            let projected = op::gemm("proj", input, weight.transposed(), GemmOutput::New);
            let sum = op::add("sum", input, projected);
            dsl::output_port("outputs", vec![by_rows, packed, sum]);
            dsl::end_program();
        });
        let backends = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"])
            .kind::<Fp8PerTokenGroupQuantSpec>(&["vllm_cuda"]).kind::<ElementwiseSpec>(&["triton"]);
        let ((), runs) = collect(None, WorkspaceParams::default(), || {
            let program = CompiledProgram::build(&recording, "forward", "model", LayerFolding::AdjacentIdentical, &backends, &PerfApiBridge::structure_only()).unwrap();
            program.eval(&IterationBatch { token_count: 6, ..Default::default() }, &mut Vec::new(), &mut Vec::new());
        });
        let attached: Vec<Value> = runs[0]["storages"].as_array().unwrap().iter().filter(|storage| !storage["attached_to"].is_null())
            .map(|storage| json!([storage["storage"], storage["bytes"], storage["first_write"], storage["last_use"][0]["call"]])).collect();
        assert_eq!(attached, [
            json!(["by_rows.output.scale", 6 * 2 * 4, 0, 1]),
            json!(["by_rows.output.transposed_scale", 6 * 2 * 4, 1, 1]),
            json!(["packed.output.scale", 8 * 4, 2, 2]),
            json!(["weight.scale", 256 * 4, null, 3]),
        ]);
        let workspaces: Vec<&Value> = runs[0]["calls"].as_array().unwrap().iter().map(|call| &call["kernels"][0]["workspaces"]).collect();
        assert_eq!(workspaces, [&json!([]), &Value::Null, &json!([]), &Value::Null, &json!([])]);
    }

    /// A 4-bit value takes half a byte; its scales are listed beside it.
    #[test]
    fn four_bit_tensors_are_listed_at_half_a_byte() {
        let recording = dsl::record("NVIDIA B200", || {
            let weight = |name: &str, dtype| dsl::parameter(name, vec![Dim::lit(64), Dim::lit(256)], dtype);
            let (nvfp4, mxfp4) = (weight("nvfp4", DType::Nvfp4E2m1), weight("mxfp4", DType::Mxfp4E2m1));
            dsl::begin_program("forward".into());
            let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(256))], DType::Bf16, false);
            let linear = op::nvfp4_quant("linear", input, 16, "linear_e4m3");
            let swizzled = op::nvfp4_quant("swizzled", input, 16, "swizzled_e4m3");
            dsl::record_call(CallKind::Identity, "read", vec![nvfp4, mxfp4], vec![], None);
            dsl::output_port("outputs", vec![linear, swizzled]);
            dsl::end_program();
        });
        let backends = BackendDefaults::new().kind::<Nvfp4QuantSpec>(&["vllm_cuda"]);
        let ((), runs) = collect(None, WorkspaceParams::default(), || {
            let program = CompiledProgram::build(&recording, "forward", "model", LayerFolding::AdjacentIdentical, &backends, &PerfApiBridge::structure_only()).unwrap();
            program.eval(&IterationBatch { token_count: 6, ..Default::default() }, &mut Vec::new(), &mut Vec::new());
        });
        let bytes = |name: &str| runs[0]["storages"].as_array().unwrap().iter().find(|storage| storage["storage"] == name).map(|storage| storage["bytes"].clone());
        for (name, expected) in [("linear.output", 6 * 128), ("linear.output.scale", 6 * 16), ("swizzled.output", 6 * 128), ("swizzled.output.scale", 128 * 16),
            ("nvfp4", 64 * 128), ("nvfp4.scale", 64 * 16), ("mxfp4", 64 * 128), ("mxfp4.scale", 64 * 8)] {
            assert_eq!(bytes(name), Some(json!(expected)), "{name}");
        }
    }

    /// One rank's own program goes on with its own output of a region, and says where the recording names only another's.
    #[test]
    fn one_rank_is_listed_with_its_own_tensors() {
        let recording = dsl::record("NVIDIA B200", || {
            let weight = dsl::parameter("weight", vec![Dim::lit(64), Dim::lit(64)], DType::Bf16);
            let proj = |name: &str, input| op::gemm(name, input, weight.transposed(), GemmOutput::New);
            dsl::begin_program("forward".into());
            let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
            let on_ranks = |name: &str| dsl::per_rank(3, |rank| proj(&format!("{name}{rank}"), input));
            let own = proj("reads_own", dsl::own_rank("ranks", on_ranks("a")));
            let stands = proj("reads_representative", dsl::one_rank_for_all("busiest", on_ranks("b")[0], Approximation::PriceOnly("one is priced")));
            let unsaid = proj("reads_undeclared", on_ranks("c")[0]);
            dsl::output_port("outputs", vec![own, stands, unsaid]);
            dsl::end_program();
        });
        let backends = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"]);
        let list = |rank: Option<Vec<u32>>| {
            let ((), mut runs) = collect(rank, WorkspaceParams::default(), || {
                eval(&CompiledProgram::build(&recording, "forward", "model", LayerFolding::AdjacentIdentical, &backends, &PerfApiBridge::structure_only()).unwrap());
            });
            runs.remove(0)
        };
        let read = |run: &Value, name: &str| run["calls"].as_array().unwrap().iter().find(|call| call["name"] == name).unwrap()["reads"][0].clone();
        let all = list(None);
        for (name, meaning) in [("reads_own", "own"), ("reads_representative", "representative"), ("reads_undeclared", "undeclared")] {
            assert_eq!(read(&all, name)["from_rank"]["stands_for"], meaning);
        }
        let run = list(Some(vec![2]));
        assert!(run["calls"].as_array().unwrap().iter().all(|call| call["ranks"] == json!([]) || call["ranks"] == json!([2])));
        let own = read(&run, "reads_own");
        assert_eq!((&own["tensor"], &own["recorded_as"]), (&json!("a2.output"), &json!("a0.output")));
        assert_eq!(run["calls"][own["written_by"].as_u64().unwrap() as usize]["name"], "a2");
        assert_eq!(run["gaps"].as_array().unwrap().iter().map(|gap| gap["tensor"].as_str().unwrap()).collect::<BTreeSet<_>>(), BTreeSet::from(["b0.output", "c0.output"]));
        // Its memory holds its own output, and the first rank's nowhere.
        let storages: Vec<&str> = run["storages"].as_array().unwrap().iter().map(|storage| storage["storage"].as_str().unwrap()).collect();
        assert!(storages.contains(&"a2.output") && !storages.contains(&"a0.output"));
        assert_eq!(list(Some(vec![5]))["gaps"][0]["why"], "its region has 3 ranks at depth 0; rank [5] is none of them");
    }

    /// Of a launch of the whole group, a rank's memory holds what it reads for itself and what every rank reads.
    #[test]
    fn a_group_launch_lists_only_the_ranks_own_weights() {
        let recording = dsl::record("NVIDIA B200", || {
            let weight = |name: &str| dsl::parameter(name, vec![Dim::lit(64), Dim::lit(64)], DType::Bf16);
            let (experts, shared, router) = ([weight("experts0"), weight("experts1")], weight("shared"), weight("router"));
            dsl::begin_program("forward".into());
            let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
            let hidden = dsl::per_rank(2, |rank| op::gemm(&format!("router{rank}"), input, router.transposed(), GemmOutput::New));
            dsl::record_call(CallKind::Identity, "group_launch", vec![hidden[0], experts[0], hidden[1], experts[1], shared], vec![], None);
            dsl::set_rank_reads(vec![vec![hidden[0], experts[0]], vec![hidden[1], experts[1]]]);
            // Both ranks read the one tensor that stands for each rank's own.
            dsl::record_call(CallKind::Identity, "same_on_all", vec![shared, shared], vec![], None);
            dsl::set_rank_reads(vec![vec![shared], vec![shared]]);
            dsl::end_program();
        });
        let backends = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"]);
        let parameters = |rank: Option<Vec<u32>>| {
            let ((), runs) = collect(rank, WorkspaceParams::default(), || {
                eval(&CompiledProgram::build(&recording, "forward", "model", LayerFolding::AdjacentIdentical, &backends, &PerfApiBridge::structure_only()).unwrap());
            });
            let storages = runs[0]["storages"].as_array().unwrap();
            storages.iter().filter(|storage| storage["kind"] == "parameter").map(|storage| storage["storage"].as_str().unwrap().to_string()).collect::<BTreeSet<_>>()
        };
        let named = |names: &[&str]| names.iter().map(|name| name.to_string()).collect::<BTreeSet<_>>();
        assert_eq!(parameters(None), named(&["experts0", "experts1", "shared", "router"]));
        assert_eq!(parameters(Some(vec![0])), named(&["experts0", "shared", "router"]));
        assert_eq!(parameters(Some(vec![1])), named(&["experts1", "shared", "router"]));
    }
}
