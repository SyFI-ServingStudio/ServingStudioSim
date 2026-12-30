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

use kernel::kernels::engine::answering_misses;
use kernel::SlotInput;
use crate::batch::{BatchPath, BatchPredicate, BatchStep, IterationBatch};
use crate::compile::CompiledProgram;
use crate::dsl::{async_scope_of, Approximation, AttachedBuffer, CallKind, Extent, RankChoice, RecordedCall, Recording, Scope, Tensor, TensorInfo, TensorKind};
use crate::compile::export::approximations_json;
use crate::query_shard;
use crate::math::OpMath;
use crate::workspace::{Workspace, WorkspaceParams};
use crate::compile::report;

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

pub fn is_collecting() -> bool {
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
                    json!({ "input": input, "candidate_backends": launches.own_config(index).map_or_else(|| candidates.clone(), |config| config["backends"].clone()) })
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
