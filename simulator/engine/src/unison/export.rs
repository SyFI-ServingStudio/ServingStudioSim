//! Execution IR: a compiled Unison program on one concrete iteration, as JSON, so that `profiling/program_exec` can launch its kernels in
//! order on a real GPU.
//!
//! [`export`] is the same for every model; everything comes from the recording and the compiled program:
//! - `tensors`: each tensor's shape (symbols, and values in this iteration), dtype (plus the checkpoint's if loading converts it), kind
//!   and view (the tensor underneath and the offset in the last dimension; for a select, the side this iteration takes);
//! - `calls`: in recording order, with the parameter name of each tensor read or written
//!   ([`OpDescription::operand_names`](crate::op::OpDescription::operand_names)), the stream, whether it runs in this iteration,
//!   and its slots. `math` is the formula and constants ([`OpMath`]), `note` what is easy to get wrong beyond the formula; null if not
//!   stated;
//! - `slots`: L1 kind, config, Input and whether it runs. One that runs also has the chosen backend, its `launches` ([`SlotLaunches`]:
//!   for each, the profiler arguments `args`, including a fused MoE's expert distribution, and which rows the prediction read), `repeat`
//!   for the whole group of launches, and the total time predicted from profile.db.
//!
//! An IR is one rank's program ([`RankView`]): of a `dsl::per_rank` region only this rank's calls stay; calls outside are the same for
//! every rank.
//!
//! Prediction and execution use the same `args`. If the Input is on a grid point, they are the row the prediction read. If not,
//! `prediction.rows_read` has more than one row or `prediction.extrapolated` is true: the prediction is interpolated or extrapolated, not
//! measured with these arguments.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};

use crate::timing::kernels::engine::KernelQueryEntry;
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::compile::CompiledProgram;
use crate::unison::dsl::{async_scope_of, Approximation, CallKind, Extent, FirstRow, RankChoice, RecordedCall, Recording, Scope, Tensor, TensorKind, View, DEFAULT_STREAM};
use crate::unison::report;
use crate::model::query_shard;
use crate::op::math::OpMath;
use crate::op::SlotLaunches;
use crate::unison::trace::{DurationSource, MixedDurations};

/// Version of the IR; the executor accepts only its own.
pub const IR_VERSION: u32 = 4;

/// The execution IR of rank `rank` of program `program` on `batch`. `predict` predicts every slot on a batch ([`trace::mixed_durations`],
/// or [`MixedDurations::placeholder_only`] in tests).
pub fn export(recording: &Recording, program: &str, compiled: &CompiledProgram, batch: &IterationBatch, predict: impl Fn(&IterationBatch) -> MixedDurations, rank: u32)
    -> Result<Value, String> {
    if !batch.rank_batches.is_empty() {
        return Err("the execution IR only supports programs with the same batch on every rank".to_string());
    }
    // Shapes, launches and backends are this rank's own; the time is the priced one, which gives every rank the same rows.
    let priced_inputs = compiled.slot_inputs(batch).0;
    let priced = predict(batch);
    let own_batch = query_shard::batch_of_rank(batch, rank);
    let own_predictions = own_batch.as_ref().map(&predict);
    let (batch, durations) = (own_batch.as_ref().unwrap_or(batch), own_predictions.as_ref().unwrap_or(&priced));
    let program_index = recording.program_index(program);
    let (inputs, slot_executed) = compiled.slot_inputs(batch);
    let launches = compiled.slot_launches(batch);
    let call_slots = compiled.call_slot_indices();
    let all_calls: Vec<(usize, &RecordedCall)> = recording.calls.iter().enumerate().filter(|(_, call)| call.program_index == program_index).collect();
    let rank_view = RankView::new(&all_calls, rank)?;
    let program_calls: Vec<(usize, &RecordedCall)> = all_calls.into_iter().filter(|(_, call)| rank_view.runs(call)).collect();
    let slots = compiled.tree().slots.iter().enumerate()
        .map(|(index, slot)| {
            let input = serde_json::to_value(&inputs[index]).map_err(|error| error.to_string())?;
            let mut exported = json!({
                "index": index, "name": slot.name, "kind": slot.kind, "kernel_config": slot.kernel_config, "input": input,
                "executed": slot_executed[index],
            });
            if slot_executed[index] {
                let launch = launches_of(index, &slot.kind, &slot.kernel_config, launches[index].as_ref().unwrap(), durations, &priced).map_err(|error| format!("slot {}: {error}", slot.name))?;
                exported.as_object_mut().unwrap().extend(launch.as_object().unwrap().clone());
                let priced_input = serde_json::to_value(&priced_inputs[index]).map_err(|error| error.to_string())?;
                if priced_input != exported["input"] {
                    exported["prediction"]["approximation"] = json!({ "effect": "price_only", "priced_input": priced_input,
                        "reason": "every rank is priced with the same share of the sharded rows; this rank launches its own" });
                    exported["prediction"]["exact_row"] = json!(false);
                }
            }
            Ok(exported)
        })
        .collect::<Result<Vec<Value>, String>>()?;

    // A call runs if its predicates hold and at least one slot launches.
    let predicates_met = |call: &RecordedCall| call.predicates.iter().all(|(predicate, path)| predicate.is_met(batch.at_path(path)));
    let executed: BTreeMap<usize, bool> = program_calls.iter()
        .map(|&(index, call)| {
            let launches = call_slots.get(&index).is_none_or(|slots| slots.iter().any(|&slot| slot_executed[slot]));
            (index, predicates_met(call) && launches)
        })
        .collect();
    // Ops without a kernel on the chosen backend: their output is their input.
    let forwarding_slots = compiled.forwarding_slots(batch);
    let forwards = |index: usize| call_slots.get(&index).is_some_and(|slots| slots.iter().all(|&slot| forwarding_slots[slot]));
    let forwarded: BTreeMap<Tensor, Tensor> = program_calls.iter()
        .filter(|&&(index, call)| forwards(index) && predicates_met(call))
        .map(|(_, call)| (call.writes[0], rank_view.on_this_rank(call.reads[0])))
        .collect();
    let written = program_calls.iter().filter(|(_, call)| predicates_met(call)).flat_map(|(_, call)| call.writes.iter())
        .map(|&tensor| recording.storage_of(tensor)).collect();
    let views = ViewResolver { recording, program_calls: &program_calls, batch, written, rank_view: &rank_view, forwarded };

    let mut used: BTreeSet<Tensor> = BTreeSet::new();
    let mut calls = Vec::new();
    for &(index, call) in &program_calls {
        call.reads.iter().chain(&call.writes).for_each(|&tensor| collect_with_bases(recording, &rank_view, tensor, &mut used));
        let mut exported = export_call(index, call, &rank_view, executed[&index], call_slots.get(&index).cloned().unwrap_or_default())?;
        let row_mismatches = if executed[&index] { views.row_mismatches(call) } else { Vec::new() };
        if !row_mismatches.is_empty() {
            exported["row_mismatches"] = json!(row_mismatches);
        }
        if forwards(index) {
            exported["kind"] = json!("identity");
        }
        calls.push(exported);
    }
    let output_ports: Vec<Value> = recording.programs[program_index].output_ports.iter()
        .map(|(name, tensors)| {
            tensors.iter().for_each(|&tensor| collect_with_bases(recording, &rank_view, tensor, &mut used));
            json!({ "name": name, "tensors": tensors.iter().map(|&tensor| rank_view.on_this_rank(tensor).0).collect::<Vec<_>>() })
        })
        .collect();
    let tensors = used.iter().map(|&tensor| export_tensor(recording, tensor, &views)).collect::<Result<Vec<_>, String>>()?;

    Ok(json!({
        "version": IR_VERSION,
        "program": program,
        "gpu_name": recording.gpu_name,
        "rank": rank,
        "batch": {
            // Row order of tensors whose first dimension is Tokens; within a kind, requests follow the two lists below.
            "row_order": ["decode", "prefill"],
            "tokens": batch.token_count, "padded_tokens": batch.padded_token_count, "requests": batch.request_count,
            "prefill_chunk_pairs": batch.prefill_chunk_pairs, "decode_kv_lens": batch.decode_kv_lens(),
        },
        "tensors": tensors,
        // Segments with several implementations: the one this deployment chose and the options. The others are not in calls.
        "segment_variants": recording.segment_variants.iter().filter(|entry| entry.program_index == program_index)
            .map(|entry| json!({ "segment": entry.segment, "layer": entry.layer_index, "chosen": entry.chosen, "options": entry.options })).collect::<Vec<_>>(),
        "calls": calls,
        "slots": slots,
        "output_ports": output_ports,
    }))
}

/// A slot that runs: backend and arguments of each launch, and the prediction. `backend` is the one all launches share, or null. The time
/// comes from `priced`.
fn launches_of(index: usize, kind: &str, config: &Value, launches: &SlotLaunches, durations: &MixedDurations, priced: &MixedDurations) -> Result<Value, String> {
    let entry = inventory::iter::<KernelQueryEntry>.into_iter().find(|entry| entry.kind == kind).ok_or_else(|| format!("the kernel registry has no kind {kind}"))?;
    let first_candidate = config["backends"][0].as_str().ok_or("the config has no candidate backend")?;
    let backends: Vec<&str> = match durations.measured_backends[index].as_slice() {
        [] => (0..launches.inputs.len()).map(|launch| launches.restricted_to(launch).map_or(first_candidate, |backends| backends[0])).collect(),
        measured => measured.iter().map(String::as_str).collect(),
    };
    let exported = launches.inputs.iter().zip(&backends).map(|(input, backend)| {
        let input = serde_json::to_value(input).map_err(|error| error.to_string())?;
        launch_of(entry, config, backend, &input)
    }).collect::<Result<Vec<Value>, String>>()?;
    let all_launches = |field: &str, expected: bool| exported.iter().all(|launch| launch[field] == expected);
    let measured = priced.sources[index] == DurationSource::Measured;
    let common_backend = backends.first().filter(|first| backends.iter().all(|backend| backend == *first));
    Ok(json!({
        "backend": common_backend,
        "profile_kind": (entry.profile_kind)(),
        "repeat": launches.repeat,
        "prediction": {
            "time_ms": measured.then(|| f64::from(priced.slots[index].m.time_ms) * f64::from(launches.repeat)),
            "exact_row": all_launches("exact_row", true),
            "extrapolated": !all_launches("extrapolated", false),
        },
        "launches": exported,
    }))
}

/// One launch: its arguments, and the profile.db rows the prediction read.
fn launch_of(entry: &KernelQueryEntry, config: &Value, backend: &str, input: &Value) -> Result<Value, String> {
    let args = (entry.args_at_input)(config.clone(), backend, input).map_err(|error| error.to_string())?;
    let rows = (entry.rows)(config.clone(), Some(backend), std::slice::from_ref(input)).map_err(|error| error.to_string())?;
    let read = &rows["inputs"][0];
    let row_indices: Vec<usize> = read["rows"].as_array().unwrap().iter().map(|row| row.as_u64().unwrap() as usize).collect();
    let extrapolated = read["extrapolated"].as_bool().unwrap();
    let exact_row = !extrapolated && row_indices.len() == 1;
    if exact_row && rows["rows"][row_indices[0]]["args"] != args {
        return Err("the arguments on a grid point differ from the row the prediction read".to_string());
    }
    Ok(json!({
        "backend": backend, "args": args, "exact_row": exact_row, "extrapolated": extrapolated,
        "rows_read": row_indices.iter().map(|&row| rows["rows"][row]["coords"].clone()).collect::<Vec<_>>(),
    }))
}

fn export_call(index: usize, call: &RecordedCall, rank_view: &RankView, executed: bool, slots: Vec<usize>) -> Result<Value, String> {
    let names = call.op_description.as_ref().map(|description| description.operand_names()).unwrap_or_default();
    let bind = |tensors: &[Tensor], names: &[&str], fallback: &str| -> Result<Vec<Value>, String> {
        if !names.is_empty() && names.len() != tensors.len() {
            return Err(format!("{}: {} operands but {} parameter names ({names:?})", call.name, tensors.len(), names.len()));
        }
        Ok(tensors.iter().enumerate()
            .map(|(position, &tensor)| json!({ "name": names.get(position).map_or_else(|| format!("{fallback}_{position}"), |name| name.to_string()), "tensor": rank_view.on_this_rank(tensor).0 }))
            .collect())
    };
    let (kind, waits_for) = match call.kind {
        CallKind::Op => ("op", None),
        CallKind::Identity => ("identity", None),
        CallKind::Wait { handle_id } => ("wait", Some(handle_id)),
    };
    let async_scope = async_scope_of(call);
    Ok(json!({
        "index": index,
        "kind": kind,
        "name": call.name,
        "layer": call.layer_index,
        "reads": bind(&call.reads, names.reads, "read")?,
        "writes": bind(&call.writes, names.writes, "write")?,
        "stream": async_scope.map_or(DEFAULT_STREAM, |(_, stream)| stream),
        "async_handle": async_scope.map(|(handle, _)| handle),
        "waits_for": waits_for,
        "executed": executed,
        "include_in_total": call.include_in_total,
        "slots": slots,
        "math": call.math,
        // What is easy to get wrong beyond the formula.
        "note": call.math.as_ref().and_then(OpMath::note).or(call.note),
        // Set where the program leaves a rank region: "own" (every rank goes on with its own tensor, not rank 0's) or "representative".
        "rank_choice": call.rank_choice.map(|choice| match choice {
            RankChoice::Own => "own",
            RankChoice::Representative => "representative",
        }),
        // Where the call is not what the engine runs: "price_only" (the step is real, its price is borrowed from the call's slots) or
        // "undefined" (do not write engine code from it).
        "approximations": approximations_json(call),
    }))
}

pub(crate) fn approximations_json(call: &RecordedCall) -> Vec<Value> {
    call.approximations.iter().map(|(name, approximation)| {
        let (kind, reason) = match approximation {
            Approximation::PriceOnly(reason) => ("price_only", reason),
            Approximation::Undefined(reason) => ("undefined", reason),
        };
        json!({ "call": name, "kind": kind, "reason": reason })
    }).collect()
}

fn collect_with_bases(recording: &Recording, rank_view: &RankView, tensor: Tensor, used: &mut BTreeSet<Tensor>) {
    let tensor = rank_view.on_this_rank(tensor);
    if !used.insert(tensor) {
        return;
    }
    match recording.tensor_info(tensor).view {
        None => {}
        Some(View::Part { base }) | Some(View::Alias { base }) | Some(View::WithRows { base, .. }) => collect_with_bases(recording, rank_view, base, used),
        Some(View::Select { when_true, when_false, .. }) => {
            collect_with_bases(recording, rank_view, when_true, used);
            collect_with_bases(recording, rank_view, when_false, used);
        }
    }
}

/// The program as one rank sees it. All ranks of a `dsl::per_rank` record the same program, but calls outside the region name only one
/// rank's output (a MoE combine reads the busiest rank's). So the other ranks' outputs map to this rank's same output, by recording
/// order.
struct RankView {
    rank: u32,
    counterparts: BTreeMap<Tensor, Tensor>,
}

impl RankView {
    fn new(calls: &[(usize, &RecordedCall)], rank: u32) -> Result<Self, String> {
        let mut regions: BTreeMap<usize, BTreeMap<u32, Vec<&RecordedCall>>> = BTreeMap::new();
        for (_, call) in calls {
            let mut ranks = call.scopes.iter().filter_map(|scope| match scope {
                Scope::Rank { region_id, rank_index } => Some((*region_id, *rank_index)),
                _ => None,
            });
            if let Some((region, rank_index)) = ranks.next() {
                if ranks.next().is_some() {
                    return Err(format!("{}: the execution IR does not support nested per_rank", call.name));
                }
                regions.entry(region).or_default().entry(rank_index).or_default().push(call);
            }
        }
        let mut counterparts = BTreeMap::new();
        for ranks in regions.values() {
            let own = ranks.get(&rank).ok_or_else(|| format!("the per_rank region has {} ranks, no rank {rank}", ranks.len()))?;
            for other in ranks.values() {
                let same_shape = own.len() == other.len() && own.iter().zip(other).all(|(own, other)| own.writes.len() == other.writes.len());
                if !same_shape {
                    return Err(format!("{}: the ranks of per_rank recorded different calls and cannot be matched", own[0].name));
                }
                for (own, other) in own.iter().zip(other) {
                    counterparts.extend(other.writes.iter().copied().zip(own.writes.iter().copied()));
                }
            }
        }
        Ok(RankView { rank, counterparts })
    }

    fn runs(&self, call: &RecordedCall) -> bool {
        call.scopes.iter().all(|scope| !matches!(scope, Scope::Rank { rank_index, .. } if *rank_index != self.rank))
    }

    fn on_this_rank(&self, tensor: Tensor) -> Tensor {
        self.counterparts.get(&tensor).copied().unwrap_or(tensor)
    }
}

/// What this iteration makes of the views and the row counts: which side a select takes, and every tensor's size.
struct ViewResolver<'a> {
    recording: &'a Recording,
    program_calls: &'a [(usize, &'a RecordedCall)],
    batch: &'a IterationBatch,
    /// The storages written by calls whose predicates hold.
    written: BTreeSet<Tensor>,
    rank_view: &'a RankView,
    /// Output of an op without a kernel → its input.
    forwarded: BTreeMap<Tensor, Tensor>,
}

impl ViewResolver<'_> {
    /// Whether the tensor has contents in this iteration: ports and resident tensors always do, an activation needs a writer whose
    /// predicates hold.
    fn is_produced(&self, tensor: Tensor) -> Result<bool, String> {
        let tensor = self.rank_view.on_this_rank(tensor);
        if let Some(&source) = self.forwarded.get(&tensor) {
            return self.is_produced(source);
        }
        let info = self.recording.tensor_info(tensor);
        match info.view {
            Some(View::Part { base }) | Some(View::Alias { base }) | Some(View::WithRows { base, .. }) => self.is_produced(base),
            Some(View::Select { .. }) => self.is_produced(self.selected(tensor)?),
            None => Ok(info.kind != TensorKind::Activation || self.written.contains(&tensor)),
        }
    }

    /// The side a select takes: its predicate on the batch in use where the select was written.
    fn selected(&self, select: Tensor) -> Result<Tensor, String> {
        let info = self.recording.tensor_info(select);
        let Some(View::Select { predicate, batch_path, when_true, when_false }) = &info.view else { unreachable!("{} is not a select", info.name) };
        let batch = self.batch.find_at_path(batch_path).ok_or_else(|| format!("{}: the batch has no {batch_path:?}", info.name))?;
        let chosen = if predicate.is_met(batch) { *when_true } else { *when_false };
        if !self.is_produced(chosen)? {
            return Err(format!("{}: the select takes {}, but no call writes it in this iteration ({predicate:?})", info.name, self.recording.tensor_info(chosen).name));
        }
        Ok(chosen)
    }

    /// The shape in this iteration; None is a row count the deployment did not give. A select has the shape of the side it
    /// takes. A request state outlives the iteration, so its rows are the requests of the first call that touches it.
    fn shape(&self, tensor: Tensor) -> Result<Vec<Option<u32>>, String> {
        let info = self.recording.tensor_info(tensor);
        if let Some(View::Select { .. }) = info.view {
            return self.shape(self.rank_view.on_this_rank(self.selected(tensor)?));
        }
        if info.kind == TensorKind::RequestState {
            let state = self.recording.storage_of(tensor);
            let touches = |call: &RecordedCall| call.reads.iter().chain(&call.writes).any(|&operand| self.recording.storage_of(operand) == state);
            if let Some((_, call)) = self.program_calls.iter().find(|(_, call)| touches(call)) {
                let batch = self.batch.find_at_path(&call.batch_path);
                return Ok(info.shape.iter().map(|extent| match extent {
                    Extent::Fixed(dim) => Some(dim.get()),
                    rows => batch?.find_row_count(rows.row_count_source()),
                }).collect());
            }
        }
        Ok(info.shape.iter().map(|extent| extent.resolve(self.batch)).collect())
    }

    fn row_mismatches(&self, call: &RecordedCall) -> Vec<Value> {
        report::row_mismatches(self.recording, call, self.batch).into_iter().map(|mismatch| json!({
            "tensor": self.rank_view.on_this_rank(mismatch.operand).0, "rows": self.recording.tensor_info(mismatch.operand).shape[0].label(),
            "tensor_rows": mismatch.tensor_rows, "op_batch_rows": mismatch.op_rows,
        })).collect()
    }
}

fn export_tensor(recording: &Recording, tensor: Tensor, views: &ViewResolver) -> Result<Value, String> {
    let info = recording.tensor_info(tensor);
    // An unknown size is null.
    let shape = views.shape(tensor)?;
    let on_this_rank = |tensor: Tensor| views.rank_view.on_this_rank(tensor).0;
    let view = match &info.view {
        None => views.forwarded.get(&tensor).map_or(Value::Null, |source| json!({ "kind": "alias", "base": source.0 })),
        Some(View::Alias { base }) => json!({ "kind": "alias", "base": on_this_rank(*base) }),
        // shape[0] rows of the base from row first_row on; null is a start the model does not state. Padding goes after the
        // real rows, so a view between the two starts at 0.
        Some(View::WithRows { base, first_row }) => {
            let first_row = match first_row {
                FirstRow::Zero => Some(0),
                FirstRow::After(skipped) => skipped.resolve(views.batch),
                FirstRow::Unstated => {
                    let rows = [&info.shape[0], &recording.tensor_info(*base).shape[0]];
                    rows.iter().all(|rows| matches!(rows.row_count_source(), RowCountSource::Tokens | RowCountSource::PaddedTokens)).then_some(0)
                }
            };
            json!({ "kind": "with_rows", "base": on_this_rank(*base), "first_row": first_row })
        }
        Some(View::Part { base }) => {
            let base_info = recording.tensor_info(*base);
            let part = info.name.strip_prefix(&format!("{}.", base_info.name)).ok_or_else(|| format!("{}: the part name must start with {}", info.name, base_info.name))?;
            let position = base_info.parts.iter().position(|(name, _)| name == part).ok_or_else(|| format!("{} has no part named {part}", base_info.name))?;
            let offset: u32 = base_info.parts[..position].iter().map(|(_, width)| width.get()).sum();
            json!({ "kind": "part", "base": on_this_rank(*base), "part": part, "offset": offset })
        }
        Some(View::Select { when_true, when_false, .. }) => {
            json!({ "kind": "select", "base": on_this_rank(views.selected(tensor)?), "when_true": on_this_rank(*when_true), "when_false": on_this_rank(*when_false) })
        }
    };
    let kind = match info.kind {
        TensorKind::Activation => "activation",
        TensorKind::InputPort => "input_port",
        TensorKind::Parameter => "parameter",
        TensorKind::ParameterGradient { .. } => "parameter_gradient",
        TensorKind::OptimizerState => "optimizer_state",
        TensorKind::RequestState => "request_state",
    };
    Ok(json!({
        "id": tensor.0, "name": info.name, "kind": kind, "dtype": info.dtype.as_str(),
        "checkpoint_dtype": info.checkpoint_dtype.map(|dtype| dtype.as_str()), "shape": shape,
        "symbolic_shape": info.shape.iter().map(Extent::label).collect::<Vec<_>>(), "view": view,
    }))
}

/// Exports of small hand-written programs.
#[cfg(test)]
mod program_tests {
    use super::*;
    use crate::timing::bridge::DType;
    use crate::timing::kernels::SingleGemmSpec;
    use crate::timing::{BackendDefaults, Dim, PerfApiBridge};
    use crate::unison::compile::LayerFolding;
    use crate::unison::dsl;
    use crate::op::{self, GemmOutput};
    use crate::unison::report;

    /// Records `body(input [Tokens, 64], weight [64, 64])`; its results are the outputs.
    fn program(body: impl FnOnce(Tensor, Tensor) -> Vec<Tensor>) -> Recording {
        dsl::record("NVIDIA H200", || {
            let weight = dsl::parameter("weight", vec![Dim::lit(64), Dim::lit(64)], DType::Bf16);
            dsl::begin_program("forward".into());
            let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
            dsl::provide_row_counts(&[KEPT_ROWS]);
            dsl::output_port("outputs", body(input, weight));
            dsl::end_program();
        })
    }

    fn proj(name: &str, input: Tensor, weight: Tensor) -> Tensor {
        op::gemm(name, input, weight.transposed(), GemmOutput::New)
    }

    fn tokens(count: u32) -> IterationBatch {
        IterationBatch { token_count: count, padded_token_count: count, request_count: 1, ..Default::default() }
    }

    fn exported(recording: &Recording, batch: &IterationBatch) -> Result<Value, String> {
        let defaults = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"]);
        let compiled = CompiledProgram::build(recording, "forward", "test", LayerFolding::AllIdentical, &defaults, &PerfApiBridge::structure_only()).unwrap();
        export(recording, "forward", &compiled, batch, |batch| MixedDurations::placeholder_only(&compiled, batch, |_| 1.0), 0)
    }

    fn shape(ir: &Value, name: &str) -> Value {
        ir["tensors"].as_array().unwrap().iter().find(|tensor| tensor["name"] == name).unwrap_or_else(|| panic!("no tensor {name}"))["shape"].clone()
    }

    const KEPT_ROWS: RowCountSource = RowCountSource::Named("kept_rows");

    fn call<'a>(ir: &'a Value, name: &str) -> &'a Value {
        ir["calls"].as_array().unwrap().iter().find(|call| call["name"] == name).unwrap()
    }

    /// A row dimension is counted on the batch it was written on, and an op's output takes it from the input.
    #[test]
    fn rows_are_counted_on_the_batch_they_were_written_on() {
        let recording = program(|input, weight| {
            let own = dsl::on_batch("late", || {
                let port = dsl::input_port("late_input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
                proj("own", port, weight)
            });
            let kept = dsl::view_rows_after(input, KEPT_ROWS, KEPT_ROWS, "kept");
            let kept = dsl::on_batch("late", || proj("kept_proj", kept, weight));
            let whole = dsl::on_batch("late", || proj("unselected", input, weight));
            vec![proj("whole", input, weight), own, kept, whole]
        });
        let batch = tokens(1000).with_row_count("kept_rows", 100).with_named_batch("late", tokens(128).with_row_count("kept_rows", 100));
        let ir = exported(&recording, &batch).unwrap();
        let rows = ["whole.output", "own.output", "kept_proj.output", "unselected.output"].map(|name| shape(&ir, name)[0].clone());
        assert_eq!(rows, [json!(1000), json!(128), json!(100), json!(1000)]);
        let kept = ir["tensors"].as_array().unwrap().iter().find(|tensor| tensor["name"] == "kept").unwrap();
        assert_eq!(kept["view"]["first_row"], 100);
        // An op that runs on 128 rows but is given 1000 is reported, not resolved.
        let mismatches = call(&ir, "unselected")["row_mismatches"].as_array().unwrap();
        assert!(mismatches.iter().all(|mismatch| (&mismatch["tensor_rows"], &mismatch["op_batch_rows"]) == (&json!(1000), &json!(128))) && mismatches.len() == 2);
        assert!(["whole", "own", "kept_proj"].iter().all(|name| call(&ir, name)["row_mismatches"].is_null()));

        let memory = report::program_memory(&recording, 0, &batch);
        let bytes = |name: &str| memory.live_at_peak.iter().find(|(live, ..)| live == name).unwrap().1;
        assert_eq!((bytes("own.output"), bytes("kept_proj.output")), (128 * 64 * 2, 100 * 64 * 2));
    }

    /// A row count the deployment does not give is unknown in the export and named by the memory report.
    #[test]
    fn a_missing_row_count_is_unknown() {
        let recording = program(|input, weight| {
            dsl::view_with_rows(input, KEPT_ROWS, "kept");
            let made = dsl::uninitialized_activation("made", vec![Extent::BatchRows(KEPT_ROWS), Extent::Fixed(Dim::lit(64))], DType::Bf16, false);
            let output = proj("proj", input, weight);
            dsl::record_call(CallKind::Identity, "fill", vec![output], vec![made], None);
            vec![output, made]
        });
        let ir = exported(&recording, &tokens(10)).unwrap();
        assert_eq!(shape(&ir, "made"), json!([null, 64]));
        let memory = report::program_memory(&recording, 0, &tokens(10));
        assert!(memory.accuracy.to_string().contains("made"), "{}", memory.accuracy);
        assert!(memory.live_at_peak.iter().all(|(name, ..)| name != "made"));
    }

    /// One branch may be a value that exists either way: "project if needed, else keep the input".
    #[test]
    fn a_branch_may_keep_its_input() {
        let predicate = crate::unison::batch::BatchPredicate::flag("projects");
        let recording = program(|input, weight| {
            vec![proj("next", dsl::if_else(&predicate, "joined", || proj("proj", input, weight), || input), weight)]
        });
        for (flag, expected) in [(true, "proj.output"), (false, "input")] {
            let ir = exported(&recording, &tokens(100).with_flag("projects", flag)).unwrap();
            let tensors = ir["tensors"].as_array().unwrap();
            let joined = tensors.iter().find(|tensor| tensor["name"] == "joined").unwrap();
            assert_eq!(tensors.iter().find(|tensor| tensor["id"] == joined["view"]["base"]).unwrap()["name"], expected);
        }
    }
}
