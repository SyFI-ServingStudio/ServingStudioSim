//! Execution IR: a compiled Unison program on one concrete iteration, as JSON, so that `profiling/program_exec` can launch its kernels in
//! order on a real GPU.
//!
//! [`export`] is the same for every model; everything comes from the recording and the compiled program:
//! - `tensors`: each tensor's shape (symbols, and values in this iteration), dtype (plus the checkpoint's if loading converts it), kind
//!   and view (the tensor underneath and the offset in the last dimension; for a select, the side this iteration takes);
//! - `calls`: in recording order, with the parameter name of each tensor read or written
//!   ([`OpDescription::operand_names`](crate::unison::op::OpDescription::operand_names)), the stream, whether it runs in this iteration,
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
//!
//! [`generate`] is what `simulator unison-export` runs; it only builds the program from the command line.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::Serialize;
use serde_json::{json, Value};

use crate::unison::model::glm53_flash_config::Glm53FlashKernelPath;
use crate::unison::model::glm53_flash_config::{Glm53FlashModelCfg, Glm53FlashVllmParallel};
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::engine::KernelQueryEntry;
use crate::timing::PerfApiBridge;
use crate::unison::batch::{DecodeRequest, IterationBatch, RowCountSource};
use crate::unison::compile::CompiledProgram;
use crate::unison::dsl::{async_scope_of, Approximation, CallKind, Extent, FirstRow, RankChoice, RecordedCall, Recording, Scope, Tensor, TensorKind, View, DEFAULT_STREAM};
use crate::unison::listing;
use crate::unison::report;
use crate::unison::config_constants::ConfigConstants;
use crate::unison::model::glm53_flash_tp::{self, dsa::{DsaKernelPath, PrefillQuerySharding, ShortPrefillAttention}, ffn::MoeKernelPath, KernelPaths};
use crate::unison::model::query_shard;
use crate::unison::op::math::OpMath;
use crate::unison::op::workspace::WorkspaceParams;
use crate::unison::op::SlotLaunches;
use crate::unison::trace::{self, DurationSource, MixedDurations};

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

// ───── `simulator unison-export` ─────

/// Models that can be exported.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportModel {
    /// GLM-5.3-Flash (FP8 block), vLLM TP deployment.
    Glm53FlashTp,
}

/// A case: some consecutive layers and one iteration of decode requests (1 token each) plus at most one prefill chunk.
#[derive(Clone, Debug, clap::Args, Serialize)]
pub struct ExportCase {
    #[arg(long, value_enum, default_value = "glm53-flash-tp")]
    pub model: ExportModel,
    #[arg(long, default_value_t = 1)]
    pub tp_size: u16,
    /// Which rank of the TP group to export. EP ranks are ordered by load; 0 is the busiest.
    #[arg(long, default_value_t = 0)]
    pub rank: u32,
    /// vLLM's extra copies after the absorb and at the attention output: 3f667d7eb has them, 5629b2614 does not.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub mla_layout_copies: bool,
    /// Copy q/k/v to contiguous memory before FlashKDA: b443c1cc4e until 602811546b does; GLM in 3f667d7eb does not use FlashKDA,
    /// 5629b2614 does not copy.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub kda_qkv_copies: bool,
    /// Compute the router gate once per layer: so since fork commit 1768273c13; 3f667d7eb computes it twice.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub router_gate_once: bool,
    /// Transpose the quantization scales before the FP8 fused MoE (`moe.routed_scale_transpose`): 3f667d7eb does, 5629b2614 does not.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub moe_input_copy: bool,
    /// Attention of the prefill rows when no prefill context in the batch exceeds index_topk. vLLM's default is attend-all; its kernels
    /// have no profile.db rows yet, so those slots have no prediction in the IR (see no_prediction in the summary).
    #[arg(long, value_enum, default_value = "sparse-selected")]
    pub short_prefill_attention: ShortPrefillAttention,
    /// How sparse MLA prefill queries are split over the TP group. vLLM's TP default is by-tokens
    /// (`attention_config.sparse_mla_shard_q`), which needs tp_size > 1 and `--mla-layout-copies false`.
    #[arg(long, value_enum, default_value = "by-heads")]
    pub prefill_query_sharding: PrefillQuerySharding,
    /// With by-tokens, split by token only if the iteration has at least this many prefill rows: vLLM's
    /// `attention_config.sparse_mla_shard_q_min_tokens`.
    #[arg(long, default_value_t = query_shard::DEFAULT_MIN_PREFILL_TOKENS, value_parser = clap::value_parser!(u32).range(1..))]
    pub shard_q_min_tokens: u32,
    /// Replace the default backend of some calls: `call name=backend`, comma-separated; an empty string replaces none.
    #[arg(long, value_delimiter = ',')]
    pub call_backends: Vec<String>,
    /// First layer.
    #[arg(long)]
    pub layer: u32,
    /// Number of consecutive layers.
    #[arg(long, default_value_t = 1)]
    pub layer_count: u32,
    /// Decode requests (= decode tokens). The batch's token count must not need CUDA graph padding, or real and padded rows would differ.
    #[arg(long, default_value_t = 0)]
    pub requests: u32,
    /// Context length of each decode request.
    #[arg(long, default_value_t = 4096)]
    pub context_length: u32,
    /// Tokens of the prefill chunk; 0 for no prefill request.
    #[arg(long, default_value_t = 0)]
    pub prefill_tokens: u32,
    /// Tokens the prefill request already has in cache before the chunk.
    #[arg(long, default_value_t = 0)]
    pub prefill_prefix: u32,
    /// manifest.json of the routing corpus.
    #[arg(long)]
    pub token_corpus_file: String,
    #[arg(long, default_value = "NVIDIA B200")]
    pub gpu_name: String,
    /// Where to write the IR.
    #[arg(long)]
    #[serde(skip)]
    pub output: PathBuf,
    /// Where to write the same program's listing (one run of `unison-kernels`, with the IR's tensor ids); `launcher/memory_layout.py`
    /// lays out static addresses from it.
    #[arg(long)]
    #[serde(skip)]
    pub listing: Option<PathBuf>,
    /// The tile FlashInfer chose, for the fused MoE workspace in the listing; unknown if not given.
    #[arg(long, requires = "listing")]
    #[serde(skip)]
    pub moe_tile_tokens: Option<u32>,
}

/// CUDA graph capture sizes of the public preset.
fn capture_sizes() -> Vec<u32> {
    [1, 2, 4].into_iter().chain((8..=256).step_by(8)).chain((272..=2048).step_by(16)).collect()
}

impl ExportCase {
    fn kernel_path(&self) -> Glm53FlashKernelPath {
        Glm53FlashKernelPath { mla_layout_copies: self.mla_layout_copies, kda_qkv_copies: self.kda_qkv_copies, ..Default::default() }
    }

    fn kernel_paths(&self) -> KernelPaths {
        KernelPaths {
            moe: MoeKernelPath { router_gate_once: self.router_gate_once, input_copy: self.moe_input_copy },
            dsa: DsaKernelPath { short_prefill_attention: self.short_prefill_attention, prefill_query_sharding: self.prefill_query_sharding,
                shard_q_min_tokens: self.shard_q_min_tokens, ..Default::default() },
        }
    }

    /// A program that splits prefill queries by token also needs the batch of this rank's share.
    fn with_query_shard(&self, batch: IterationBatch, model: &Glm53FlashModelCfg) -> IterationBatch {
        match self.kernel_paths().dsa.query_shard_rule(model, u32::from(self.tp_size)) {
            Some(rule) => rule.attach_share_and_rows(batch),
            None => batch,
        }
    }

    /// The IR's top-level `query_sharding`: how this iteration splits by token, and the engine's conventions that belong to no single
    /// call (flags, exchange buffers). Null for by-heads.
    ///
    /// Source (vLLM 5629b2614): `v1/attention/ops/shardq.py`; in `model_executor/layers/attention/`, `mla_attention.py:612-631` and
    /// `sparse_mla_attention.py:297-300, 483-486`; `v1/attention/backends/mla/indexer.py:1000-1012, 1552-1590`.
    fn query_sharding(&self, batch: &IterationBatch, model: &Glm53FlashModelCfg) -> Value {
        let tp_size = u32::from(self.tp_size);
        let Some(rule) = self.kernel_paths().dsa.query_shard_rule(model, tp_size) else { return Value::Null };
        let applies = query_shard::shard_q().is_met(batch);
        let (heads, latent) = (model.num_attention_heads, model.kv_lora_rank);
        json!({
            "applies": applies,
            // Splits by token only if all four hold; counts only requests with more than max_decode_rows rows in this step.
            "rule": {
                "max_decode_rows": rule.max_decode_rows, "min_prefill_tokens": rule.min_prefill_tokens, "longest_context_above": rule.index_topk, "min_rows_per_rank": 1,
            },
            "blocks_per_request": rule.blocks_per_request(),
            // The rows each rank really gets; first_row counts from the first prefill row. The ranks' rows end to end are the engine's
            // token_ids, and their running sums are rank_offsets. Tensor shapes and launch arguments use this rank's rows; the price uses
            // ⌈len / tp⌉ rows for every rank.
            "rows_by_rank": applies.then(|| rule.rows_by_rank(&batch.prefill_chunk_pairs)),
            // Each step the engine builds metadata only from use_shardq of these two objects. A plugin that replaces the attention layer
            // must set both; missing one loses half the metadata.
            "engine_flags": [
                { "object": "static_forward_context[<attention layer name>]", "attribute": "use_shardq", "builds": "metadata.shardq of the latent cache: the row and request ids for the exchange and sparse attention" },
                { "object": "static_forward_context[<name of the indexer's k_cache>]", "attribute": "use_shardq", "builds": "metadata of the pool cache: the row ids and positions the indexer computes, and the query starts and ends after reordering" },
            ],
            // One per ubatch, shared by all layers; strings in the dimensions follow the engine's scheduler_config and parallel_config.
            "exchange_buffers": {
                "buffers": [
                    { "name": "q", "written_by": "heads_to_tokens", "dtype": "fp8_e4m3",
                      "shape": ["max(num_ubatches, 1)", format!("ceil(max_num_batched_tokens / {tp_size}) + 2 * max_num_seqs"), heads, latent] },
                    { "name": "out", "written_by": "tokens_to_heads", "dtype": "bf16", "shape": ["max(num_ubatches, 1)", "max_num_batched_tokens", heads / tp_size, latent] },
                ],
                "allocate": "call allocate_shardq_buffers once when the attention layer is built, before the KV cache is sized. It is a collective operation (symmetric memory): all ranks of the TP group call it together. Returns at once if already allocated",
                "lifetime": "shard_q and unshard_out return views of the buffers; the next exchange in the same direction (usually the next DSA layer) overwrites them",
                "memory": "every rank holds this much, taken from the memory available to the KV cache. The engine sizes the KV cache from free memory before and after startup, which accounts for it; kv_cache_memory_bytes set directly does not, so leave room for it. The simulator's KV capacity is the configured attn_gpu_memory_gb and does not subtract it",
            },
        })
    }
}


/// Records, compiles, predicts and writes the IR; returns the summary.
pub fn generate(case: &ExportCase) -> Result<Value, String> {
    let sizes = capture_sizes();
    if case.prefill_query_sharding == PrefillQuerySharding::ByTokens && (case.tp_size == 1 || case.mla_layout_copies) {
        return Err("--prefill-query-sharding by-tokens needs --tp-size above 1 and --mla-layout-copies false".to_string());
    }
    let batch = iteration_batch(case, &sizes)?;
    let ExportModel::Glm53FlashTp = case.model;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash.json");
    let model = Glm53FlashModelCfg::from_json(&path).map_err(|error| format!("cannot read {}: {error:?}", path.display()))?;
    let batch = case.with_query_shard(batch, &model);
    let constants = ConfigConstants::from_json(&path).map_err(|error| format!("{error:#}"))?;
    let parallel = Glm53FlashVllmParallel {
        tp_size: case.tp_size, enable_expert_parallel: case.tp_size > 1, max_model_len: 65536, gpu_name: case.gpu_name.clone(),
        cudagraph_capture_sizes: sizes.clone(), kernel_path: case.kernel_path(),
    };
    let demand = ExpertDemand::corpus(&case.token_corpus_file, 1, 0..model.num_moe_layers() as usize).map_err(|error| format!("cannot read the routing corpus: {error:#}"))?;
    let layers = case.layer..case.layer + case.layer_count;
    let call_backends = case.call_backends.iter().filter(|entry| !entry.is_empty())
        .map(|entry| entry.split_once('=').map(|(call, backend)| (call, &*backend.to_string().leak())).ok_or_else(|| format!("--call-backends takes call_name=backend, got {entry}")))
        .collect::<Result<Vec<(&str, &'static str)>, String>>()?;
    let build = || glm53_flash_tp::build_layer_range(&model, &parallel, &demand, &constants, case.kernel_paths(), layers.clone(), &call_backends, &PerfApiBridge::structure_only())
        .map_err(|error| format!("cannot build the program: {error}"));
    let (recording, compiled) = build()?;
    let bridge = PerfApiBridge::new().map_err(|error| format!("the Python perf_api bridge does not start (check PYO3_PYTHON / LD_LIBRARY_PATH / PYTHONPATH): {error}"))?;
    let predict = |batch: &IterationBatch| trace::mixed_durations(&compiled, batch, &bridge, |_| 0.0);
    let mut ir = export(&recording, glm53_flash_tp::LAYER_RANGE_PROGRAM, &compiled, &batch, predict, case.rank)?;
    let durations = predict(&batch);
    ir["query_sharding"] = case.query_sharding(&batch, &model);
    ir["case"] = serde_json::to_value(case).map_err(|error| error.to_string())?;
    std::fs::write(&case.output, serde_json::to_string_pretty(&ir).map_err(|error| error.to_string())?).map_err(|error| format!("cannot write {}: {error}", case.output.display()))?;
    if let Some(path) = &case.listing {
        let params = WorkspaceParams { moe_tile_tokens: case.moe_tile_tokens };
        let (evaluated, runs) = listing::collect(Some(vec![case.rank]), params, || build().map(|(_, compiled)| compiled.eval(&batch, &mut Vec::new(), &mut Vec::new())));
        evaluated?;
        let [run] = &runs[..] else { return Err(format!("the listing should have exactly one program, got {}", runs.len())) };
        std::fs::write(path, serde_json::to_string(run).map_err(|error| error.to_string())?).map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    }
    Ok(json!({
        "ir_path": case.output.display().to_string(),
        "calls": ir["calls"].as_array().unwrap().iter().filter(|call| call["executed"] == true).count(),
        "slots": ir["slots"].as_array().unwrap().iter().filter(|slot| slot["executed"] == true).map(|slot| json!({
            "name": slot["name"], "kind": slot["kind"], "backend": slot["backend"], "prediction": slot["prediction"],
        })).collect::<Vec<_>>(),
        "no_prediction": durations.placeholder_reasons.iter().map(|((kind, reason), slots)| json!({ "kind": kind, "reason": reason, "slots": slots })).collect::<Vec<_>>(),
    }))
}

fn iteration_batch(case: &ExportCase, capture_sizes: &[u32]) -> Result<IterationBatch, String> {
    let batch = IterationBatch {
        token_count: case.requests + case.prefill_tokens,
        request_count: case.requests + u32::from(case.prefill_tokens > 0),
        prefill_chunk_pairs: (case.prefill_tokens > 0).then_some((case.prefill_prefix, case.prefill_tokens)).into_iter().collect(),
        decode_requests: vec![DecodeRequest::single(case.context_length); case.requests as usize],
        replays_full_graph: case.prefill_tokens == 0, ..Default::default()
    }.with_graph_padding(capture_sizes);
    if batch.token_count == 0 || batch.prefill_chunk_pairs.iter().any(|&(_, tokens)| tokens == 1) {
        return Err("the batch is empty, or the prefill chunk has 1 token (that runs as a decode; use requests)".to_string());
    }
    if batch.padded_token_count != batch.token_count {
        return Err(format!("{} tokens would be padded to {} by the CUDA graph; use a capture size, or more than the largest one", batch.token_count, batch.padded_token_count));
    }
    Ok(batch)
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
    use crate::unison::op::{self, GemmOutput};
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::routing::RoutingDistribution;

    fn layer_ir(layer: u32, requests: u32) -> Value {
        range_ir(layer, 1, requests, 0)
    }

    /// IR of consecutive GLM-5.3-Flash TP1 layers with decode requests and a prefill chunk (uniform routing, no profile.db).
    fn range_ir(layer: u32, layer_count: u32, requests: u32, prefill_tokens: u32) -> Value {
        rank_ir(1, 0, layer, layer_count, requests, prefill_tokens, &[])
    }

    fn case(tp_size: u16, rank: u32, layer: u32, layer_count: u32, requests: u32, prefill_tokens: u32) -> ExportCase {
        ExportCase {
            model: ExportModel::Glm53FlashTp, tp_size, rank, mla_layout_copies: true, kda_qkv_copies: false, router_gate_once: false, moe_input_copy: true, short_prefill_attention: ShortPrefillAttention::SparseSelected,
            prefill_query_sharding: PrefillQuerySharding::ByHeads, shard_q_min_tokens: 1024, call_backends: Vec::new(), layer, layer_count,
            requests, context_length: 4096, prefill_tokens, prefill_prefix: 0, token_corpus_file: String::new(), gpu_name: "NVIDIA B200".into(), output: PathBuf::new(),
            listing: None, moe_tile_tokens: None,
        }
    }

    fn rank_ir(tp_size: u16, rank: u32, layer: u32, layer_count: u32, requests: u32, prefill_tokens: u32, call_backends: &[(&str, &'static str)]) -> Value {
        case_ir(case(tp_size, rank, layer, layer_count, requests, prefill_tokens), call_backends)
    }

    fn case_ir(case: ExportCase, call_backends: &[(&str, &'static str)]) -> Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash.json");
        let model = Glm53FlashModelCfg::from_json(&path).unwrap();
        let constants = ConfigConstants::from_json(&path).unwrap();
        let parallel = Glm53FlashVllmParallel {
            tp_size: case.tp_size, enable_expert_parallel: case.tp_size > 1, max_model_len: 65536, gpu_name: "NVIDIA B200".into(), cudagraph_capture_sizes: capture_sizes(),
            kernel_path: case.kernel_path(),
        };
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
        let (recording, compiled) = glm53_flash_tp::build_layer_range(&model, &parallel, &demand, &constants, case.kernel_paths(), case.layer..case.layer + case.layer_count, call_backends,
            &PerfApiBridge::structure_only()).unwrap();
        let batch = case.with_query_shard(iteration_batch(&case, &capture_sizes()).unwrap(), &model);
        let predict = |batch: &IterationBatch| MixedDurations::placeholder_only(&compiled, batch, |_| 1.0);
        let mut ir = export(&recording, glm53_flash_tp::LAYER_RANGE_PROGRAM, &compiled, &batch, predict, case.rank).unwrap();
        ir["query_sharding"] = case.query_sharding(&batch, &model);
        ir
    }

    fn executed_calls(ir: &Value) -> Vec<&str> {
        ir["calls"].as_array().unwrap().iter().filter(|call| call["executed"] == true).map(|call| call["name"].as_str().unwrap()).collect()
    }

    fn tensor(ir: &Value, id: &Value) -> Value {
        ir["tensors"].as_array().unwrap().iter().find(|tensor| tensor["id"] == *id).unwrap().clone()
    }

    fn find(ir: &Value, name: &str) -> Value {
        ir["calls"].as_array().unwrap().iter().find(|call| call["name"] == name && call["executed"] == true).unwrap_or_else(|| panic!("{name} did not run")).clone()
    }

    /// An operand's (kind, dtype, dtype in the checkpoint, shape).
    fn operand(ir: &Value, call: &Value, side: &str, name: &str) -> Value {
        let operand = call[side].as_array().unwrap().iter().find(|operand| operand["name"] == name).unwrap_or_else(|| panic!("{} has no operand {name}", call["name"]));
        let info = tensor(ir, &operand["tensor"]);
        json!([info["kind"], info["dtype"], info["checkpoint_dtype"], info["shape"]])
    }

    fn parameter(dtype: &str, checkpoint: Option<&str>, shape: &[u32]) -> Value {
        json!(["parameter", dtype, checkpoint, shape])
    }

    /// Above 256 rows the shared expert and routed experts run in series: every kernel once, no all-reduce, no async stream.
    #[test]
    fn serial_decode_layer_lists_every_launch_in_order() {
        let ir = layer_ir(4, 512);
        assert_eq!(executed_calls(&ir), [
            "attn_mhc_post_pre", "kda.in_proj", "kda.f_b_proj", "kda.g_b_proj", "kda.short_conv", "kda.recurrent_decode", "kda.gated_norm", "kda.o_proj",
            "ffn_mhc_post_pre", "moe.router.gate", "moe.shared_expert.gate_up_input_quant", "moe.shared_expert.gate_up", "moe.shared_expert.act_and_mul", "moe.shared_expert.down_input_quant",
            "moe.shared_expert.down", "moe.router.gate_recompute", "moe.routed_rank0.input_quant", "moe.routed_scale_transpose", "moe.routed_rank0.fused_moe", "moe.ranks", "moe.combine_glue",
        ]);
        assert!(ir["calls"].as_array().unwrap().iter().filter(|call| call["executed"] == true).all(|call| call["stream"] == DEFAULT_STREAM));
        // Except for the marks that leave a rank region, every call that runs has exactly one running slot, whose num_tokens is the
        // batch.
        for call in ir["calls"].as_array().unwrap().iter().filter(|call| call["executed"] == true && call["rank_choice"].is_null()) {
            let executed = call["slots"].as_array().unwrap().iter().filter(|slot| ir["slots"][slot.as_u64().unwrap() as usize]["executed"] == true).count();
            assert_eq!(executed, 1, "{}", call["name"]);
        }
    }

    /// Part offsets add up in define_parts order; a select resolves to the branch that ran.
    #[test]
    fn views_resolve_to_offsets_and_the_executed_branch() {
        let ir = layer_ir(4, 512);
        let call = |name: &str| ir["calls"].as_array().unwrap().iter().find(|call| call["name"] == name && call["executed"] == true).unwrap().clone();
        let recurrent = call("kda.recurrent_decode");
        let offsets: Vec<(String, Value)> = recurrent["reads"].as_array().unwrap().iter()
            .map(|read| (read["name"].as_str().unwrap().to_string(), tensor(&ir, &read["tensor"])["view"]["offset"].clone())).collect();
        let offset = |name: &str| offsets.iter().find(|(operand, _)| operand == name).unwrap().1.clone();
        assert_eq!((offset("query"), offset("key"), offset("value"), offset("beta")), (json!(0), json!(8192), json!(16384), json!(24576)));
        let attended = tensor(&ir, &call("kda.gated_norm")["reads"][0]["tensor"]);
        assert_eq!(attended["view"]["base"], recurrent["writes"][0]["tensor"]);
    }

    /// A running slot has the full arguments of its launch: on a grid point exactly the row the prediction read, with the expert
    /// distribution for a fused MoE.
    #[test]
    fn executed_slots_carry_the_launch_arguments() {
        let ir = layer_ir(4, 512);
        let slot = |kind: &str| ir["slots"].as_array().unwrap().iter().find(|slot| slot["kind"] == kind && slot["executed"] == true).unwrap().clone();
        let moe = slot("nvfp4_fused_moe");
        assert_eq!(moe["launches"][0]["args"]["num_tokens"], 512);
        assert_eq!(moe["prediction"]["exact_row"], true);
        let histogram = moe["launches"][0]["args"]["per_expert_batches"].as_array().unwrap();
        assert_eq!(histogram.iter().map(|count| count.as_u64().unwrap()).sum::<u64>(), 512 * 8);
        let conv = slot("gdn_causal_conv_decode");
        assert_eq!((conv["launches"][0]["args"]["batch_size"].clone(), conv["prediction"]["extrapolated"].clone()), (json!(512), json!(true)));
    }

    /// Neighboring grid points are found by value even if the axis is not ascending (the corpus's small token counts come last).
    #[test]
    fn rows_read_does_not_assume_an_ascending_axis() {
        let entry = inventory::iter::<KernelQueryEntry>.into_iter().find(|entry| entry.kind == "nvfp4_fused_moe").unwrap();
        let ir = layer_ir(4, 512);
        let slot = ir["slots"].as_array().unwrap().iter().find(|slot| slot["kind"] == "nvfp4_fused_moe").unwrap();
        let mut config = slot["kernel_config"].clone();
        config["extra_token_points"] = json!([2, 3]);
        let rows = (entry.rows)(config, None, &[json!({ "num_tokens": 512 }), json!({ "num_tokens": 300 }), json!({ "num_tokens": 100000 })]).unwrap();
        let read = |index: usize| -> Vec<f64> {
            rows["inputs"][index]["rows"].as_array().unwrap().iter().map(|row| rows["rows"][row.as_u64().unwrap() as usize]["coords"][0].as_f64().unwrap()).collect()
        };
        assert_eq!((read(0), read(1), read(2)), (vec![512.0], vec![256.0, 384.0], vec![65536.0]));
        assert_eq!(rows["inputs"][2]["extrapolated"], true);
        assert_eq!(rows["inputs"][0]["extrapolated"], false);
    }

    /// Up to 256 rows it takes the async branch: the shared expert on its own stream, and one wait.
    #[test]
    fn small_batch_exports_the_async_branch() {
        let ir = layer_ir(4, 128);
        let executed: Vec<Value> = ir["calls"].as_array().unwrap().iter().filter(|call| call["executed"] == true).cloned().collect();
        assert_eq!(executed.iter().filter(|call| call["stream"] == "shared_experts").count(), 5);
        assert_eq!(executed.iter().filter(|call| call["kind"] == "wait").count(), 1);
    }

    /// Slots that run: (slot name without the "layers." prefix, launches × repeat).
    fn executed_slots(ir: &Value) -> Vec<(String, usize)> {
        ir["slots"].as_array().unwrap().iter().filter(|slot| slot["executed"] == true)
            .map(|slot| (slot["name"].as_str().unwrap().trim_start_matches("layers.").to_string(), slot["launches"].as_array().unwrap().len() * slot["repeat"].as_u64().unwrap() as usize))
            .collect()
    }

    fn launches_of(ir: &Value, slot: &str) -> Option<usize> {
        executed_slots(ir).iter().find(|(name, _)| name == slot).map(|&(_, launches)| launches)
    }

    /// DSA layer: pure decode has only decode slots, prefill only prefill ones; sparse attention on a mixed batch launches only the
    /// prefill slot, whose rows include the decode rows.
    #[test]
    fn dsa_layer_lists_only_the_launched_slots() {
        let (decode, prefill, mixed) = (range_ir(3, 1, 512, 0), range_ir(3, 1, 0, 4096), range_ir(3, 1, 64, 4096));
        let decode_only = ["dsa.indexer.kpool_decode_update", "dsa.indexer.mqa_logits_decode", "dsa.indexer.topk_decode", "dsa.indexer.expand_pools", "dsa.glue.topk_buffer_copy"];
        let prefill_only = ["dsa.indexer.kpool_prefill_write", "dsa.indexer.mqa_logits_prefill", "dsa.indexer.topk_prefill", "dsa.indexer.prefill_expand_pools", "dsa.prefill_glue.row_arange", "dsa.sparse_mla.prefill"];
        for slot in decode_only {
            assert_eq!((launches_of(&decode, slot), launches_of(&prefill, slot), launches_of(&mixed, slot)), (Some(1), None, Some(1)), "{slot}");
        }
        for slot in prefill_only {
            assert!(launches_of(&decode, slot).is_none() && launches_of(&prefill, slot).is_some() && launches_of(&mixed, slot).is_some(), "{slot}");
        }
        assert_eq!((launches_of(&decode, "dsa.sparse_mla.decode"), launches_of(&mixed, "dsa.sparse_mla.decode")), (Some(1), None));
        assert_eq!((launches_of(&decode, "dsa.glue.positions_to_int32"), launches_of(&prefill, "dsa.indexer.prefill_gather")), (Some(2), Some(2)));
        // The rows of all sparse attention launches add up to the batch.
        let attention = mixed["slots"].as_array().unwrap().iter().find(|slot| slot["name"] == "layers.dsa.sparse_mla.prefill").unwrap();
        let rows: u64 = attention["launches"].as_array().unwrap().iter().map(|launch| launch["args"]["num_queries"].as_u64().unwrap()).sum();
        assert_eq!(rows, 4096 + 64);
    }

    /// Consecutive layers: each reads the residual stream and output the previous one wrote; ports are only at the two ends.
    #[test]
    fn layer_range_passes_activations_between_layers() {
        let ir = range_ir(3, 3, 512, 0);
        let calls = ir["calls"].as_array().unwrap();
        let first_of = |layer: u64| calls.iter().find(|call| call["layer"] == layer && call["name"] == "attn_mhc_post_pre").unwrap();
        let last_output = |layer: u64| calls.iter().filter(|call| call["layer"] == layer && call["name"] == "moe.combine_glue" && call["executed"] == true).next_back().unwrap()["writes"][0]["tensor"].clone();
        for layer in 4..6 {
            assert_eq!(first_of(layer)["reads"][0]["tensor"], last_output(layer - 1), "layer {layer}");
            let mix = |call: &Value, side: &str, name: &str| call[side].as_array().unwrap().iter().find(|operand| operand["name"] == name).unwrap()["tensor"].clone();
            let previous = calls.iter().find(|call| call["layer"] == layer - 1 && call["name"] == "ffn_mhc_post_pre").unwrap();
            for name in ["post_mix", "comb_mix"] {
                assert_eq!(mix(first_of(layer), "reads", name), mix(previous, "writes", &format!("next_{name}")), "{name}, layer {layer}");
            }
        }
        let ports: Vec<&str> = ir["tensors"].as_array().unwrap().iter().filter(|tensor| tensor["kind"] == "input_port").map(|tensor| tensor["name"].as_str().unwrap()).collect();
        assert_eq!(ports, ["residual_stream", "previous_output", "post_mix", "comb_mix"]);
    }

    /// A sigmoid runs before Triton's chunk kernel; FlashKDA does its own, and the beta it reads is that part of the in_proj output.
    #[test]
    fn approximations_reach_the_exported_calls() {
        let ir = layer_ir(3, 512);
        let kind = |name: &str| find(&ir, name)["approximations"].as_array().unwrap().iter()
            .inspect(|mark| assert!(!mark["reason"].as_str().unwrap().is_empty()))
            .map(|mark| mark["kind"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(kind("moe.shared_expert.act_and_mul"), ["price_only"]);
        assert_eq!(kind("dsa.q_concat"), ["undefined"]);
        assert!(kind("dsa.o_proj").is_empty());
    }

    #[test]
    fn chunk_kernel_reads_beta_logits_when_it_applies_the_sigmoid() {
        for (backends, runs_sigmoid) in [(&[][..], true), (&[("kda.chunk_prefill", "flashkda")][..], false)] {
            let ir = rank_ir(1, 0, 4, 1, 0, 4096, backends);
            assert_eq!(executed_calls(&ir).contains(&"kda.prefill_glue"), runs_sigmoid);
            let chunk = ir["calls"].as_array().unwrap().iter().find(|call| call["name"] == "kda.chunk_prefill").unwrap();
            let beta = chunk["reads"].as_array().unwrap().iter().find(|read| read["name"] == "beta").unwrap()["tensor"].clone();
            let view = &tensor(&ir, &beta)["view"];
            if runs_sigmoid {
                assert!(view.is_null());
            } else {
                assert_eq!((&view["kind"], &tensor(&ir, &view["base"])["view"]["part"]), (&json!("alias"), &json!("beta")));
            }
        }
    }

    /// The deployment option `kda_qkv_copies` decides whether FlashKDA looks up rows with or without copies; Triton rows do not have this
    /// key.
    #[test]
    fn flashkda_rows_follow_the_copy_option() {
        for (backend, kda_qkv_copies, strided) in [("flashkda", false, json!(true)), ("flashkda", true, Value::Null), ("vllm_triton", false, Value::Null)] {
            let ir = case_ir(ExportCase { kda_qkv_copies, ..case(1, 0, 4, 1, 0, 4096) }, &[("kda.chunk_prefill", backend)]);
            let slot = ir["slots"].as_array().unwrap().iter().find(|slot| slot["kind"] == "kda_chunk_prefill").unwrap();
            assert_eq!(slot["launches"][0]["args"]["strided_qkv"], strided, "{backend} kda_qkv_copies={kda_qkv_copies}");
        }
    }

    /// TP4: each rank has only its own routed experts, and the combine outside the region reads this rank's output; an all-reduce ends
    /// the sublayer; all other calls are the same on every rank.
    #[test]
    fn each_rank_keeps_its_own_experts() {
        let irs: Vec<Value> = (0..4).map(|rank| rank_ir(4, rank, 3, 2, 512, 0, &[])).collect();
        for (rank, ir) in irs.iter().enumerate() {
            let calls = executed_calls(ir);
            assert!(calls.iter().filter(|name| name.contains("routed_rank")).all(|name| name.starts_with(&format!("moe.routed_rank{rank}."))), "{calls:?}");
            assert_eq!(calls.iter().filter(|name| name.ends_with("all_reduce")).count(), 4);
            assert_eq!(calls.len(), executed_calls(&irs[0]).len());
            let executed = |name: &str| ir["calls"].as_array().unwrap().iter().find(|call| call["name"] == name && call["executed"] == true).unwrap().clone();
            let mut routed = executed("moe.combine_glue")["reads"][1]["tensor"].clone();
            while let Some(base) = tensor(ir, &routed)["view"].get("base") {
                routed = base.clone();
            }
            assert_eq!(routed, executed(&format!("moe.routed_rank{rank}.fused_moe"))["writes"][0]["tensor"]);
        }
    }

    /// The IR of layer 4 (KDA + MoE) states every weight and constant without the engine source. Expected values are written by hand from
    /// the source of 5629b2614, `glm53_flash.json` and the checkpoint.
    #[test]
    fn layer_ir_states_every_weight_and_constant() {
        let decode = layer_ir(4, 512);
        // mHC: fn / scale / base, norm weights, the mixing coefficients across the boundary; constants.
        for name in ["attn_mhc_post_pre", "ffn_mhc_post_pre"] {
            let call = find(&decode, name);
            assert_eq!(operand(&decode, &call, "reads", "fn"), parameter("fp32", Some("bf16"), &[24, 16384]), "{name}");
            assert_eq!(operand(&decode, &call, "reads", "scale"), parameter("fp32", None, &[3]), "{name}");
            assert_eq!(operand(&decode, &call, "reads", "base"), parameter("fp32", None, &[24]), "{name}");
            assert_eq!(operand(&decode, &call, "reads", "norm"), parameter("bf16", None, &[4096]), "{name}");
            for (side, prefix) in [("reads", ""), ("writes", "next_")] {
                let mix = |local: &str| operand(&decode, &call, side, &format!("{prefix}{local}"));
                assert_eq!((&mix("post_mix")[1], &mix("post_mix")[3]), (&json!("fp32"), &json!([512, 4, 1])), "{name} {side}");
                assert_eq!((&mix("comb_mix")[1], &mix("comb_mix")[3]), (&json!("fp32"), &json!([512, 4, 4])), "{name} {side}");
            }
            assert_eq!(call["math"], json!({
                "op": "mhc", "mixing_norm_eps": 1e-5, "pre_eps": 1e-6, "sinkhorn_eps": 1e-6, "sinkhorn_iterations": 20, "post_multiplier": 2.0, "output_norm_eps": 1e-5,
            }), "{name}");
        }

        // Short convolution: weights (fp32 in the engine, bf16 in the checkpoint), activation, decode writes in place. KDA prefill also
        // has the forget gate parameters.
        let prefill = range_ir(4, 1, 0, 4096);
        for (ir, core) in [(&decode, "kda.recurrent_decode"), (&prefill, "kda.chunk_prefill")] {
            let conv = find(ir, "kda.short_conv");
            assert_eq!(operand(ir, &conv, "reads", "weight"), parameter("fp32", Some("bf16"), &[24576, 4]));
            assert_eq!(conv["math"], json!({ "op": "short_conv", "activation": "silu", "new_request_state": 0.0, "decode_writes_input": true }));
            let core = find(ir, core);
            assert_eq!(operand(ir, &core, "reads", "a_log"), parameter("fp32", None, &[64]));
            assert_eq!(operand(ir, &core, "reads", "dt_bias"), parameter("fp32", None, &[8192]));
            assert_eq!(core["math"], json!({ "op": "kda", "gate_lower_bound": -5.0 }));
        }
        let ops = "vllm.model_executor.layers.mamba.ops";
        assert_eq!(find(&prefill, "kda.state_gather")["math"],
            json!({ "op": "gather_request_state", "new_request_state": 0.0, "kernel": format!("{ops}.gather_initial_states.gather_initial_states") }));
        assert_eq!(find(&prefill, "kda.state_scatter")["math"], json!({ "op": "scatter_request_state", "kernel": format!("{ops}.scatter_states.scatter_states") }));
        assert_eq!(prefill["batch"]["row_order"], json!(["decode", "prefill"]));
        let gated_norm = find(&decode, "kda.gated_norm");
        assert_eq!(operand(&decode, &gated_norm, "reads", "weight"), parameter("bf16", None, &[128]));
        assert_eq!(gated_norm["math"], json!({ "op": "sigmoid_gated_rms_norm", "eps": 1e-5 }));

        // Quantizing by block: 3f667d7eb writes the fused MoE scales by row, then transposes them to [groups, rows].
        for (name, layout) in [("moe.shared_expert.gate_up_input_quant", "packed_ue8m0"), ("moe.shared_expert.down_input_quant", "packed_ue8m0"), ("moe.routed_rank0.input_quant", "rows_by_groups")] {
            assert_eq!(find(&decode, name)["math"], json!({ "op": "block_fp8_quant", "group_size": 128, "absmax_floor": 1e-10, "fp8_max": 448.0, "scale_layout": layout }), "{name}");
        }

        // MoE: the gate's small-batch branch, the routing bias and rule, both SwiGLU clamps.
        let gate = find(&decode, "moe.router.gate");
        assert_eq!(gate["math"], json!({ "op": "router_gate", "low_latency_max_rows": 16, "low_latency_kernel": "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16.ll_bf16_gemm" }));
        let experts = find(&decode, "moe.routed_rank0.fused_moe");
        assert_eq!(operand(&decode, &experts, "reads", "score_bias"), parameter("fp32", None, &[288]));
        assert_eq!(experts["math"], json!({
            "op": "fused_moe", "top_k": 8, "n_group": 1, "topk_group": 1, "routed_scaling_factor": 2.5,
            "scoring": "sigmoid", "normalize_selected": true, "bias_only_selects": true, "swiglu_limit": 10.0,
        }));
        assert_eq!(find(&decode, "moe.shared_expert.act_and_mul")["math"], json!({ "op": "clamped_swiglu", "limit": 10.0 }));
        assert_eq!(find(&decode, "moe.combine_glue")["math"], json!({ "op": "add" }));
    }

    /// The same for layer 3 (DSA): the indexer's state, the 5 kpool ops and the constants. Expected values are written by hand from
    /// `glm5next/common/attention.py` and `ops/kpool_compress.py` of 5629b2614 and the checkpoint.
    #[test]
    fn dsa_layer_ir_states_every_weight_state_and_constant() {
        let state = |dtype: &str, shape: &[u32]| json!(["request_state", dtype, null, shape]);
        let (decode, prefill) = (layer_ir(3, 512), range_ir(3, 1, 0, 4096));

        // Weights: the four FP8 projections, the others bf16; the engine converts head_weights, k_norm and the position bias to fp32.
        for (name, local, expected) in [
            ("dsa.fused_qkv_a", "weight", parameter("bf16", Some("fp8_e4m3"), &[2048, 4096])),
            ("dsa.q_kv_a_norm", "q_norm", parameter("bf16", None, &[1536])),
            ("dsa.q_kv_a_norm", "kv_norm", parameter("bf16", None, &[512])),
            ("dsa.q_b_proj", "weight", parameter("bf16", Some("fp8_e4m3"), &[16384, 1536])),
            ("dsa.indexer.wq_b", "weight", parameter("bf16", None, &[4096, 1536])),
            ("dsa.indexer.wk_weights", "weight", parameter("bf16", None, &[160, 4096])),
            ("dsa.indexer.head_weights", "weight", parameter("fp32", Some("bf16"), &[32, 4096])),
            ("dsa.indexer.k_norm", "weight", parameter("fp32", Some("bf16"), &[128])),
            ("dsa.indexer.k_norm", "bias", parameter("fp32", Some("bf16"), &[128])),
            ("dsa.indexer.kpool_gate_score", "weight", parameter("bf16", None, &[128, 4096])),
            ("dsa.indexer.kpool_decode_update", "position_bias", parameter("fp32", Some("bf16"), &[4, 128])),
            ("dsa.q_absorb", "weight", parameter("bf16", None, &[64, 512, 256])),
            ("dsa.v_up", "weight", parameter("bf16", None, &[64, 256, 512])),
            ("dsa.o_proj", "weight", parameter("bf16", Some("fp8_e4m3"), &[4096, 16384])),
        ] {
            assert_eq!(operand(&decode, &find(&decode, name), "reads", local), expected, "{name}.{local}");
        }

        // Request state: who reads it and who writes it in place.
        let pool_cache = |requests| state("fp8_e4m3", &[requests, 16384, 132]);
        let tail_cache = |requests| state("bf16", &[requests, 2, 4, 128]);
        for (ir, name, local, expected, written) in [
            (&decode, "dsa.indexer.kpool_decode_update", "pool_cache", pool_cache(512), true),
            (&decode, "dsa.indexer.kpool_decode_update", "tail_cache", tail_cache(512), true),
            (&decode, "dsa.indexer.mqa_logits_decode", "pool_cache", pool_cache(512), false),
            (&decode, "dsa.sparse_mla.mla_cache_append", "cache", state("fp8_e4m3", &[512, 65536, 512]), true),
            (&decode, "dsa.sparse_mla", "cache", state("fp8_e4m3", &[512, 65536, 512]), false),
            (&prefill, "dsa.indexer.kpool_prefill_write", "pool_cache", pool_cache(1), true),
            (&prefill, "dsa.indexer.kpool_tail_seed", "tail_cache", tail_cache(1), true),
            (&prefill, "dsa.prefill_glue.pool_key_gather", "pool_cache", pool_cache(1), false),
        ] {
            let call = find(ir, name);
            assert_eq!(operand(ir, &call, "reads", local), expected, "{name}.{local}");
            assert_eq!(call["writes"].as_array().unwrap().iter().any(|write| write["name"] == local), written, "{name}.{local}");
        }

        // Constants.
        let update = json!({ "op": "update_pools", "tokens_per_pool": 4, "pools_per_page": 64, "absmax_floor": 1e-4, "fp8_max": 448.0 });
        let mut write = update.clone();
        write["op"] = json!("write_pools");
        for (ir, name, expected) in [
            (&decode, "dsa.q_kv_a_norm", json!({ "op": "rms_norm", "eps": 1e-5 })),
            (&decode, "dsa.indexer.k_norm", json!({ "op": "layer_norm", "eps": 1e-6, "reduction": "persistent" })),
            (&decode, "dsa.indexer.q_fwht_quant", json!({ "op": "hadamard_fp8_quant", "absmax_floor": 1e-4, "fp8_max": 448.0, "weight_scale": null })),
            (&decode, "dsa.indexer.kpool_decode_update", update),
            (&decode, "dsa.indexer.mqa_logits_decode", json!({ "op": "pool_logits", "tokens_per_pool": 4 })),
            (&decode, "dsa.indexer.topk_decode", json!({ "op": "select_pools", "count": 512 })),
            (&decode, "dsa.indexer.expand_pools", json!({ "op": "expand_pools", "tokens_per_pool": 4, "rows": "decode" })),
            (&prefill, "dsa.indexer.prefill_expand_pools", json!({ "op": "expand_pools", "tokens_per_pool": 4, "rows": "prefill" })),
            (&decode, "dsa.sparse_mla.mla_cache_append", json!({ "op": "write_latent_cache", "cache_scale": 1.0 })),
            (&decode, "dsa.q_fp8_quant", json!({ "op": "static_fp8_quant", "scale": 1.0 })),
            (&decode, "dsa.sparse_mla", json!({ "op": "sparse_mla", "softmax_scale": 0.0625, "cache_scale": 1.0, "rows": "all" })),
            (&prefill, "dsa.indexer.prefill_gather", json!({ "op": "gather_pools", "tokens_per_pool": 4 })),
            (&prefill, "dsa.indexer.kpool_prefill_write", write),
            (&prefill, "dsa.indexer.kpool_tail_seed", json!({ "op": "seed_pool_tail", "tokens_per_pool": 4 })),
            (&prefill, "dsa.indexer", json!({ "op": "score_and_select_pools", "tokens_per_pool": 4, "count": 512 })),
        ] {
            assert_eq!(find(ir, name)["math"], expected, "{name}");
        }
        // head_dim^-0.5 · n_head^-0.5 = 1/64.
        let weight_scale = find(&decode, "dsa.indexer.weight_scale")["math"].clone();
        assert_eq!(weight_scale["op"], "indexer_weight_scale");
        assert!((weight_scale["scale"].as_f64().unwrap() - 1.0 / 64.0).abs() < 1e-12);
    }

    /// Order in a mixed batch: prefill rows select pools before decode rows; the latent KV enters the cache before q is absorbed.
    #[test]
    fn dsa_calls_follow_the_engine_order() {
        let mixed = range_ir(3, 1, 64, 4096);
        let calls = executed_calls(&mixed);
        let position = |name: &str| calls.iter().position(|call| *call == name).unwrap_or_else(|| panic!("{name} did not run"));
        let order = ["dsa.indexer.kpool_prefill_write", "dsa.glue.topk_buffer_fill", "dsa.indexer", "dsa.indexer.prefill_expand_pools", "dsa.prefill_glue.topk_buffer_copy",
            "dsa.indexer.kpool_decode_update", "dsa.indexer.topk_decode", "dsa.indexer.expand_pools", "dsa.glue.topk_buffer_copy",
            "dsa.sparse_mla.mla_cache_append", "dsa.q_absorb", "dsa.q_fp8_quant", "dsa.sparse_mla", "dsa.v_up", "dsa.o_proj"];
        assert!(order.windows(2).all(|pair| position(pair[0]) < position(pair[1])), "{calls:?}");
    }

    /// Layer 3 on TP4 with prefill queries split by token.
    fn sharded_ir(rank: u32, requests: u32, prefill_prefix: u32, prefill_tokens: u32) -> Value {
        case_ir(ExportCase { prefill_query_sharding: PrefillQuerySharding::ByTokens, mla_layout_copies: false, prefill_prefix, ..case(4, rank, 3, 1, requests, prefill_tokens) }, &[])
    }

    /// Splitting prefill queries by token: the IR has the rows and heads before and after the exchange, the rows taken each time, and
    /// where the decode rows are.
    #[test]
    fn sharded_prefill_scores_and_attends_to_this_ranks_rows() {
        let ir = sharded_ir(0, 64, 2048, 1984);
        let calls = executed_calls(&ir);
        let from = calls.iter().position(|name| *name == "dsa.shard_q.row_ids_to_int64").unwrap();
        // The engine's launch order (full_shardq of 33300, mixed batch).
        assert_eq!(calls[from..].iter().copied().take_while(|name| *name != "dsa.v_up").collect::<Vec<_>>(), [
            "dsa.shard_q.row_ids_to_int64", "dsa.shard_q.query_rows", "dsa.shard_q.weight_rows", "dsa.shard_q.position_rows", "dsa.prefill_glue.pool_key_gather",
            "dsa.prefill_glue.row_pool_counts", "dsa.prefill_glue.row_starts", "dsa.indexer", "dsa.prefill_glue.pool_ids_to_int64", "dsa.prefill_glue.positions_to_int32",
            "dsa.prefill_glue.seq_lens_plus_one", "dsa.indexer.prefill_expand_pools", "dsa.prefill_glue.topk_buffer_copy", "dsa.glue.positions_to_int32",
            "dsa.indexer.kpool_decode_update", "dsa.indexer.mqa_logits_decode", "dsa.indexer.topk_decode", "dsa.glue.pool_ids_to_int64", "dsa.glue.seq_lens_plus_one",
            "dsa.indexer.expand_pools", "dsa.glue.topk_buffer_copy", "dsa.sparse_mla.mla_cache_append", "dsa.q_absorb", "dsa.q_fp8_quant", "dsa.shard_q.shard_q",
            "dsa.shard_q.decode_sparse_mla", "dsa.shard_q.prefill_sparse_mla", "dsa.shard_q.unshard_out", "dsa.shard_q.decode_output_copy",
        ]);
        let tensor = |name: &str| ir["tensors"].as_array().unwrap().iter().find(|tensor| tensor["name"].as_str().unwrap().ends_with(name)).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!(tensor("dsa.shard_q.query_rows.output")["shape"], json!([64 + 496, 32 * 128]));
        assert_eq!(tensor("dsa.shard_q.shard_q.output")["shape"], json!([496, 64 * 512]));
        assert_eq!(tensor("dsa.shard_q.unshard_out.output")["shape"], json!([2048, 16 * 512]));
        let indices = tensor("dsa.shard_q.prefill_token_indices");
        assert_eq!((&indices["shape"], &indices["view"]["first_row"]), (&json!([496, 2176]), &json!(64)));
        let args = |slot: &str| ir["slots"].as_array().unwrap().iter().find(|entry| entry["name"].as_str().unwrap().ends_with(slot) && entry["executed"] == true)
            .unwrap_or_else(|| panic!("no {slot}"))["launches"][0]["args"].clone();
        assert_eq!((args("shard_q.prefill_sparse_mla.prefill")["num_heads"].clone(), args("shard_q.prefill_sparse_mla.prefill")["num_queries"].clone()), (json!(64), json!(496)));
        assert_eq!((args("shard_q.decode_sparse_mla.decode")["num_heads"].clone(), args("shard_q.decode_sparse_mla.decode")["num_queries"].clone()), (json!(16), json!(64)));
        assert_eq!(args("dsa.indexer.topk_prefill")["num_queries"], 496);
        let exchange = ir["calls"].as_array().unwrap().iter().find(|call| call["name"] == "dsa.shard_q.shard_q").unwrap();
        assert_eq!(exchange["math"], json!({ "op": "query_shard_exchange", "direction": "heads_to_tokens", "rank_count": 4, "heads_per_rank": 16, "blocks_per_request": 8 }));
        assert!(exchange["note"].as_str().unwrap().contains("barrier"));
    }

    /// Iterations where the condition fails launch the same calls as ByHeads. If the scaled context does not exceed top-k, the rows of
    /// the share are still scored.
    #[test]
    fn sharding_only_changes_iterations_the_engine_shards() {
        let by_heads = |requests, prefill_prefix, prefill_tokens| case_ir(ExportCase { mla_layout_copies: false, prefill_prefix, ..case(4, 0, 3, 1, requests, prefill_tokens) }, &[]);
        for (requests, prefill_prefix, prefill_tokens) in [(64, 0, 0), (64, 4096, 960), (0, 0, 2048)] {
            let (sharded, plain) = (sharded_ir(0, requests, prefill_prefix, prefill_tokens), by_heads(requests, prefill_prefix, prefill_tokens));
            assert_eq!(executed_calls(&sharded), executed_calls(&plain), "{requests} {prefill_prefix} {prefill_tokens}");
        }
        let barely_long = sharded_ir(0, 0, 16, 2048);
        let barely_long = executed_calls(&barely_long);
        assert!(barely_long.contains(&"dsa.shard_q.shard_q") && barely_long.contains(&"dsa.indexer"), "{barely_long:?}");
        assert!(!barely_long.contains(&"dsa.shard_q.decode_sparse_mla"));
    }

    /// The IR has the engine conventions that the formulas do not show: both flags, the exchange buffers, what decode rows do, the
    /// reordered request ids.
    #[test]
    fn sharded_ir_states_the_engine_contract() {
        let ir = sharded_ir(0, 64, 2048, 1984);
        let sharding = &ir["query_sharding"];
        assert_eq!(sharding["applies"], true);
        assert_eq!(sharding["rule"], json!({ "max_decode_rows": 1, "min_prefill_tokens": 1024, "longest_context_above": 2048, "min_rows_per_rank": 1 }));
        // 1984 rows cut into 8 blocks of 248: rank 0 has the first and the last.
        let ranks = sharding["rows_by_rank"].as_array().unwrap();
        assert_eq!((ranks.len(), &ranks[0]), (4, &json!([{ "request": 0, "first_row": 0, "rows": 248 }, { "request": 0, "first_row": 1736, "rows": 248 }])));
        assert_eq!(sharding["engine_flags"].as_array().unwrap().iter().filter(|flag| flag["attribute"] == "use_shardq").count(), 2);
        let buffers = &sharding["exchange_buffers"]["buffers"];
        assert_eq!(buffers[0]["shape"], json!(["max(num_ubatches, 1)", "ceil(max_num_batched_tokens / 4) + 2 * max_num_seqs", 64, 512]));
        assert_eq!(buffers[1]["shape"], json!(["max(num_ubatches, 1)", "max_num_batched_tokens", 16, 512]));

        let note = |name: &str| find(&ir, name)["note"].as_str().unwrap().to_string();
        assert!(note("dsa.shard_q.shard_q").contains("token_ids") && note("dsa.shard_q.unshard_out").contains("decode_out"));
        assert!(note("dsa.shard_q.prefill_sparse_mla").contains("req_id_per_token"));
        let rows = |name: &str| find(&ir, name)["math"]["rows"].clone();
        assert_eq!((rows("dsa.shard_q.decode_sparse_mla"), rows("dsa.shard_q.prefill_sparse_mla")), (json!("decode"), json!("prefill_shard")));
        assert_eq!(range_ir(3, 1, 64, 4096)["query_sharding"], Value::Null, "by-heads");
    }

    #[test]
    fn the_token_threshold_is_a_deployment_option() {
        let ir = |shard_q_min_tokens| case_ir(ExportCase { prefill_query_sharding: PrefillQuerySharding::ByTokens, mla_layout_copies: false, shard_q_min_tokens, prefill_prefix: 4096,
            ..case(4, 0, 3, 1, 0, 960) }, &[]);
        let applies = |ir: &Value| (ir["query_sharding"]["applies"].clone(), executed_calls(ir).contains(&"dsa.shard_q.shard_q"));
        assert_eq!((applies(&ir(1024)), applies(&ir(960))), ((json!(false), false), (json!(true), true)));
        assert_eq!(ir(1024)["query_sharding"]["rows_by_rank"], Value::Null);
    }

    /// Dense attention for short contexts: prefill rows take it only if the batch's whole prefill is short enough. Continued requests
    /// attend to their prefix in one more launch, then merge; decode rows still use sparse MLA and write the same output.
    #[test]
    fn attend_all_takes_only_short_prefill_rows() {
        let ir = |requests: u32, prefill_tokens: u32, prefill_prefix: u32| {
            let short_prefill_attention = ShortPrefillAttention::AttendAll;
            case_ir(ExportCase { short_prefill_attention, prefill_prefix, ..case(1, 0, 3, 1, requests, prefill_tokens) }, &[])
        };
        let dense = |ir: &Value| executed_calls(ir).into_iter().filter_map(|call| call.strip_prefix("dsa.short_prefill.").map(str::to_string)).collect::<Vec<_>>();
        let sparse_launches = |ir: &Value| (launches_of(ir, "dsa.sparse_mla.prefill"), launches_of(ir, "dsa.sparse_mla.decode"));
        // Context 4096, or only decode: the whole batch is sparse.
        for sparse in [ir(64, 4096, 0), ir(64, 1024, 2048), ir(64, 0, 0)] {
            assert!(dense(&sparse).is_empty());
        }
        let fresh = ir(0, 2048, 0);
        assert_eq!((dense(&fresh), sparse_launches(&fresh)), (vec!["kv_b_proj".into(), "attention".into(), "output_copy".into()], (None, None)));
        assert_eq!(fresh["segment_variants"][1], json!({ "segment": "dsa.short_prefill_attention", "layer": 3, "chosen": "AttendAll", "options": ["SparseSelected", "AttendAll"] }));

        let mixed = ir(64, 1024, 1024);
        assert_eq!(dense(&mixed), ["kv_b_proj", "new_tokens_attention", "prefix_gather", "prefix_kv_b_proj", "prefix_attention", "merge"]);
        assert_eq!(sparse_launches(&mixed), (None, Some(1)));
        // Decode rows first, then prefill rows.
        let first_row = |name: &str| mixed["tensors"].as_array().unwrap().iter().find(|tensor| tensor["name"] == format!("layers.3.{name}")).unwrap()["view"]["first_row"].clone();
        assert_eq!((first_row("dsa.short_prefill.decode_values"), first_row("dsa.short_prefill.prefill_values")), (json!(0), json!(64)));
        let args = |name: &str| mixed["slots"].as_array().unwrap().iter().find(|slot| slot["name"] == format!("layers.{name}")).unwrap()["input"].clone();
        assert_eq!(args("dsa.short_prefill.prefix_attention")["num_query_tokens"], 1024);
        assert_eq!(args("dsa.short_prefill.prefix_gather")["num_tokens"], 1024);
    }

    /// The deployment options drop the second gate and the scale transpose; both are there by default (see
    /// `serial_decode_layer_lists_every_launch_in_order`).
    #[test]
    fn moe_path_options_drop_their_launches() {
        let ir = case_ir(ExportCase { router_gate_once: true, moe_input_copy: false, ..case(1, 0, 4, 1, 512, 0) }, &[]);
        let calls = executed_calls(&ir);
        assert!(calls.contains(&"moe.router.gate") && !calls.contains(&"moe.router.gate_recompute") && !calls.contains(&"moe.routed_scale_transpose"), "{calls:?}");
        assert_eq!(find(&ir, "moe.routed_rank0.input_quant")["math"]["scale_layout"], "groups_by_rows");
    }

    /// Up to 256 rows the shared expert is on the aux stream: with one gate it starts before the gate, with two gates after it.
    #[test]
    fn overlapped_moe_launches_follow_the_gate_option() {
        let order = |router_gate_once: bool| {
            let ir = case_ir(ExportCase { router_gate_once, moe_input_copy: false, ..case(1, 0, 4, 1, 64, 0) }, &[]);
            executed_calls(&ir).into_iter().filter(|call| call.starts_with("moe.router") || *call == "moe.shared_expert.gate_up" || call.ends_with("input_quant") && call.contains("routed"))
                .map(str::to_string).collect::<Vec<_>>()
        };
        assert_eq!(order(true), ["moe.shared_expert.gate_up", "moe.router.gate", "moe.routed_rank0.input_quant"]);
        assert_eq!(order(false), ["moe.router.gate", "moe.shared_expert.gate_up", "moe.router.gate_recompute", "moe.routed_rank0.input_quant"]);
    }
}
