//! What `simulator unison-trace` runs: takes a case (model, deployment parameters, layer folding, output path), builds the model, looks
//! up durations in profile.db ([`trace::mixed_durations`]), schedules, writes the Chrome trace JSON ([`trace::chrome_trace`]) and returns
//! a summary.
//!
//! `glm53_flash::train::tests::export_train_step_traces` (an `#[ignore]` test) does the same with fixed parameters. Needs a real bridge
//! (Python perf_api reads profile.db): PYO3_PYTHON, LD_LIBRARY_PATH (libpython), PYTHONPATH=<worktree>.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Serialize;
use serde_json::{json, Value};

use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use crate::models::glm53_flash::{self, train::Glm53FlashTrainDeployment};
use language::compile::report;
use language::compile::trace::{self, DurationSource};

/// Training models with a timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceModel {
    /// GLM-5.3-Flash training (FSDP + CP + EP) on 64 × B200.
    Glm53FlashTrain,
    /// Dense Llama-3 TP training; not connected here yet.
    Llama3DenseTpTrain,
}

/// Layer folding for the compile ([`LayerFolding`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceLayerFolding {
    AdjacentIdentical,
    AllIdentical,
}

impl TraceLayerFolding {
    fn layer_folding(self) -> LayerFolding {
        match self {
            TraceLayerFolding::AdjacentIdentical => LayerFolding::AdjacentIdentical,
            TraceLayerFolding::AllIdentical => LayerFolding::AllIdentical,
        }
    }
}

/// A case: all parameters of one train_step timeline.
#[derive(Clone, Debug, clap::Args, Serialize)]
pub struct TraceCase {
    /// Model.
    #[arg(long, value_enum, default_value = "glm53-flash-train")]
    pub model: TraceModel,
    /// FSDP shards of the expert parameters (the expert grid expert_fsdp × ep must equal 64).
    #[arg(long)]
    pub expert_fsdp_size: u32,
    /// Expert parallel size (must divide the 288 experts).
    #[arg(long)]
    pub expert_parallel_size: u32,
    /// Length of one training sequence (the full sequence, before CP).
    #[arg(long)]
    pub sequence_length: u32,
    /// Micro-batches per step (gradient accumulation).
    #[arg(long, default_value_t = 1)]
    pub micro_batch_count: u32,
    /// Tokens per chunk (and rank) of the chunked cross entropy; Liger's default if not given.
    #[arg(long)]
    pub cross_entropy_chunk_tokens: Option<u32>,
    /// GPU whose p2p_inter curve prices communication across nodes; "NVIDIA H200" by default.
    #[arg(long)]
    pub cross_node_profile_gpu: Option<String>,
    /// Layer folding.
    #[arg(long, value_enum, default_value = "all-identical")]
    pub layer_folding: TraceLayerFolding,
    /// Where to write the trace JSON.
    #[arg(long)]
    #[serde(skip)]
    pub output: PathBuf,
}

/// Writes a case's timeline to `case.output` and returns the summary. Invalid parameters return an error (EP does not divide the experts,
/// the grid does not match the ranks).
///
/// Training only: the memory account takes its bytes from one batch and a region of `op::repeat` records only one set of weights, so
/// named sub-batches and draft layers of an inference program would come out wrong.
pub fn generate(case: &TraceCase) -> Result<Value, String> {
    match case.model {
        TraceModel::Glm53FlashTrain => generate_glm53_flash_train(case),
        TraceModel::Llama3DenseTpTrain => Err("llama3_dense_tp_train is not connected to unison-trace yet (only glm53_flash_train is supported)".to_string()),
    }
}

/// Whether the slot's launches are measured, whatever rule then prices them: the same split as the streams' `measured_ms`.
fn is_measured(source: DurationSource) -> bool {
    matches!(source, DurationSource::Measured | DurationSource::ByRule)
}

#[derive(Debug, PartialEq, Eq)]
struct SlotCounts {
    measured: usize,
    placeholder: usize,
    not_executed: usize,
}

impl SlotCounts {
    fn of(sources: &[DurationSource]) -> Self {
        let count = |keep: fn(DurationSource) -> bool| sources.iter().filter(|source| keep(**source)).count();
        SlotCounts {
            measured: count(is_measured),
            placeholder: count(|source| source == DurationSource::Placeholder),
            not_executed: count(|source| source == DurationSource::NotExecuted),
        }
    }
}

fn generate_glm53_flash_train(case: &TraceCase) -> Result<Value, String> {
    let model_config = glm53_flash::train::repository_model_cfg()?;
    let mut deployment = Glm53FlashTrainDeployment::b200_64_gpus(case.expert_fsdp_size, case.expert_parallel_size, case.sequence_length);
    deployment.micro_batch_count = case.micro_batch_count;
    deployment.cross_entropy_chunk_tokens = case.cross_entropy_chunk_tokens;
    if let Some(gpu) = &case.cross_node_profile_gpu {
        deployment.cross_node_profile_gpu = gpu.clone();
    }

    // Built with structure_only first (no profile.db), which rejects an invalid deployment; durations are then looked up per slot on the
    // real bridge.
    let structure_bridge = PerfApiBridge::structure_only();
    let model = glm53_flash::train::build("glm53_train".to_string(), &model_config, &deployment, case.layer_folding.layer_folding(), &structure_bridge)
        .map_err(|error| format!("invalid deployment: {error}"))?;
    let bridge = PerfApiBridge::new().map_err(|error| format!("the Python perf_api bridge does not start (check PYO3_PYTHON / LD_LIBRARY_PATH / PYTHONPATH): {error}"))?;
    let recording = model.recording();
    let compiled = model.train_step_program();
    let batch = model.micro_batch();
    let durations = trace::mixed_durations(compiled, &batch, &bridge, trace::placeholder_kind_time_ms);
    let title = format!(
        "GLM-5.3-Flash train_step, 64 × B200, EP{} × eFSDP{}, CP{}, sequence {}, {} micro-batches (one rank)",
        case.expert_parallel_size, case.expert_fsdp_size, deployment.context_parallel_size, case.sequence_length, case.micro_batch_count,
    );
    let (trace_json, schedule, summary) = trace::chrome_trace(recording, "train_step", compiled, &batch, &durations, &title)
        .map_err(|error| format!("cannot schedule: {error}"))?;
    trace::write_chrome_trace(&case.output, &trace_json).map_err(|error| format!("cannot write {}: {error}", case.output.display()))?;

    // Memory: the activation peak by time (without resident tensors); resident = parameters + gradient buffers + optimizer state.
    let program_index = recording.program_index("train_step");
    let activation_memory = report::scheduled_memory(recording, program_index, &batch, &schedule);
    let [parameter_bytes, gradient_bytes, optimizer_state_bytes] = report::resident_bytes(recording, &[program_index]);

    let SlotCounts { measured: measured_slot_count, placeholder: placeholder_slot_count, not_executed: not_executed_slot_count } = SlotCounts::of(&durations.sources);
    let mut measured_slots_by_kind: BTreeMap<String, usize> = BTreeMap::new();
    for (slot, source) in compiled.tree().slots.iter().zip(&durations.sources) {
        if is_measured(*source) {
            *measured_slots_by_kind.entry(slot.kind.clone()).or_insert(0) += 1;
        }
    }
    let busy_ms: f64 = summary.streams.iter().map(|stream| stream.busy_ms).sum();
    let measured_ms: f64 = summary.streams.iter().map(|stream| stream.measured_ms).sum();

    Ok(json!({
        "case": case,
        "title": title,
        "trace_path": case.output.display().to_string(),
        "trace_bytes": std::fs::metadata(&case.output).map(|metadata| metadata.len()).unwrap_or(0),
        "step_ms": summary.total_ms,
        "exposed_communication_ms": summary.exposed_wait_ms,
        "streams": summary.streams.iter().map(|stream| json!({
            "name": stream.name,
            "busy_ms": stream.busy_ms,
            "measured_ms": stream.measured_ms,
            "placeholder_ms": stream.placeholder_ms,
            "measured_fraction": stream.measured_ms / stream.busy_ms.max(1e-9),
        })).collect::<Vec<_>>(),
        "slot_count": durations.sources.len(),
        "measured_slot_count": measured_slot_count,
        "placeholder_slot_count": placeholder_slot_count,
        "not_executed_slot_count": not_executed_slot_count,
        // Share of measured slots among those that run in this iteration (measured + placeholder).
        "measured_slot_fraction": measured_slot_count as f64 / (measured_slot_count + placeholder_slot_count).max(1) as f64,
        // Share of measured time: measured ms / busy ms over all streams.
        "measured_time_fraction": measured_ms / busy_ms.max(1e-9),
        "measured_slots_by_kind": measured_slots_by_kind,
        "activation_peak_gib": report::gib(activation_memory.peak),
        "activation_peak_time_ms": activation_memory.peak_time_ms,
        "activation_peak_call": report::describe_call(recording, activation_memory.peak_call),
        "resident_gib": report::gib(parameter_bytes + gradient_bytes + optimizer_state_bytes),
        "resident_parameter_gib": report::gib(parameter_bytes),
        "resident_gradient_gib": report::gib(gradient_bytes),
        "resident_optimizer_state_gib": report::gib(optimizer_state_bytes),
        "placeholder_reasons": durations.placeholder_reasons.iter().map(|((kind, reason), slot_count)| json!({
            "kind": kind, "reason": reason, "slot_count": slot_count,
        })).collect::<Vec<_>>(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_priced_by_a_rule_counts_as_measured() {
        use DurationSource::{ByRule, Measured, NotExecuted, Placeholder};
        assert_eq!(
            SlotCounts::of(&[Measured, ByRule, Placeholder, NotExecuted, ByRule]),
            SlotCounts { measured: 3, placeholder: 1, not_executed: 1 }
        );
    }
}
