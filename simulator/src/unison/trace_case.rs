//! `simulator unison-trace` 的生成入口：一个 case（模型 + 部署参数 + 层折叠 + 输出路径）→ 建模型、按 profile.db 查混合时长
//! （[`trace::mixed_durations`]）、排时间、写 Chrome trace JSON（[`trace::chrome_trace`]），返回摘要 JSON。
//!
//! 和 `glm53_flash_train::tests::export_train_step_traces`（`#[ignore]` 测试）做的一样，只是参数由调用方给。需要真实 bridge
//! （Python perf_api 读 profile.db）：PYO3_PYTHON、LD_LIBRARY_PATH（libpython）、PYTHONPATH=<worktree>。

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Serialize;
use serde_json::{json, Value};

use crate::timing::PerfApiBridge;
use crate::unison::compile::LayerFolding;
use crate::unison::model::glm53_flash_train::{self, Glm53FlashTrainDeployment};
use crate::unison::report;
use crate::unison::trace::{self, DurationSource};

/// 可生成时间线的训练模型。
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceModel {
    /// GLM-5.3-Flash 训练（FSDP + CP + EP），64 × B200。
    Glm53FlashTrain,
    /// Llama-3 稠密 TP 训练：还没接到这个入口。
    Llama3DenseTpTrain,
}

/// 编译时的层折叠（[`LayerFolding`]）。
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

/// 一个 case：生成一条 train_step 时间线需要的全部参数。
#[derive(Clone, Debug, clap::Args, Serialize)]
pub struct TraceCase {
    /// 模型。
    #[arg(long, value_enum, default_value = "glm53-flash-train")]
    pub model: TraceModel,
    /// 专家参数的 FSDP 分片数（专家网格 expert_fsdp × ep 要等于 64）。
    #[arg(long)]
    pub expert_fsdp_size: u32,
    /// 专家并行数（288 个专家要能被它整除）。
    #[arg(long)]
    pub expert_parallel_size: u32,
    /// 一条训练序列的长度（全序列，CP 之前）。
    #[arg(long)]
    pub sequence_length: u32,
    /// 一个 step 的 micro-batch 数（梯度累加）。
    #[arg(long, default_value_t = 1)]
    pub micro_batch_count: u32,
    /// 分块 cross entropy 每块的 token 数（每 rank）；不给取 Liger 默认。
    #[arg(long)]
    pub cross_entropy_chunk_tokens: Option<u32>,
    /// 跨节点通信查哪块 GPU 的 p2p_inter 曲线；不给用默认（"NVIDIA H200"）。
    #[arg(long)]
    pub cross_node_profile_gpu: Option<String>,
    /// 层折叠。
    #[arg(long, value_enum, default_value = "all-identical")]
    pub layer_folding: TraceLayerFolding,
    /// trace JSON 写到哪。
    #[arg(long)]
    #[serde(skip)]
    pub output: PathBuf,
}

/// 只支持训练：内存账按一份批次代入字节数，且 `op::repeat` 的区域只录一份权重；推理程序的命名子批次和 draft 层会算错。
///
/// 生成一个 case 的时间线，写到 `case.output`，返回摘要 JSON。参数不合法（专家数不能被 EP 整除、网格 rank 数对不上等）返回错误。
pub fn generate(case: &TraceCase) -> Result<Value, String> {
    match case.model {
        TraceModel::Glm53FlashTrain => generate_glm53_flash_train(case),
        TraceModel::Llama3DenseTpTrain => Err("llama3_dense_tp_train 还没接到 unison-trace（目前只支持 glm53_flash_train）".to_string()),
    }
}

fn generate_glm53_flash_train(case: &TraceCase) -> Result<Value, String> {
    let model_config = glm53_flash_train::repository_model_cfg()?;
    let mut deployment = Glm53FlashTrainDeployment::b200_64_gpus(case.expert_fsdp_size, case.expert_parallel_size, case.sequence_length);
    deployment.micro_batch_count = case.micro_batch_count;
    deployment.cross_entropy_chunk_tokens = case.cross_entropy_chunk_tokens;
    if let Some(gpu) = &case.cross_node_profile_gpu {
        deployment.cross_node_profile_gpu = gpu.clone();
    }

    // 先用 structure_only 建（不读 profile.db），部署不合法在这里报错；时长再逐 slot 用真实 bridge 查。
    let structure_bridge = PerfApiBridge::structure_only();
    let model = glm53_flash_train::build("glm53_train".to_string(), &model_config, &deployment, case.layer_folding.layer_folding(), &structure_bridge)
        .map_err(|error| format!("部署不合法：{error}"))?;
    let bridge = PerfApiBridge::new().map_err(|error| format!("Python perf_api bridge 起不来（检查 PYO3_PYTHON / LD_LIBRARY_PATH / PYTHONPATH）：{error}"))?;
    let recording = model.recording();
    let compiled = model.train_step_program();
    let batch = model.micro_batch();
    let durations = trace::mixed_durations(compiled, &batch, &bridge, trace::placeholder_kind_time_ms);
    let title = format!(
        "GLM-5.3-Flash train_step，64 × B200，EP{} × eFSDP{}，CP{}，序列 {}，{} 个 micro-batch（每 rank 视角）",
        case.expert_parallel_size, case.expert_fsdp_size, deployment.context_parallel_size, case.sequence_length, case.micro_batch_count,
    );
    let (trace_json, schedule, summary) = trace::chrome_trace(recording, "train_step", compiled, &batch, &durations, &title)
        .map_err(|error| format!("排时间失败：{error}"))?;
    trace::write_chrome_trace(&case.output, &trace_json).map_err(|error| format!("写 {} 失败：{error}", case.output.display()))?;

    // 内存：按时间的激活峰值（不含常驻），常驻 = 参数 + 梯度缓冲 + optimizer 状态。
    let program_index = recording.program_index("train_step");
    let activation_memory = report::scheduled_memory(recording, program_index, &batch, &schedule);
    let [parameter_bytes, gradient_bytes, optimizer_state_bytes] = report::resident_bytes(recording, &[program_index]);

    let measured_slot_count = durations.sources.iter().filter(|source| **source == DurationSource::Measured).count();
    let placeholder_slot_count = durations.sources.iter().filter(|source| **source == DurationSource::Placeholder).count();
    let not_executed_slot_count = durations.sources.len() - measured_slot_count - placeholder_slot_count;
    let mut measured_slots_by_kind: BTreeMap<String, usize> = BTreeMap::new();
    for (slot, source) in compiled.tree().slots.iter().zip(&durations.sources) {
        if *source == DurationSource::Measured {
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
        // 实测 slot 占比：分母是这一迭代执行的 slot（实测 + 占位）。
        "measured_slot_fraction": measured_slot_count as f64 / (measured_slot_count + placeholder_slot_count).max(1) as f64,
        // 实测时间占比：所有 stream 的实测 ms / 忙 ms。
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
