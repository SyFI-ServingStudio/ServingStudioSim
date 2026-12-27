//! 执行 IR：把编译好的 Unison 程序在一次具体迭代上写成 JSON，给 `profiling/program_exec` 在真实 GPU 上按顺序发射 kernel。
//!
//! [`export`] 对任何模型都一样，内容都从录制和编译结果来：
//! - `tensors`：程序用到的每个张量的 shape（符号和这一迭代的值）、dtype（加载时要转换的参数另有 checkpoint 里的 dtype）、种类、视图（底下的张量、在最后一维的偏移；
//!   条件汇合这一迭代取哪一支）；
//! - `calls`：按录制顺序的调用，读写带形参名（[`OpDescription::operand_names`](crate::unison::op::OpDescription::operand_names)）、
//!   所在 stream、这一迭代是否执行、对应哪些 slot；`math` 是它算的公式和常数（[`OpMath`]），`note` 是公式之外容易写错的地方，没写的调用是 null；
//! - `slots`：L1 kind、config、Input、是否执行；执行的 slot 还有选中的 backend、逐次发射的 `launches`（[`SlotLaunches`]：每次的
//!   profiler 参数 `args`，包括 fused MoE 的专家分布，和预测读了哪几行）、整组发射重复几遍 `repeat`、profile.db 预测的总时间。
//!
//! 一份 IR 是一个 rank 的程序（[`RankView`]）：`dsl::per_rank` 区域里只留这个 rank 的调用，区域外的调用各 rank 相同。
//!
//! 预测和执行用同一份 `args`：Input 落在网格点上时，它就是预测读的那一行；不在网格点上时 `prediction.rows_read` 会多于一行或
//! `prediction.extrapolated` 为真，此时预测是插值或外推，不是同一参数的实测。
//!
//! [`generate`] 是 `simulator unison-export` 的入口，只负责从命令行参数建出程序。

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::Serialize;
use serde_json::{json, Value};

use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::Glm53FlashKernelPath;
use crate::arch::{Glm53FlashModelCfg, Glm53FlashVllmParallel};
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::engine::KernelQueryEntry;
use crate::timing::PerfApiBridge;
use crate::unison::batch::{DecodeRequest, IterationBatch, RowCountSource};
use crate::unison::compile::CompiledProgram;
use crate::unison::dsl::{async_scope_of, CallKind, Extent, RecordedCall, Recording, Scope, Tensor, TensorKind, View, DEFAULT_STREAM};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::model::glm53_flash_tp::{self, dsa::{DsaKernelPath, ShortPrefillAttention}, ffn::MoeKernelPath, KernelPaths};
use crate::unison::op::math::OpMath;
use crate::unison::op::SlotLaunches;
use crate::unison::trace::{self, DurationSource, MixedDurations};

/// IR 的版本：执行器只认识同一个版本。
pub const IR_VERSION: u32 = 4;

/// 程序 `program` 在 `batch` 上第 `rank` 个 rank 的执行 IR。`durations` 是每个 slot 的预测（[`trace::mixed_durations`]，或测试用的
/// [`MixedDurations::placeholder_only`]）。
pub fn export(recording: &Recording, program: &str, compiled: &CompiledProgram, batch: &IterationBatch, durations: &MixedDurations, rank: u32) -> Result<Value, String> {
    if !batch.rank_batches.is_empty() {
        return Err("执行 IR 只支持各 rank 批次相同的程序".to_string());
    }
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
                let launch = launches_of(index, &slot.kind, &slot.kernel_config, launches[index].as_ref().unwrap(), durations).map_err(|error| format!("slot {}: {error}", slot.name))?;
                exported.as_object_mut().unwrap().extend(launch.as_object().unwrap().clone());
            }
            Ok(exported)
        })
        .collect::<Result<Vec<Value>, String>>()?;

    // 谓词成立、且至少一个 slot 发射才算执行。
    let predicates_met = |call: &RecordedCall| call.predicates.iter().all(|(predicate, path)| predicate.is_met(batch.at_path(path)));
    let executed: BTreeMap<usize, bool> = program_calls.iter()
        .map(|&(index, call)| {
            let launches = call_slots.get(&index).is_none_or(|slots| slots.iter().any(|&slot| slot_executed[slot]));
            (index, predicates_met(call) && launches)
        })
        .collect();
    // 在选中的 backend 上没有 kernel 的 op：它的输出就是它的输入。
    let forwarding_slots = compiled.forwarding_slots(batch);
    let forwards = |index: usize| call_slots.get(&index).is_some_and(|slots| slots.iter().all(|&slot| forwarding_slots[slot]));
    let forwarded: BTreeMap<Tensor, Tensor> = program_calls.iter()
        .filter(|&&(index, call)| forwards(index) && predicates_met(call))
        .map(|(_, call)| (call.writes[0], rank_view.on_this_rank(call.reads[0])))
        .collect();
    let views = ViewResolver { recording, program_calls: &program_calls, executed: &executed, rank_view: &rank_view, forwarded };

    let mut used: BTreeSet<Tensor> = BTreeSet::new();
    let mut calls = Vec::new();
    for &(index, call) in &program_calls {
        call.reads.iter().chain(&call.writes).for_each(|&tensor| collect_with_bases(recording, &rank_view, tensor, &mut used));
        let mut exported = export_call(index, call, &rank_view, executed[&index], call_slots.get(&index).cloned().unwrap_or_default())?;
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
    let tensors = used.iter().map(|&tensor| export_tensor(recording, tensor, batch, &views)).collect::<Result<Vec<_>, String>>()?;

    Ok(json!({
        "version": IR_VERSION,
        "program": program,
        "gpu_name": recording.gpu_name,
        "rank": rank,
        "batch": {
            // 第一维是 Tokens 的张量按这个次序放行；同类请求按下面两个列表的次序。
            "row_order": ["decode", "prefill"],
            "tokens": batch.token_count, "padded_tokens": batch.padded_token_count, "requests": batch.request_count,
            "prefill_chunk_pairs": batch.prefill_chunk_pairs, "decode_kv_lens": batch.decode_kv_lens(),
        },
        "tensors": tensors,
        // 有几种实现的段：这个部署选了哪条，还有哪些可选。没选的不在 calls 里。
        "segment_variants": recording.segment_variants.iter().filter(|entry| entry.program_index == program_index)
            .map(|entry| json!({ "segment": entry.segment, "layer": entry.layer_index, "chosen": entry.chosen, "options": entry.options })).collect::<Vec<_>>(),
        "calls": calls,
        "slots": slots,
        "output_ports": output_ports,
    }))
}

/// 一个执行的 slot：backend、逐次发射的参数和预测。
fn launches_of(index: usize, kind: &str, config: &Value, launches: &SlotLaunches, durations: &MixedDurations) -> Result<Value, String> {
    let entry = inventory::iter::<KernelQueryEntry>.into_iter().find(|entry| entry.kind == kind).ok_or_else(|| format!("kernel 注册表里没有 kind {kind}"))?;
    let backend = match &durations.measured_backends[index] {
        Some(backend) => backend.clone(),
        None => config["backends"][0].as_str().ok_or("config 没有候选 backend")?.to_string(),
    };
    let exported = launches.inputs.iter().map(|input| {
        let input = serde_json::to_value(input).map_err(|error| error.to_string())?;
        launch_of(entry, config, &backend, &input)
    }).collect::<Result<Vec<Value>, String>>()?;
    let all_launches = |field: &str, expected: bool| exported.iter().all(|launch| launch[field] == expected);
    let measured = durations.sources[index] == DurationSource::Measured;
    Ok(json!({
        "backend": backend,
        "profile_kind": (entry.profile_kind)(),
        "repeat": launches.repeat,
        "prediction": {
            "time_ms": measured.then(|| f64::from(durations.slots[index].m.time_ms) * f64::from(launches.repeat)),
            "exact_row": all_launches("exact_row", true),
            "extrapolated": !all_launches("extrapolated", false),
        },
        "launches": exported,
    }))
}

/// 一次发射：参数，和预测读了 profile.db 的哪几行。
fn launch_of(entry: &KernelQueryEntry, config: &Value, backend: &str, input: &Value) -> Result<Value, String> {
    let args = (entry.args_at_input)(config.clone(), backend, input).map_err(|error| error.to_string())?;
    let rows = (entry.rows)(config.clone(), Some(backend), std::slice::from_ref(input)).map_err(|error| error.to_string())?;
    let read = &rows["inputs"][0];
    let row_indices: Vec<usize> = read["rows"].as_array().unwrap().iter().map(|row| row.as_u64().unwrap() as usize).collect();
    let extrapolated = read["extrapolated"].as_bool().unwrap();
    let exact_row = !extrapolated && row_indices.len() == 1;
    if exact_row && rows["rows"][row_indices[0]]["args"] != args {
        return Err("网格点上的参数和预测读的那一行不同".to_string());
    }
    Ok(json!({
        "args": args, "exact_row": exact_row, "extrapolated": extrapolated,
        "rows_read": row_indices.iter().map(|&row| rows["rows"][row]["coords"].clone()).collect::<Vec<_>>(),
    }))
}

fn export_call(index: usize, call: &RecordedCall, rank_view: &RankView, executed: bool, slots: Vec<usize>) -> Result<Value, String> {
    let names = call.op_description.as_ref().map(|description| description.operand_names()).unwrap_or_default();
    let bind = |tensors: &[Tensor], names: &[&str], fallback: &str| -> Result<Vec<Value>, String> {
        if !names.is_empty() && names.len() != tensors.len() {
            return Err(format!("{}：{} 个操作数，形参名却有 {} 个（{names:?}）", call.name, tensors.len(), names.len()));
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
        // 公式之外容易写错的地方。
        "note": call.math.as_ref().and_then(OpMath::note),
    }))
}

fn collect_with_bases(recording: &Recording, rank_view: &RankView, tensor: Tensor, used: &mut BTreeSet<Tensor>) {
    let tensor = rank_view.on_this_rank(tensor);
    if !used.insert(tensor) {
        return;
    }
    match recording.tensor_info(tensor).view {
        None => {}
        Some(View::Part { base }) | Some(View::Alias { base }) | Some(View::WithRows { base }) => collect_with_bases(recording, rank_view, base, used),
        Some(View::Select { when_true, when_false }) => {
            collect_with_bases(recording, rank_view, when_true, used);
            collect_with_bases(recording, rank_view, when_false, used);
        }
    }
}

/// 一个 rank 看到的程序。`dsl::per_rank` 的各 rank 录的是同一段程序，区域外的调用却只写着其中一个 rank 的输出（例如 MoE 合并读
/// 最忙的那个 rank），所以按录制顺序把别的 rank 的输出对应到这个 rank 的同一个输出。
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
                    return Err(format!("{}：执行 IR 不支持嵌套的 per_rank", call.name));
                }
                regions.entry(region).or_default().entry(rank_index).or_default().push(call);
            }
        }
        let mut counterparts = BTreeMap::new();
        for ranks in regions.values() {
            let own = ranks.get(&rank).ok_or_else(|| format!("per_rank 区域有 {} 个 rank，没有第 {rank} 个", ranks.len()))?;
            for other in ranks.values() {
                let same_shape = own.len() == other.len() && own.iter().zip(other).all(|(own, other)| own.writes.len() == other.writes.len());
                if !same_shape {
                    return Err(format!("{}：per_rank 的各 rank 录的调用不同，对应不起来", own[0].name));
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

/// 条件汇合这一迭代取哪一支：`View::Select` 不带谓词，看哪一支的写入调用执行了。
struct ViewResolver<'a> {
    recording: &'a Recording,
    program_calls: &'a [(usize, &'a RecordedCall)],
    executed: &'a BTreeMap<usize, bool>,
    rank_view: &'a RankView,
    /// 没有 kernel 的 op 的输出 → 它的输入。
    forwarded: BTreeMap<Tensor, Tensor>,
}

impl ViewResolver<'_> {
    /// 这个张量这一迭代有没有内容：端口和常驻的张量总有；激活要有一个执行了的调用写它。
    fn is_produced(&self, tensor: Tensor) -> bool {
        let tensor = self.rank_view.on_this_rank(tensor);
        if let Some(&source) = self.forwarded.get(&tensor) {
            return self.is_produced(source);
        }
        let info = self.recording.tensor_info(tensor);
        match info.view {
            Some(View::Part { base }) | Some(View::Alias { base }) | Some(View::WithRows { base }) => self.is_produced(base),
            Some(View::Select { when_true, when_false }) => self.is_produced(when_true) || self.is_produced(when_false),
            None => info.kind != TensorKind::Activation || self.program_calls.iter().any(|(index, call)| self.executed[index] && call.writes.iter().any(|&written| self.storage_of(written) == tensor)),
        }
    }

    /// 按行或按段看的视图底下的那块存储。
    fn storage_of(&self, tensor: Tensor) -> Tensor {
        match self.recording.tensor_info(tensor).view {
            Some(View::Part { base }) | Some(View::Alias { base }) | Some(View::WithRows { base }) => self.storage_of(base),
            _ => self.rank_view.on_this_rank(tensor),
        }
    }

    fn selected(&self, name: &str, when_true: Tensor, when_false: Tensor) -> Result<Tensor, String> {
        match (self.is_produced(when_true), self.is_produced(when_false)) {
            (true, false) => Ok(when_true),
            (false, true) => Ok(when_false),
            (both, _) => Err(format!("{name}：条件汇合的两支{}", if both { "都执行了" } else { "都没执行" })),
        }
    }
}

fn export_tensor(recording: &Recording, tensor: Tensor, batch: &IterationBatch, views: &ViewResolver) -> Result<Value, String> {
    let info = recording.tensor_info(tensor);
    let shape: Vec<u32> = info.shape.iter().map(|extent| match extent {
        Extent::BatchRows(source) => batch.resolve_row_count(*source),
        Extent::Fixed(dim) => dim.get(),
    }).collect();
    let on_this_rank = |tensor: Tensor| views.rank_view.on_this_rank(tensor).0;
    let view = match &info.view {
        None => views.forwarded.get(&tensor).map_or(Value::Null, |source| json!({ "kind": "alias", "base": source.0 })),
        Some(View::Alias { base }) => json!({ "kind": "alias", "base": on_this_rank(*base) }),
        // 从 base 的第 first_row 行开始的 shape[0] 行：prefill 的行排在 decode 的后面。
        Some(View::WithRows { base }) => {
            let base_rows = &recording.tensor_info(*base).shape[0];
            let prefill_of_all = info.shape[0] == Extent::BatchRows(RowCountSource::PrefillTokens) && *base_rows == Extent::BatchRows(RowCountSource::Tokens);
            let first_row = if prefill_of_all { batch.token_count - batch.prefill_token_count() } else { 0 };
            json!({ "kind": "with_rows", "base": on_this_rank(*base), "first_row": first_row })
        }
        Some(View::Part { base }) => {
            let base_info = recording.tensor_info(*base);
            let part = info.name.strip_prefix(&format!("{}.", base_info.name)).ok_or_else(|| format!("{}：段名应以 {} 开头", info.name, base_info.name))?;
            let position = base_info.parts.iter().position(|(name, _)| name == part).ok_or_else(|| format!("{} 没有名为 {part} 的段", base_info.name))?;
            let offset: u32 = base_info.parts[..position].iter().map(|(_, width)| width.get()).sum();
            json!({ "kind": "part", "base": on_this_rank(*base), "part": part, "offset": offset })
        }
        Some(View::Select { when_true, when_false }) => {
            json!({ "kind": "select", "base": on_this_rank(views.selected(&info.name, *when_true, *when_false)?), "when_true": on_this_rank(*when_true), "when_false": on_this_rank(*when_false) })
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

/// 可导出的模型。
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportModel {
    /// GLM-5.3-Flash（FP8 block），vLLM TP 部署。
    Glm53FlashTp,
}

/// 一个 case：连续几层、一次迭代：decode 请求（每个 1 个 token）加上至多一个 prefill chunk。
#[derive(Clone, Debug, clap::Args, Serialize)]
pub struct ExportCase {
    #[arg(long, value_enum, default_value = "glm53-flash-tp")]
    pub model: ExportModel,
    #[arg(long, default_value_t = 1)]
    pub tp_size: u16,
    /// 导出 TP 组里第几个 rank 的程序。EP 的 rank 按负载排，0 是最忙的。
    #[arg(long, default_value_t = 0)]
    pub rank: u32,
    /// vLLM 在 absorb 之后和 attention 输出处各多一次拷贝：3f667d7eb 有，5629b2614 没有。
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub mla_layout_copies: bool,
    /// router gate 每层只算一次：fork 提交 1768273c13 起如此，3f667d7eb 算两次。
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub router_gate_once: bool,
    /// FP8 的 fused MoE 之前把量化的 scale 转置一次（`moe.routed_scale_transpose`）：3f667d7eb 有，5629b2614 没有。
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub moe_input_copy: bool,
    /// 整批 prefill 的上下文都不超过 index_topk 时 prefill 行怎么算 attention。vLLM 默认是 attend-all；它的 kernel 还没有 profile.db 的行，
    /// 导出的 IR 里那几个 slot 没有预测（列在摘要的 no_prediction）。
    #[arg(long, value_enum, default_value = "sparse-selected")]
    pub short_prefill_attention: ShortPrefillAttention,
    /// 换掉几个调用的默认 backend：`调用名=backend`，逗号分隔；空字符串不换。
    #[arg(long, value_delimiter = ',')]
    pub call_backends: Vec<String>,
    /// 从第几层开始。
    #[arg(long)]
    pub layer: u32,
    /// 连续几层。
    #[arg(long, default_value_t = 1)]
    pub layer_count: u32,
    /// decode 请求数（= decode token 数）。整个批次的 token 数不能需要 CUDA graph 补齐，否则真实行和补齐的行不同。
    #[arg(long, default_value_t = 0)]
    pub requests: u32,
    /// 每个 decode 请求的上下文长度。
    #[arg(long, default_value_t = 4096)]
    pub context_length: u32,
    /// prefill chunk 的 token 数；0 表示没有 prefill 请求。
    #[arg(long, default_value_t = 0)]
    pub prefill_tokens: u32,
    /// 这个 prefill 请求在 chunk 之前已经写进 cache 的 token 数。
    #[arg(long, default_value_t = 0)]
    pub prefill_prefix: u32,
    /// 路由 corpus 的 manifest.json。
    #[arg(long)]
    pub token_corpus_file: String,
    #[arg(long, default_value = "NVIDIA B200")]
    pub gpu_name: String,
    /// IR 写到哪。
    #[arg(long)]
    #[serde(skip)]
    pub output: PathBuf,
}

/// public preset 的 CUDA graph 捕获尺寸。
fn capture_sizes() -> Vec<u32> {
    [1, 2, 4].into_iter().chain((8..=256).step_by(8)).chain((272..=2048).step_by(16)).collect()
}

impl ExportCase {
    fn kernel_paths(&self) -> KernelPaths {
        KernelPaths {
            moe: MoeKernelPath { router_gate_once: self.router_gate_once, input_copy: self.moe_input_copy },
            dsa: DsaKernelPath { short_prefill_attention: self.short_prefill_attention, ..Default::default() },
        }
    }
}

/// 录制、编译、查预测、写 IR；返回摘要。
pub fn generate(case: &ExportCase) -> Result<Value, String> {
    let sizes = capture_sizes();
    let batch = iteration_batch(case, &sizes)?;
    let ExportModel::Glm53FlashTp = case.model;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash.json");
    let model = Glm53FlashModelCfg::from_json(&path).map_err(|error| format!("读 {} 失败：{error:?}", path.display()))?;
    let constants = ConfigConstants::from_json(&path).map_err(|error| format!("{error:#}"))?;
    let parallel = Glm53FlashVllmParallel {
        tp_size: case.tp_size, enable_expert_parallel: case.tp_size > 1, max_model_len: 65536, gpu_name: case.gpu_name.clone(),
        cudagraph_capture_sizes: sizes.clone(), kernel_path: Glm53FlashKernelPath { mla_layout_copies: case.mla_layout_copies, ..Default::default() },
    };
    let demand = ExpertDemand::corpus(&case.token_corpus_file, 1, 0..model.num_moe_layers() as usize).map_err(|error| format!("读路由 corpus 失败：{error:#}"))?;
    let layers = case.layer..case.layer + case.layer_count;
    let call_backends = case.call_backends.iter().filter(|entry| !entry.is_empty())
        .map(|entry| entry.split_once('=').map(|(call, backend)| (call, &*backend.to_string().leak())).ok_or_else(|| format!("--call-backends 要写成 调用名=backend，收到 {entry}")))
        .collect::<Result<Vec<(&str, &'static str)>, String>>()?;
    let (recording, compiled) = glm53_flash_tp::build_layer_range(&model, &parallel, &demand, &constants, case.kernel_paths(), layers, &call_backends, &PerfApiBridge::structure_only())
        .map_err(|error| format!("建程序失败：{error}"))?;
    let bridge = PerfApiBridge::new().map_err(|error| format!("Python perf_api bridge 起不来（检查 PYO3_PYTHON / LD_LIBRARY_PATH / PYTHONPATH）：{error}"))?;
    let durations = trace::mixed_durations(&compiled, &batch, &bridge, |_| 0.0);
    let mut ir = export(&recording, glm53_flash_tp::LAYER_RANGE_PROGRAM, &compiled, &batch, &durations, case.rank)?;
    ir["case"] = serde_json::to_value(case).map_err(|error| error.to_string())?;
    std::fs::write(&case.output, serde_json::to_string_pretty(&ir).map_err(|error| error.to_string())?).map_err(|error| format!("写 {} 失败：{error}", case.output.display()))?;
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
        return Err("批次为空，或 prefill chunk 只有 1 个 token（那按 decode 跑，用 requests）".to_string());
    }
    if batch.padded_token_count != batch.token_count {
        return Err(format!("{} 个 token 会被 CUDA graph 补齐到 {}；取捕获尺寸，或大于最大的捕获尺寸", batch.token_count, batch.padded_token_count));
    }
    Ok(batch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::routing::RoutingDistribution;

    fn layer_ir(layer: u32, requests: u32) -> Value {
        range_ir(layer, 1, requests, 0)
    }

    /// GLM-5.3-Flash TP1 连续几层、requests 个 decode 请求加一个 prefill chunk 的 IR（均匀路由，不查 profile.db）。
    fn range_ir(layer: u32, layer_count: u32, requests: u32, prefill_tokens: u32) -> Value {
        rank_ir(1, 0, layer, layer_count, requests, prefill_tokens, &[])
    }

    fn case(tp_size: u16, rank: u32, layer: u32, layer_count: u32, requests: u32, prefill_tokens: u32) -> ExportCase {
        ExportCase {
            model: ExportModel::Glm53FlashTp, tp_size, rank, mla_layout_copies: true, router_gate_once: false, moe_input_copy: true, short_prefill_attention: ShortPrefillAttention::SparseSelected, call_backends: Vec::new(), layer, layer_count,
            requests, context_length: 4096, prefill_tokens, prefill_prefix: 0, token_corpus_file: String::new(), gpu_name: "NVIDIA B200".into(), output: PathBuf::new(),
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
            kernel_path: Default::default(),
        };
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
        let (recording, compiled) = glm53_flash_tp::build_layer_range(&model, &parallel, &demand, &constants, case.kernel_paths(), case.layer..case.layer + case.layer_count, call_backends,
            &PerfApiBridge::structure_only()).unwrap();
        let batch = iteration_batch(&case, &capture_sizes()).unwrap();
        let durations = MixedDurations::placeholder_only(&compiled, &batch, |_| 1.0);
        export(&recording, glm53_flash_tp::LAYER_RANGE_PROGRAM, &compiled, &batch, &durations, case.rank).unwrap()
    }

    fn executed_calls(ir: &Value) -> Vec<&str> {
        ir["calls"].as_array().unwrap().iter().filter(|call| call["executed"] == true).map(|call| call["name"].as_str().unwrap()).collect()
    }

    fn tensor(ir: &Value, id: &Value) -> Value {
        ir["tensors"].as_array().unwrap().iter().find(|tensor| tensor["id"] == *id).unwrap().clone()
    }

    fn find(ir: &Value, name: &str) -> Value {
        ir["calls"].as_array().unwrap().iter().find(|call| call["name"] == name && call["executed"] == true).unwrap_or_else(|| panic!("没有执行 {name}")).clone()
    }

    /// 操作数的 (种类, dtype, checkpoint 里的 dtype, shape)。
    fn operand(ir: &Value, call: &Value, side: &str, name: &str) -> Value {
        let operand = call[side].as_array().unwrap().iter().find(|operand| operand["name"] == name).unwrap_or_else(|| panic!("{} 没有操作数 {name}", call["name"]));
        let info = tensor(ir, &operand["tensor"]);
        json!([info["kind"], info["dtype"], info["checkpoint_dtype"], info["shape"]])
    }

    fn parameter(dtype: &str, checkpoint: Option<&str>, shape: &[u32]) -> Value {
        json!(["parameter", dtype, checkpoint, shape])
    }

    /// 大于 256 行时共享专家和 routed experts 串行：每个 kernel 一次，没有 all-reduce，没有 async stream。
    #[test]
    fn serial_decode_layer_lists_every_launch_in_order() {
        let ir = layer_ir(4, 512);
        assert_eq!(executed_calls(&ir), [
            "attn_mhc_post_pre", "kda.in_proj", "kda.f_b_proj", "kda.g_b_proj", "kda.short_conv", "kda.recurrent_decode", "kda.gated_norm", "kda.o_proj",
            "ffn_mhc_post_pre", "moe.router.gate", "moe.shared_expert.gate_up_input_quant", "moe.shared_expert.gate_up", "moe.shared_expert.act_and_mul", "moe.shared_expert.down_input_quant",
            "moe.shared_expert.down", "moe.router.gate_recompute", "moe.routed_rank0.input_quant", "moe.routed_scale_transpose", "moe.routed_rank0.fused_moe", "moe.combine_glue",
        ]);
        assert!(ir["calls"].as_array().unwrap().iter().filter(|call| call["executed"] == true).all(|call| call["stream"] == DEFAULT_STREAM));
        // 每个执行的调用正好一个执行的 slot，slot 的 num_tokens 就是批次。
        for call in ir["calls"].as_array().unwrap().iter().filter(|call| call["executed"] == true) {
            let executed = call["slots"].as_array().unwrap().iter().filter(|slot| ir["slots"][slot.as_u64().unwrap() as usize]["executed"] == true).count();
            assert_eq!(executed, 1, "{}", call["name"]);
        }
    }

    /// 段的偏移按 define_parts 的顺序累加；条件汇合落到执行了的那一支。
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

    /// 执行的 slot 带一次发射的完整参数：网格点上正好是预测读的那一行，fused MoE 带专家分布。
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

    /// 轴不按升序排时（corpus 的小 token 数接在后面）也按值找相邻的网格点。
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

    /// 不超过 256 行时走 async 分支，共享专家在自己的 stream 上，并有一个 wait。
    #[test]
    fn small_batch_exports_the_async_branch() {
        let ir = layer_ir(4, 128);
        let executed: Vec<Value> = ir["calls"].as_array().unwrap().iter().filter(|call| call["executed"] == true).cloned().collect();
        assert_eq!(executed.iter().filter(|call| call["stream"] == "shared_experts").count(), 5);
        assert_eq!(executed.iter().filter(|call| call["kind"] == "wait").count(), 1);
    }

    /// 执行的 slot：(slot 名去掉 "layers." 前缀, 发射次数 × 重复)。
    fn executed_slots(ir: &Value) -> Vec<(String, usize)> {
        ir["slots"].as_array().unwrap().iter().filter(|slot| slot["executed"] == true)
            .map(|slot| (slot["name"].as_str().unwrap().trim_start_matches("layers.").to_string(), slot["launches"].as_array().unwrap().len() * slot["repeat"].as_u64().unwrap() as usize))
            .collect()
    }

    fn launches_of(ir: &Value, slot: &str) -> Option<usize> {
        executed_slots(ir).iter().find(|(name, _)| name == slot).map(|&(_, launches)| launches)
    }

    /// DSA 层：纯 decode 只有 decode 的 slot，prefill 只有 prefill 的；混合批次的稀疏 attention 只发射 prefill 那个 slot（行里含 decode）。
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
        // 稀疏 attention 各次发射的行数之和是整个批次。
        let attention = mixed["slots"].as_array().unwrap().iter().find(|slot| slot["name"] == "layers.dsa.sparse_mla.prefill").unwrap();
        let rows: u64 = attention["launches"].as_array().unwrap().iter().map(|launch| launch["args"]["num_queries"].as_u64().unwrap()).sum();
        assert_eq!(rows, 4096 + 64);
    }

    /// 连续几层：后一层读前一层写的残差流和输出，端口只在两头。
    #[test]
    fn layer_range_passes_activations_between_layers() {
        let ir = range_ir(3, 3, 512, 0);
        let calls = ir["calls"].as_array().unwrap();
        let first_of = |layer: u64| calls.iter().find(|call| call["layer"] == layer && call["name"] == "attn_mhc_post_pre").unwrap();
        let last_output = |layer: u64| calls.iter().filter(|call| call["layer"] == layer && call["name"] == "moe.combine_glue" && call["executed"] == true).next_back().unwrap()["writes"][0]["tensor"].clone();
        for layer in 4..6 {
            assert_eq!(first_of(layer)["reads"][0]["tensor"], last_output(layer - 1), "第 {layer} 层");
            let mix = |call: &Value, side: &str, name: &str| call[side].as_array().unwrap().iter().find(|operand| operand["name"] == name).unwrap()["tensor"].clone();
            let previous = calls.iter().find(|call| call["layer"] == layer - 1 && call["name"] == "ffn_mhc_post_pre").unwrap();
            for name in ["post_mix", "comb_mix"] {
                assert_eq!(mix(first_of(layer), "reads", name), mix(previous, "writes", &format!("next_{name}")), "第 {layer} 层的 {name}");
            }
        }
        let ports: Vec<&str> = ir["tensors"].as_array().unwrap().iter().filter(|tensor| tensor["kind"] == "input_port").map(|tensor| tensor["name"].as_str().unwrap()).collect();
        assert_eq!(ports, ["residual_stream", "previous_output", "post_mix", "comb_mix"]);
    }

    /// Triton 的 chunk kernel 前面有一次 sigmoid；FlashKDA 自己做 sigmoid，它读的 beta 就是 in_proj 输出里的那一段。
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

    /// TP4：每个 rank 只有自己的 routed experts，区域外的合并读这个 rank 的输出；子层末尾有 all-reduce；其余调用各 rank 相同。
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

    /// 第 4 层（KDA + MoE）的 IR 自己说清每个权重和常数，不用再看引擎源码：期望值照 5629b2614 的源码、`glm53_flash.json` 和 checkpoint 手写。
    #[test]
    fn layer_ir_states_every_weight_and_constant() {
        let decode = layer_ir(4, 512);
        // mHC：fn / scale / base、norm 权重、跨边界的混合系数；常数。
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

        // 短卷积：权重（引擎 fp32，checkpoint bf16）、激活、decode 原地写。prefill 的 KDA 同样有遗忘门参数。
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

        // 逐块量化：3f667d7eb 按行写 fused MoE 的 scale，再转置成 [groups, rows]。
        for (name, layout) in [("moe.shared_expert.gate_up_input_quant", "packed_ue8m0"), ("moe.shared_expert.down_input_quant", "packed_ue8m0"), ("moe.routed_rank0.input_quant", "rows_by_groups")] {
            assert_eq!(find(&decode, name)["math"], json!({ "op": "block_fp8_quant", "group_size": 128, "absmax_floor": 1e-10, "fp8_max": 448.0, "scale_layout": layout }), "{name}");
        }

        // MoE：gate 的小批次分支、路由 bias 和规则、两处 SwiGLU 截断。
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

    /// 第 3 层（DSA）同上：indexer 的状态、5 个 kpool 操作和各处常数。期望值照 5629b2614 的 `glm5next/common/attention.py`、`ops/kpool_compress.py` 和 checkpoint 手写。
    #[test]
    fn dsa_layer_ir_states_every_weight_state_and_constant() {
        let state = |dtype: &str, shape: &[u32]| json!(["request_state", dtype, null, shape]);
        let (decode, prefill) = (layer_ir(3, 512), range_ir(3, 1, 0, 4096));

        // 权重：FP8 的四个投影、bf16 的其余；head_weights、k_norm、位置 bias 由引擎转成 fp32。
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

        // 请求状态：谁读、谁原地写。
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

        // 常数。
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
            (&decode, "dsa.sparse_mla", json!({ "op": "sparse_mla", "softmax_scale": 0.0625, "cache_scale": 1.0 })),
            (&prefill, "dsa.indexer.prefill_gather", json!({ "op": "gather_pools", "tokens_per_pool": 4 })),
            (&prefill, "dsa.indexer.kpool_prefill_write", write),
            (&prefill, "dsa.indexer.kpool_tail_seed", json!({ "op": "seed_pool_tail", "tokens_per_pool": 4 })),
            (&prefill, "dsa.indexer", json!({ "op": "score_and_select_pools", "tokens_per_pool": 4, "count": 512 })),
        ] {
            assert_eq!(find(ir, name)["math"], expected, "{name}");
        }
        // head_dim^-0.5 · n_head^-0.5 = 1/64。
        let weight_scale = find(&decode, "dsa.indexer.weight_scale")["math"].clone();
        assert_eq!(weight_scale["op"], "indexer_weight_scale");
        assert!((weight_scale["scale"].as_f64().unwrap() - 1.0 / 64.0).abs() < 1e-12);
    }

    /// 混合批次的次序：prefill 行先选池、decode 行后选；latent KV 在 q 吸收之前写进 cache。
    #[test]
    fn dsa_calls_follow_the_engine_order() {
        let mixed = range_ir(3, 1, 64, 4096);
        let calls = executed_calls(&mixed);
        let position = |name: &str| calls.iter().position(|call| *call == name).unwrap_or_else(|| panic!("{name} 没有执行"));
        let order = ["dsa.indexer.kpool_prefill_write", "dsa.glue.topk_buffer_fill", "dsa.indexer", "dsa.indexer.prefill_expand_pools", "dsa.prefill_glue.topk_buffer_copy",
            "dsa.indexer.kpool_decode_update", "dsa.indexer.topk_decode", "dsa.indexer.expand_pools", "dsa.glue.topk_buffer_copy",
            "dsa.sparse_mla.mla_cache_append", "dsa.q_absorb", "dsa.q_fp8_quant", "dsa.sparse_mla", "dsa.v_up", "dsa.o_proj"];
        assert!(order.windows(2).all(|pair| position(pair[0]) < position(pair[1])), "{calls:?}");
    }

    /// 短上下文的普通 attention：只有整批 prefill 都够短时 prefill 行才走它，续接的请求多算一次前文再合并；decode 行仍是稀疏 MLA，写进同一块输出。
    #[test]
    fn attend_all_takes_only_short_prefill_rows() {
        let ir = |requests: u32, prefill_tokens: u32, prefill_prefix: u32| {
            let short_prefill_attention = ShortPrefillAttention::AttendAll;
            case_ir(ExportCase { short_prefill_attention, prefill_prefix, ..case(1, 0, 3, 1, requests, prefill_tokens) }, &[])
        };
        let dense = |ir: &Value| executed_calls(ir).into_iter().filter_map(|call| call.strip_prefix("dsa.short_prefill.").map(str::to_string)).collect::<Vec<_>>();
        let sparse_launches = |ir: &Value| (launches_of(ir, "dsa.sparse_mla.prefill"), launches_of(ir, "dsa.sparse_mla.decode"));
        // 上下文 4096、或者只有 decode：整批稀疏。
        for sparse in [ir(64, 4096, 0), ir(64, 1024, 2048), ir(64, 0, 0)] {
            assert!(dense(&sparse).is_empty());
        }
        let fresh = ir(0, 2048, 0);
        assert_eq!((dense(&fresh), sparse_launches(&fresh)), (vec!["kv_b_proj".into(), "attention".into(), "output_copy".into()], (None, None)));
        assert_eq!(fresh["segment_variants"][0], json!({ "segment": "dsa.short_prefill_attention", "layer": 3, "chosen": "AttendAll", "options": ["SparseSelected", "AttendAll"] }));

        let mixed = ir(64, 1024, 1024);
        assert_eq!(dense(&mixed), ["kv_b_proj", "new_tokens_attention", "prefix_gather", "prefix_kv_b_proj", "prefix_attention", "merge"]);
        assert_eq!(sparse_launches(&mixed), (None, Some(1)));
        // decode 行在前，prefill 行在后。
        let first_row = |name: &str| mixed["tensors"].as_array().unwrap().iter().find(|tensor| tensor["name"] == format!("layers.3.{name}")).unwrap()["view"]["first_row"].clone();
        assert_eq!((first_row("dsa.short_prefill.decode_values"), first_row("dsa.short_prefill.prefill_values")), (json!(0), json!(64)));
        let args = |name: &str| mixed["slots"].as_array().unwrap().iter().find(|slot| slot["name"] == format!("layers.{name}")).unwrap()["input"].clone();
        assert_eq!(args("dsa.short_prefill.prefix_attention")["num_query_tokens"], 1024);
        assert_eq!(args("dsa.short_prefill.prefix_gather")["num_tokens"], 1024);
    }

    /// 部署选项去掉第二次 gate 和 scale 转置；默认两个都在（见 `serial_decode_layer_lists_every_launch_in_order`）。
    #[test]
    fn moe_path_options_drop_their_launches() {
        let ir = case_ir(ExportCase { router_gate_once: true, moe_input_copy: false, ..case(1, 0, 4, 1, 512, 0) }, &[]);
        let calls = executed_calls(&ir);
        assert!(calls.contains(&"moe.router.gate") && !calls.contains(&"moe.router.gate_recompute") && !calls.contains(&"moe.routed_scale_transpose"), "{calls:?}");
        assert_eq!(find(&ir, "moe.routed_rank0.input_quant")["math"]["scale_layout"], "groups_by_rows");
    }

    /// 不超过 256 行时共享专家在 aux stream 上：只算一次 gate 的版本先发出它再算 gate，算两次的版本先算 gate。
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
