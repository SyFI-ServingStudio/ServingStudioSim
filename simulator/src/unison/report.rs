//! 读录制结果：一致性检查、每个程序的内存时间线、常驻账本。照 `unison-sketch/prototype` 的 `report.rs` 移植，
//! 在 Sim 的 [`Recording`] 上工作；只移植原型已有的检查和账目。原型的 cost tree 打印没有移植：Sim 由
//! [`CompiledProgram`](crate::unison::compile::CompiledProgram) 编出真正的 cost tree（`tree().describe()`）。
//!
//! 每迭代变化的维度（`RowCountSource`）在这里用一个具体的 [`IterationBatch`] 代入成字节数。
//!
//! 内存时间线（[`program_memory`]）的适用范围：它把程序的调用按录制顺序排成一条时间线，每个张量从写它的调用活到
//! 最后一个读它的调用。这只对顺序程序成立，结果里的 [`MemoryAccuracy`] 写明是哪种：
//! - 顺序程序（只有 op 调用、`dsl::in_layer`、`dsl::include_cost_if`，例如 llama3_dense_tp_train 的三个程序）：可靠；
//! - 含 `dsl::when`：互斥分支的调用都排进时间线，两个分支的张量会同时计入（偏大）；
//! - 含 `dsl::select`：汇合张量的存储只沿 when_true 一侧找（`Recording::storage_of`），when_false 一侧的张量在汇合之后
//!   就不再被看作在用（偏小）；
//! - 含 `dsl::per_rank` / `dsl::per_rank_with_local_batch`：各 rank 的调用排在同一条时间线上，结果不是任何一块 GPU
//!   的内存。
//!
//! - 含 `dsl::start_async`：async stream 上的调用按录制顺序排在计算中间，与计算同时活着的张量没有叠加（偏小）。
//!
//! 含后四种结构的程序标为近似，并列出原因。
//!
//! 按时间的内存账（[`scheduled_memory`]）用 [`CompiledProgram::schedule`](crate::unison::compile::CompiledProgram::schedule)
//! 排出的时间：张量在生产它的调用开始时分配，在最后一个读或写它的调用（任一 stream）结束时释放，于是两条 stream 上同时
//! 活着的张量正好叠加。不再依赖录制顺序，所以对只有顺序调用和 start_async / wait 的程序记为可靠；PyTorch caching
//! allocator 的碎片和按 stream 分池（`record_stream`）不计。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use crate::unison::batch::IterationBatch;
use crate::unison::compile::ScheduleResult;
use crate::unison::dsl::{async_scope_of, strip_layer_prefix, CallKind, Extent, RecordedCall, Recording, Scope, Tensor, TensorInfo, TensorKind, View};

/// The bytes of a tensor that owns its storage, or None when the deployment did not give its row count.
pub fn value_bytes(value: &TensorInfo, batch: &IterationBatch) -> Option<u64> {
    let elements: u64 = value.shape.iter().map(|extent| extent.resolve(batch).map(u64::from)).product::<Option<u64>>()?;
    Some(elements * u64::from(value.dtype.size_bytes()))
}

/// The bytes of each storage, and the names of those with an unknown row count (sorted).
fn known_bytes<'a>(recording: &Recording, storages: impl Iterator<Item = &'a Tensor>, batch: &IterationBatch) -> (HashMap<Tensor, u64>, Vec<String>) {
    let (mut bytes, mut unknown) = (HashMap::new(), Vec::new());
    for &storage in storages {
        let value = recording.tensor_info(storage);
        match value_bytes(value, batch) {
            Some(size) => { bytes.insert(storage, size); }
            None => unknown.push(value.name.clone()),
        }
    }
    unknown.sort();
    (bytes, unknown)
}

// ───────────────────────── 程序之间的关系 ─────────────────────────

/// 一个程序输出端口里的张量（按底层存储）。port 为 None 时取全部端口。
fn output_storages(recording: &Recording, program: usize, port: Option<&str>) -> HashSet<Tensor> {
    recording.programs[program]
        .output_ports
        .iter()
        .filter(|(name, _)| port.is_none_or(|port| port == name))
        .flat_map(|(_, values)| values.iter().map(|value| recording.storage_of(*value)))
        .collect()
}

/// 这个程序读了哪个程序的 stash：那个程序就是它的 forward。不读 stash 的程序（forward、optimizer）返回 None。
fn forward_of(recording: &Recording, program: usize) -> Option<usize> {
    let read: HashSet<Tensor> = recording.calls.iter().filter(|call| call.program_index == program)
        .flat_map(|call| call.reads.iter().map(|read| recording.storage_of(*read))).collect();
    (0..recording.programs.len())
        .find(|other| *other != program && !output_storages(recording, *other, Some("stash")).is_disjoint(&read))
}

// ───────────────────────── 一致性检查 ─────────────────────────

pub struct CheckResult {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

pub fn check(recording: &Recording) -> CheckResult {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut read_storages: HashSet<Tensor> = HashSet::new();
    let mut read_by_other_program: HashSet<Tensor> = HashSet::new();

    // 一个程序只能通过输出端口拿到别的程序的张量。常驻的张量（参数、梯度缓冲、optimizer 状态）不属于任何程序，谁都能读。
    for call in &recording.calls {
        for read in &call.reads {
            let storage = recording.storage_of(*read);
            read_storages.insert(storage);
            if let Some(producer) = recording.tensor_info(storage).program_index {
                if producer != call.program_index {
                    read_by_other_program.insert(storage);
                    if !output_storages(recording, producer, None).contains(&storage) {
                        errors.push(format!("程序 {} 的 {} 读了程序 {} 的 {}，但它不在那个程序的输出端口里",
                            recording.programs[call.program_index].name, call.name, recording.programs[producer].name,
                            recording.tensor_info(storage).name));
                    }
                }
            }
        }
    }

    // 每个 backward 程序对它的参数各写一次梯度：它的 forward 读到的每个参数，在这个 backward 里恰有一次
    // "由梯度算出参数梯度"的写入（读了梯度、写了梯度缓冲）。梯度通信只在缓冲上原地搬运，不算。
    for backward in 0..recording.programs.len() {
        let Some(forward) = forward_of(recording, backward) else { continue };
        let parameters: BTreeSet<Tensor> = recording.calls.iter().filter(|call| call.program_index == forward)
            .flat_map(|call| call.reads.iter().copied())
            .filter(|read| recording.tensor_info(*read).kind == TensorKind::Parameter)
            .collect();
        let mut gradient_write_count: HashMap<Tensor, usize> = HashMap::new();
        for call in recording.calls.iter().filter(|call| call.program_index == backward) {
            let reads_gradient = call.reads.iter().any(|read| recording.tensor_info(*read).is_gradient);
            for written in &call.writes {
                if let (TensorKind::ParameterGradient { parameter }, true) = (recording.tensor_info(*written).kind, reads_gradient) {
                    *gradient_write_count.entry(parameter).or_default() += 1;
                }
            }
        }
        for parameter in &parameters {
            let count = gradient_write_count.get(parameter).copied().unwrap_or(0);
            if count != 1 {
                errors.push(format!("{}：参数 {} 有 {count} 次梯度写入（应为 1）", recording.programs[backward].name, recording.tensor_info(*parameter).name));
            }
        }
    }

    // 有梯度输入却没读任何 forward 的 stash：它不会被认作 backward，上面的梯度写入检查就漏了它。
    // 自己带着 forward 的程序（一个 step 里多个 micro-batch 的 forward + backward，例如 GLM 训练的 train_step：
    // 有不读梯度、只读参数的调用）不报：它的梯度来自它自己的 forward，不需要 stash。上面的逐参数梯度写入检查不覆盖
    // 这种程序（由单独的 forward / backward 程序覆盖）。
    for program in 0..recording.programs.len() {
        let has_gradient_port = recording.tensors.iter()
            .any(|value| value.program_index == Some(program) && value.kind == TensorKind::InputPort && value.is_gradient);
        let has_own_forward = recording.calls.iter().filter(|call| call.program_index == program).any(|call| {
            call.reads.iter().any(|read| recording.tensor_info(*read).kind == TensorKind::Parameter)
                && !call.reads.iter().any(|read| recording.tensor_info(*read).is_gradient)
        });
        if has_gradient_port && forward_of(recording, program).is_none() && !has_own_forward {
            errors.push(format!("程序 {} 有梯度输入，但没读任何 forward 的 stash", recording.programs[program].name));
        }
    }

    // 算出来却没人用的梯度。
    let all_outputs: HashSet<Tensor> = (0..recording.programs.len()).flat_map(|program| output_storages(recording, program, None)).collect();
    for (index, value) in recording.tensors.iter().enumerate() {
        let id = Tensor(index);
        if value.is_gradient && value.view.is_none() && value.kind == TensorKind::Activation
            && !read_storages.contains(&id) && !all_outputs.contains(&id)
        {
            errors.push(format!("梯度 {} 没有被任何调用读到", value.name));
        }
    }

    // 异步 stream：默认 stream 上的调用读了 async 调用写的张量，而它之前没有 wait 那个 handle → 竞争（CUDA 里两条 stream
    // 之间没有同步）。反过来 async 调用读默认 stream 的张量不需要 wait：它读的是发出点之前已经写好的张量。
    // 等到一个 handle 也等到了同一条 stream 上更早发出的 handle（stream 内按顺序执行）。没有调用的 handle（例如组只有
    // 一个 rank、通信没有发射）不算发出。程序结束时还没 wait 的 handle 记一条警告（下一个程序看不到这段通信是否结束）。
    for program in 0..recording.programs.len() {
        let mut pending_writer: HashMap<Tensor, (usize, String)> = HashMap::new();
        let mut waited: HashSet<usize> = HashSet::new();
        let mut issued: Vec<(usize, String)> = Vec::new();
        for call in recording.calls.iter().filter(|call| call.program_index == program) {
            if let CallKind::Wait { handle_id } = call.kind {
                // 同一条 stream 上的调用按发出顺序执行：等到一个 handle，也就等到了这条 stream 上更早发出的 handle。
                if let Some((_, stream)) = issued.iter().find(|(issued_id, _)| *issued_id == handle_id) {
                    let stream = stream.clone();
                    waited.extend(issued.iter().filter(|(issued_id, issued_stream)| *issued_id <= handle_id && *issued_stream == stream)
                        .map(|(issued_id, _)| *issued_id));
                }
                continue;
            }
            match async_scope_of(call) {
                None => {
                    for read in &call.reads {
                        let storage = recording.storage_of(*read);
                        if let Some((handle_id, stream)) = pending_writer.get(&storage) {
                            if !waited.contains(handle_id) {
                                errors.push(format!("程序 {} 的 {}（默认 stream）读了 {}，它由 stream {stream} 上的 async 调用写（handle #{handle_id}），\
                                    之前没有 wait 这个 handle", recording.programs[program].name, describe_call_name(call),
                                    recording.tensor_info(storage).name));
                            }
                        }
                    }
                    for written in &call.writes {
                        pending_writer.remove(&recording.storage_of(*written));
                    }
                }
                Some((handle_id, stream)) => {
                    if !issued.iter().any(|(issued_id, _)| *issued_id == handle_id) {
                        issued.push((handle_id, stream.to_string()));
                    }
                    for written in &call.writes {
                        pending_writer.insert(recording.storage_of(*written), (handle_id, stream.to_string()));
                    }
                }
            }
        }
        for (handle_id, stream) in issued.iter().filter(|(handle_id, _)| !waited.contains(handle_id)) {
            warnings.push(format!("程序 {} 结束时 stream {stream} 上的 handle #{handle_id} 还没有 wait", recording.programs[program].name));
        }
    }

    // stash 里没被读的张量。
    for program in 0..recording.programs.len() {
        for storage in output_storages(recording, program, Some("stash")) {
            if !read_by_other_program.contains(&storage) {
                warnings.push(format!("{} 的 stash 里有 {}，但 backward 没读它", recording.programs[program].name, recording.tensor_info(storage).name));
            }
        }
    }
    CheckResult { errors, warnings }
}

/// 调用的名字带层号（不带程序名）。
pub fn describe_call_name(call: &RecordedCall) -> String {
    let in_layer = match call.layer_index {
        Some(layer) => format!("layers.{layer}.{}", call.name),
        None => call.name.clone(),
    };
    match call.micro_batch_index {
        Some(micro_batch_index) => format!("micro_batch.{micro_batch_index}.{in_layer}"),
        None => in_layer,
    }
}

// ───────────────────────── 内存 ─────────────────────────

pub fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}
pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// 内存时间线对这个程序是否可靠（规则见模块注释）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryAccuracy {
    /// 顺序程序：录制顺序就是执行顺序，峰值可靠。
    Reliable,
    /// 程序里有时间线没建模的结构，峰值只是近似。每条原因说明一种结构和它怎么偏。
    Approximate { reasons: Vec<String> },
}

impl fmt::Display for MemoryAccuracy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryAccuracy::Reliable => write!(formatter, "可靠（顺序程序，或按 stream 排时间）"),
            MemoryAccuracy::Approximate { reasons } => write!(formatter, "近似：{}", reasons.join("；")),
        }
    }
}

/// 看程序里有没有时间线没建模的结构：`dsl::when`、`dsl::select`、`dsl::per_rank`、`dsl::start_async`。
pub fn memory_accuracy(recording: &Recording, program: usize) -> MemoryAccuracy {
    let calls: Vec<_> = recording.calls.iter().filter(|call| call.program_index == program).collect();
    let has_when = calls.iter().any(|call| !call.predicates.is_empty());
    let has_select = calls.iter()
        .flat_map(|call| call.reads.iter().chain(&call.writes))
        .any(|value| passes_through_select(recording, *value));
    let has_per_rank = calls.iter().any(|call| call.scopes.iter().any(|scope| matches!(scope, Scope::Rank { .. })));
    let has_async = calls.iter().any(|call| async_scope_of(call).is_some());
    let mut reasons = Vec::new();
    if has_when {
        reasons.push("含 dsl::when：互斥分支的调用都排进时间线，两个分支的张量同时计入".to_string());
    }
    if has_select {
        reasons.push("含 dsl::select：汇合张量的存储只沿 when_true 一侧找，when_false 一侧的张量在汇合后不计".to_string());
    }
    if has_per_rank {
        reasons.push("含 dsl::per_rank：各 rank 的调用排在同一条时间线上，不是单块 GPU 的内存".to_string());
    }
    if has_async {
        reasons.push("含 dsl::start_async：async stream 的调用按录制顺序排在计算中间，与计算同时活着的张量没有叠加；用 scheduled_memory".to_string());
    }
    if reasons.is_empty() { MemoryAccuracy::Reliable } else { MemoryAccuracy::Approximate { reasons } }
}

/// 按时间的内存账对这个程序是否可靠：不再依赖录制顺序，async 的原因不适用；`dsl::when`、`dsl::select`、
/// `dsl::per_rank`（各 rank 的张量叠在一起）与顺序无关，原因照旧。
fn scheduled_memory_accuracy(recording: &Recording, program: usize) -> MemoryAccuracy {
    match memory_accuracy(recording, program) {
        MemoryAccuracy::Reliable => MemoryAccuracy::Reliable,
        MemoryAccuracy::Approximate { reasons } => {
            let kept: Vec<String> = reasons.into_iter()
                .filter(|reason| !reason.starts_with("含 dsl::start_async"))
                .collect();
            if kept.is_empty() { MemoryAccuracy::Reliable } else { MemoryAccuracy::Approximate { reasons: kept } }
        }
    }
}

impl MemoryAccuracy {
    fn with_unknown_sizes(self, unknown: &[String]) -> Self {
        if unknown.is_empty() {
            return self;
        }
        let mut reasons = match self {
            MemoryAccuracy::Reliable => Vec::new(),
            MemoryAccuracy::Approximate { reasons } => reasons,
        };
        reasons.push(format!("{} 个张量的行数在这个批次上没有给，没有计入：{}", unknown.len(), unknown.join("、")));
        MemoryAccuracy::Approximate { reasons }
    }
}

/// 这个张量本身或它底下的某层视图是不是 select 的汇合张量。
fn passes_through_select(recording: &Recording, id: Tensor) -> bool {
    match &recording.tensor_info(id).view {
        None => false,
        Some(View::Select { .. }) => true,
        Some(View::Part { base }) | Some(View::Alias { base }) | Some(View::WithRows { base, .. }) => passes_through_select(recording, *base),
    }
}

pub struct ProgramMemory {
    /// 这个结果是否可靠：程序含 when / select / per_rank / start_async 时是近似，原因列在里面。
    pub accuracy: MemoryAccuracy,
    pub peak: u64,
    /// 峰值所在调用在 `recording.calls` 里的下标。
    pub peak_call: usize,
    /// 峰值时刻在用的存储，(名字, 字节, 是否来自别的程序)。
    pub live_at_peak: Vec<(String, u64, bool)>,
}

/// 一个程序自己的时间线：本程序分配的张量在写它的调用处分配，在最后一个读它（或读它的视图）的调用之后释放；
/// 交给后续程序的张量活到程序结束；从别的程序来的张量（stash、端口）从开始活到最后一次读。常驻的张量不在这里算。
/// 只对顺序程序可靠，见模块注释和结果里的 `accuracy`。
pub fn program_memory(recording: &Recording, program: usize, batch: &IterationBatch) -> ProgramMemory {
    let timeline = usage_timeline(recording, program, batch);
    let (peak_position, _) = timeline.usage.iter().copied().enumerate().max_by_key(|(_, bytes)| *bytes).unwrap();
    memory_at(recording, program, &timeline, peak_position)
}

/// 同 [`program_memory`] 的时间线，但峰值只在第 layer_index 层的调用里找（例如看 FSDP prefetch 时层内同时活着几层的完整权重；
/// 整个程序的峰值可能在层外，例如 lm_head 的 logits）。
pub fn layer_memory(recording: &Recording, program: usize, layer_index: usize, batch: &IterationBatch) -> ProgramMemory {
    let timeline = usage_timeline(recording, program, batch);
    let (peak_position, _) = timeline.usage.iter().copied().enumerate()
        .filter(|(position, _)| recording.calls[timeline.calls[*position]].layer_index == Some(layer_index))
        .max_by_key(|(_, bytes)| *bytes)
        .unwrap_or_else(|| panic!("程序 {} 里没有第 {layer_index} 层的调用", recording.programs[program].name));
    memory_at(recording, program, &timeline, peak_position)
}

/// 调用 call_index（`recording.calls` 的下标）处在用的存储，(名字, 字节, 是否来自别的程序)，按字节从大到小。
pub fn live_at_call(recording: &Recording, program: usize, call_index: usize, batch: &IterationBatch) -> Vec<(String, u64, bool)> {
    let timeline = usage_timeline(recording, program, batch);
    let position = timeline.calls.iter().position(|index| *index == call_index).expect("调用不在这个程序里");
    memory_at(recording, program, &timeline, position).live_at_peak
}

struct UsageTimeline {
    /// 本程序的调用在 `recording.calls` 里的下标，按录制顺序。
    calls: Vec<usize>,
    start: HashMap<Tensor, usize>,
    end: HashMap<Tensor, usize>,
    bytes: HashMap<Tensor, u64>,
    /// 行数不知道的张量，不在上面三张表里。
    unknown: Vec<String>,
    /// 每个调用处在用的字节。
    usage: Vec<u64>,
}

/// An operand of a call whose row count is another number on the batch the op runs on.
pub struct RowMismatch {
    pub operand: Tensor,
    pub tensor_rows: u32,
    pub op_rows: u32,
}

/// The operands whose rows the op does not launch. A count the op's own batch does not have is not compared.
pub fn row_mismatches(recording: &Recording, call: &RecordedCall, batch: &IterationBatch) -> Vec<RowMismatch> {
    let Some(op_batch) = batch.find_at_path(&call.batch_path) else { return Vec::new() };
    let operands: BTreeSet<Tensor> = call.reads.iter().chain(&call.writes).copied().collect();
    operands.into_iter().filter_map(|operand| {
        let info = recording.tensor_info(operand);
        let rows = info.shape.first().filter(|extent| matches!(extent, Extent::BatchRowsOn(..)) && info.kind != TensorKind::RequestState)?;
        let (tensor_rows, op_rows) = (rows.resolve(batch)?, op_batch.find_row_count(rows.row_count_source())?);
        (tensor_rows != op_rows).then_some(RowMismatch { operand, tensor_rows, op_rows })
    }).collect()
}

/// How the calls of one program use one storage, resident ones included.
pub struct StorageUse {
    pub storage: Tensor,
    /// The other names the program reads or writes it by: views, and the select results that are this storage.
    pub aliases: BTreeSet<Tensor>,
    /// The first call that touches it only reads it, so something outside the program wrote it.
    pub is_read_first: bool,
    /// Every position in the program's calls that touches it, in recorded order.
    pub calls: Vec<usize>,
    /// The positions that write it; the second and later ones write it in place.
    pub writes: Vec<usize>,
    /// The last position that touches it on each stream (None: the default one).
    pub last_use: BTreeMap<Option<String>, usize>,
}

/// Every storage these calls touch, by first touch. Each call comes with its position. `storage_of`: the name a
/// tensor goes by and its storage, or None for one to leave out.
pub fn storage_uses<'a>(calls: impl IntoIterator<Item = (usize, &'a RecordedCall)>, storage_of: impl Fn(Tensor) -> Option<(Tensor, Tensor)>) -> Vec<StorageUse> {
    let mut uses: Vec<StorageUse> = Vec::new();
    let mut index: HashMap<Tensor, usize> = HashMap::new();
    for (position, call) in calls {
        let stream = async_scope_of(call).map(|(_, stream)| stream.to_string());
        for (tensor, is_write) in call.reads.iter().map(|read| (*read, false)).chain(call.writes.iter().map(|written| (*written, true))) {
            let Some((tensor, storage)) = storage_of(tensor) else { continue };
            let slot = *index.entry(storage).or_insert_with(|| {
                uses.push(StorageUse { storage, aliases: BTreeSet::new(), is_read_first: !is_write, calls: Vec::new(), writes: Vec::new(), last_use: BTreeMap::new() });
                uses.len() - 1
            });
            if tensor != storage {
                uses[slot].aliases.insert(tensor);
            }
            if uses[slot].calls.last() != Some(&position) {
                uses[slot].calls.push(position);
            }
            if is_write && uses[slot].writes.last() != Some(&position) {
                uses[slot].writes.push(position);
            }
            uses[slot].last_use.insert(stream.clone(), position);
        }
    }
    uses
}

fn usage_timeline(recording: &Recording, program: usize, batch: &IterationBatch) -> UsageTimeline {
    let calls: Vec<usize> = (0..recording.calls.len()).filter(|index| recording.calls[*index].program_index == program).collect();
    let mut start: HashMap<Tensor, usize> = HashMap::new();
    let mut end: HashMap<Tensor, usize> = HashMap::new();
    let program_calls = recording.calls.iter().filter(|call| call.program_index == program).enumerate();
    for usage in storage_uses(program_calls, |tensor| Some((tensor, recording.storage_of(tensor)))) {
        if matches!(recording.tensor_info(usage.storage).kind, TensorKind::Activation | TensorKind::InputPort) {
            start.insert(usage.storage, if usage.is_read_first { 0 } else { usage.writes[0] });
            end.insert(usage.storage, *usage.last_use.values().max().unwrap());
        }
    }
    for storage in output_storages(recording, program, None) {
        if start.contains_key(&storage) {
            end.insert(storage, calls.len() - 1);
        }
    }
    let (bytes, unknown) = known_bytes(recording, start.keys(), batch);
    start.retain(|storage, _| bytes.contains_key(storage));
    let mut usage = vec![0u64; calls.len()];
    for (storage, first) in &start {
        for position in *first..=end[storage] {
            usage[position] += bytes[storage];
        }
    }
    UsageTimeline { calls, start, end, bytes, unknown, usage }
}

fn memory_at(recording: &Recording, program: usize, timeline: &UsageTimeline, position: usize) -> ProgramMemory {
    let mut live: Vec<(String, u64, bool)> = timeline.start
        .iter()
        .filter(|(storage, first)| **first <= position && timeline.end[*storage] >= position)
        .map(|(storage, _)| {
            let value = recording.tensor_info(*storage);
            (value.name.clone(), timeline.bytes[storage], value.program_index != Some(program))
        })
        .collect();
    live.sort_by(|first, second| second.1.cmp(&first.1).then(first.0.cmp(&second.0)));
    ProgramMemory { accuracy: memory_accuracy(recording, program).with_unknown_sizes(&timeline.unknown), peak: timeline.usage[position], peak_call: timeline.calls[position], live_at_peak: live }
}

// ───────────────────────── 按时间的内存账 ─────────────────────────

/// 按时间的内存峰值。
pub struct ScheduledMemory {
    /// 由 schedule 得出：可靠（`dsl::when` / `dsl::select` 的原因照旧）。
    pub accuracy: MemoryAccuracy,
    pub peak: u64,
    pub peak_time_ms: f64,
    /// 峰值时刻在跑的调用（优先默认 stream；`recording.calls` 的下标）。
    pub peak_call: usize,
    /// 峰值时刻在用的存储，(名字, 字节, 是否来自别的程序)，按字节从大到小（同 [`live_at_call`]）。
    pub live_at_peak: Vec<(String, u64, bool)>,
}

/// 每块存储的 [分配时刻, 释放时刻]：本程序写的张量在第一个写它的调用开始时分配；从别的程序来的张量（stash、端口）从
/// 程序开始就在；最后一个读或写它的调用（任一 stream）结束时释放；交给后续程序的张量活到程序结束。常驻的张量不在这里算。
struct ScheduledLifetimes {
    start: HashMap<Tensor, f64>,
    end: HashMap<Tensor, f64>,
    bytes: HashMap<Tensor, u64>,
    /// 行数不知道的张量，不在上面三张表里。
    unknown: Vec<String>,
}

fn scheduled_lifetimes(recording: &Recording, program: usize, batch: &IterationBatch, schedule: &ScheduleResult) -> ScheduledLifetimes {
    let mut start: HashMap<Tensor, f64> = HashMap::new();
    let mut end: HashMap<Tensor, f64> = HashMap::new();
    let tracked = |id: Tensor| {
        let value = recording.tensor_info(id);
        value.view.is_none() && matches!(value.kind, TensorKind::Activation | TensorKind::InputPort)
    };
    for scheduled in &schedule.calls {
        let call = &recording.calls[scheduled.call_index];
        assert_eq!(call.program_index, program, "schedule 不是这个程序的");
        for read in &call.reads {
            let storage = recording.storage_of(*read);
            if tracked(storage) {
                start.entry(storage).or_insert(0.0);
                let value_end = end.entry(storage).or_insert(scheduled.end_ms);
                *value_end = value_end.max(scheduled.end_ms);
            }
        }
        for written in &call.writes {
            let storage = recording.storage_of(*written);
            if tracked(storage) {
                start.entry(storage).or_insert(scheduled.start_ms);
                let value_end = end.entry(storage).or_insert(scheduled.end_ms);
                *value_end = value_end.max(scheduled.end_ms);
            }
        }
    }
    for storage in output_storages(recording, program, None) {
        if start.contains_key(&storage) {
            end.insert(storage, schedule.total_ms);
        }
    }
    let (bytes, unknown) = known_bytes(recording, start.keys(), batch);
    start.retain(|storage, _| bytes.contains_key(storage));
    ScheduledLifetimes { start, end, bytes, unknown }
}

/// 整个程序按时间的内存峰值。
pub fn scheduled_memory(recording: &Recording, program: usize, batch: &IterationBatch, schedule: &ScheduleResult) -> ScheduledMemory {
    scheduled_peak(recording, program, batch, schedule, (f64::NEG_INFINITY, f64::INFINITY))
}

/// 同 [`scheduled_memory`]，但峰值只在第 layer_index 层（train_step 里还要是第 micro_batch_index 个 micro-batch；不在
/// micro-batch 里的程序传 None）在默认 stream 上的调用从开始到结束的时间段里找（这层发出的通信可能排队到很久以后，不算进
/// 时间段）。
pub fn scheduled_layer_memory(recording: &Recording, program: usize, micro_batch_index: Option<usize>, layer_index: usize, batch: &IterationBatch,
    schedule: &ScheduleResult) -> ScheduledMemory {
    let layer_calls: Vec<_> = schedule.calls.iter()
        .filter(|scheduled| {
            let call = &recording.calls[scheduled.call_index];
            scheduled.stream_index == 0 && call.layer_index == Some(layer_index) && call.micro_batch_index == micro_batch_index
        })
        .collect();
    assert!(!layer_calls.is_empty(), "程序 {} 里没有第 {layer_index} 层的调用", recording.programs[program].name);
    let window_start = layer_calls.iter().map(|scheduled| scheduled.start_ms).fold(f64::INFINITY, f64::min);
    let window_end = layer_calls.iter().map(|scheduled| scheduled.end_ms).fold(f64::NEG_INFINITY, f64::max);
    scheduled_peak(recording, program, batch, schedule, (window_start, window_end))
}

/// 同 [`scheduled_memory`]，但峰值只在 [start_ms, end_ms) 里找（例如分块 cross entropy 那一段）。
pub fn scheduled_memory_in_window(recording: &Recording, program: usize, batch: &IterationBatch, schedule: &ScheduleResult, start_ms: f64, end_ms: f64)
    -> ScheduledMemory {
    scheduled_peak(recording, program, batch, schedule, (start_ms, end_ms))
}

/// 扫一遍分配 / 释放事件，在 window 里找峰值。同一时刻先释放（区间 [分配, 释放) 在这一刻结束的），再分配，再看峰值，
/// 最后释放零长度的张量（生产和最后一次使用都是零时长调用的张量，只在这一刻计入）。
fn scheduled_peak(recording: &Recording, program: usize, batch: &IterationBatch, schedule: &ScheduleResult, window: (f64, f64)) -> ScheduledMemory {
    const FREE: u8 = 0;
    const ALLOCATE: u8 = 1;
    const FREE_ZERO_LENGTH: u8 = 2;
    let lifetimes = scheduled_lifetimes(recording, program, batch, schedule);
    let mut events: Vec<(f64, u8, u64)> = Vec::new();
    for (storage, value_start) in &lifetimes.start {
        let value_end = lifetimes.end[storage];
        let bytes = lifetimes.bytes[storage];
        events.push((*value_start, ALLOCATE, bytes));
        events.push((value_end, if value_end > *value_start { FREE } else { FREE_ZERO_LENGTH }, bytes));
    }
    events.sort_by(|first, second| first.0.total_cmp(&second.0).then(first.1.cmp(&second.1)));
    let (mut usage, mut peak, mut peak_time_ms) = (0u64, 0u64, None);
    let mut position = 0;
    while position < events.len() {
        let time = events[position].0;
        while position < events.len() && events[position].0 == time && events[position].1 == FREE {
            usage -= events[position].2;
            position += 1;
        }
        while position < events.len() && events[position].0 == time && events[position].1 == ALLOCATE {
            usage += events[position].2;
            position += 1;
        }
        let in_window = time >= window.0 && (time < window.1 || (time == window.1 && window.0 == window.1));
        if in_window && (peak_time_ms.is_none() || usage > peak) {
            peak = usage;
            peak_time_ms = Some(time);
        }
        while position < events.len() && events[position].0 == time && events[position].1 == FREE_ZERO_LENGTH {
            usage -= events[position].2;
            position += 1;
        }
    }
    // 窗口里没有任何分配事件：取窗口开始时的占用。
    let peak_time_ms = peak_time_ms.unwrap_or(window.0.max(0.0));
    let mut live_at_peak: Vec<(String, u64, bool)> = lifetimes.start.iter()
        .filter(|(storage, value_start)| {
            let value_end = lifetimes.end[*storage];
            **value_start <= peak_time_ms && (value_end > peak_time_ms || (value_end == **value_start && value_end == peak_time_ms))
        })
        .map(|(storage, _)| {
            let value = recording.tensor_info(*storage);
            (value.name.clone(), lifetimes.bytes[storage], value.program_index != Some(program))
        })
        .collect();
    live_at_peak.sort_by(|first, second| second.1.cmp(&first.1).then(first.0.cmp(&second.0)));
    let peak = live_at_peak.iter().map(|(_, bytes, _)| bytes).sum();
    let running_at = |scheduled: &&crate::unison::compile::ScheduledCall| scheduled.start_ms <= peak_time_ms && peak_time_ms < scheduled.end_ms;
    let peak_call = schedule.calls.iter().filter(running_at).find(|scheduled| scheduled.stream_index == 0)
        .or_else(|| schedule.calls.iter().find(running_at))
        .or_else(|| schedule.calls.iter().rev().find(|scheduled| scheduled.start_ms <= peak_time_ms))
        .map(|scheduled| scheduled.call_index)
        .unwrap_or(schedule.calls[0].call_index);
    ScheduledMemory { accuracy: scheduled_memory_accuracy(recording, program).with_unknown_sizes(&lifetimes.unknown), peak, peak_time_ms, peak_call, live_at_peak }
}

/// 按时间的激活内存曲线（时间线的 counter 用）：每个有分配 / 释放的时刻之后的占用（字节），按时间排。常驻的张量不在里面。
/// 规则同 [`scheduled_memory`]：同一时刻先释放、再分配，记一个点；零长度的张量（只在这一刻活着）释放之后再记一个点。
/// 行数不知道的张量不在曲线里，[`scheduled_memory`] 的 accuracy 列出它们。
pub fn scheduled_memory_curve(recording: &Recording, program: usize, batch: &IterationBatch, schedule: &ScheduleResult) -> Vec<(f64, u64)> {
    const FREE: u8 = 0;
    const ALLOCATE: u8 = 1;
    const FREE_ZERO_LENGTH: u8 = 2;
    let lifetimes = scheduled_lifetimes(recording, program, batch, schedule);
    let mut events: Vec<(f64, u8, u64)> = Vec::new();
    for (storage, value_start) in &lifetimes.start {
        let value_end = lifetimes.end[storage];
        let bytes = lifetimes.bytes[storage];
        events.push((*value_start, ALLOCATE, bytes));
        events.push((value_end, if value_end > *value_start { FREE } else { FREE_ZERO_LENGTH }, bytes));
    }
    events.sort_by(|first, second| first.0.total_cmp(&second.0).then(first.1.cmp(&second.1)));
    let mut curve = Vec::new();
    let mut usage = 0u64;
    let mut position = 0;
    while position < events.len() {
        let time = events[position].0;
        while position < events.len() && events[position].0 == time && events[position].1 != FREE_ZERO_LENGTH {
            match events[position].1 {
                FREE => usage -= events[position].2,
                _ => usage += events[position].2,
            }
            position += 1;
        }
        curve.push((time, usage));
        let mut freed_zero_length = false;
        while position < events.len() && events[position].0 == time && events[position].1 == FREE_ZERO_LENGTH {
            usage -= events[position].2;
            freed_zero_length = true;
            position += 1;
        }
        if freed_zero_length {
            curve.push((time, usage));
        }
    }
    curve
}

/// 一组张量实际占用的存储字节（视图按底层存储算，同一存储只算一次）。有一个行数不知道就是 None。
pub fn storage_bytes(recording: &Recording, values: &[Tensor], batch: &IterationBatch) -> Option<u64> {
    let storages: BTreeSet<Tensor> = values.iter().map(|value| recording.storage_of(*value)).collect();
    storages.iter().map(|storage| value_bytes(recording.tensor_info(*storage), batch)).sum()
}

pub fn describe_call(recording: &Recording, call_index: usize) -> String {
    let call = &recording.calls[call_index];
    format!("{} {}", recording.programs[call.program_index].name, describe_call_name(call))
}

fn mib_or_unknown(bytes: Option<u64>) -> String {
    bytes.map_or_else(|| "未知".to_string(), |bytes| format!("{:.2}", mib(bytes)))
}

/// 某层 stash 的明细：每块存储、字节、backward 里第一个读它的调用。
pub fn print_layer_stash(recording: &Recording, values: &[Tensor], backward_program: usize, batch: &IterationBatch) {
    let mut seen = BTreeSet::new();
    for value in values {
        let storage = recording.storage_of(*value);
        if !seen.insert(storage) {
            continue;
        }
        let info = recording.tensor_info(storage);
        let first_reader = (0..recording.calls.len())
            .find(|index| recording.calls[*index].program_index == backward_program
                && recording.calls[*index].reads.iter().any(|read| recording.storage_of(*read) == storage))
            .map(|index| describe_call(recording, index))
            .unwrap_or_else(|| "（没有）".to_string());
        let shape: Vec<String> = info.shape.iter().map(Extent::label).collect();
        let via_view = if storage != *value { format!("（经视图 {}）", strip_layer_prefix(&recording.tensor_info(*value).name)) } else { String::new() };
        println!("    {:<30} [{:>8}] {:<5} {:>7} MiB  首个读者 {}{}", strip_layer_prefix(&info.name), shape.join(", "),
            format!("{:?}", info.dtype), mib_or_unknown(value_bytes(info, batch)), first_reader, via_view);
    }
    println!("    {:<30} {:>27} MiB", "合计", mib_or_unknown(storage_bytes(recording, values, batch)));
}

/// 常驻字节 [参数, 梯度缓冲, optimizer 状态]：这组程序读写到的（按各自实际 shape，切分后的只算本 rank 那一片）。
pub fn resident_bytes(recording: &Recording, programs: &[usize]) -> [u64; 3] {
    let resident: BTreeSet<Tensor> = recording.calls.iter().filter(|call| programs.contains(&call.program_index))
        .flat_map(|call| call.reads.iter().chain(&call.writes).copied()).collect();
    let mut totals = [0u64; 3];
    for value in resident {
        let info = recording.tensor_info(value);
        let slot = match info.kind {
            TensorKind::Parameter => 0,
            TensorKind::ParameterGradient { .. } => 1,
            TensorKind::OptimizerState => 2,
            _ => continue,
        };
        totals[slot] += info.fixed_element_count() * u64::from(info.dtype.size_bytes());
    }
    totals
}

/// 参数个数：被这组程序读到的参数。
pub fn parameter_count(recording: &Recording, programs: &[usize]) -> u64 {
    let parameters: BTreeSet<Tensor> = recording.calls.iter()
        .filter(|call| programs.contains(&call.program_index))
        .flat_map(|call| call.reads.iter().copied())
        .filter(|read| recording.tensor_info(*read).kind == TensorKind::Parameter)
        .collect();
    parameters.iter().map(|parameter| recording.tensor_info(*parameter).fixed_element_count()).sum()
}

/// 原型的一致性检查测试：一个迷你层 input → rms_norm → gemm，backward 由测试写，有的故意写错。
#[cfg(test)]
mod tests {
    use super::check;
    use crate::timing::bridge::DType;
    use crate::timing::Dim;
    use crate::unison::batch::RowCountSource;
    use crate::unison::dsl::{self, program, Extent, Tensor};
    use crate::unison::op::{self, GemmOutput};

    struct Tiny {
        norm_weight: Tensor,
        weight: Tensor,
        input: Tensor,
        rstd: Tensor,
        normed: Tensor,
        output: Tensor,
    }

    fn rows_by(width: u32) -> Vec<Extent> {
        vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(width))]
    }

    #[program("forward")]
    fn tiny_forward(norm_weight: Tensor, weight: Tensor) -> Tiny {
        let input = dsl::input_port("input", rows_by(4096), DType::Bf16, false);
        let (normed, rstd) = op::rms_norm_with_rstd("norm", input, norm_weight);
        let output = op::gemm("proj", normed, weight.transposed(), GemmOutput::New);
        dsl::output_port("stash", vec![input, rstd, normed]);
        Tiny { norm_weight, weight, input, rstd, normed, output }
    }

    #[program("backward")]
    fn tiny_backward(tiny: &Tiny, body: impl FnOnce(&Tiny, Tensor)) {
        let output_grad = dsl::input_port("output_grad", rows_by(8), DType::Bf16, true);
        body(tiny, output_grad);
    }

    fn errors_of(body: impl FnOnce(&Tiny, Tensor)) -> Vec<String> {
        let recording = dsl::record("NVIDIA H200", || {
            let norm_weight = dsl::parameter("norm.weight", vec![Dim::lit(4096)], DType::Bf16);
            let weight = dsl::parameter("proj.weight", vec![Dim::lit(8), Dim::lit(4096)], DType::Bf16);
            let tiny = tiny_forward(norm_weight, weight);
            tiny_backward(&tiny, body);
        });
        check(&recording).errors
    }

    fn dgrad(tiny: &Tiny, output_grad: Tensor) -> Tensor {
        op::gemm("proj.dgrad", output_grad, tiny.weight, GemmOutput::New)
    }
    fn wgrad(tiny: &Tiny, output_grad: Tensor) {
        op::gemm("proj.wgrad", output_grad.transposed(), tiny.normed, GemmOutput::AccumulateInto(dsl::parameter_gradient_buffer(tiny.weight)));
    }
    fn norm_backward(tiny: &Tiny, normed_grad: Tensor) -> Tensor {
        op::rms_norm_backward("norm.backward", normed_grad, tiny.input, tiny.rstd, tiny.norm_weight, dsl::parameter_gradient_buffer(tiny.norm_weight))
    }

    #[test]
    fn correct_backward_passes() {
        let errors = errors_of(|tiny, output_grad| {
            let normed_grad = dgrad(tiny, output_grad);
            wgrad(tiny, output_grad);
            let input_grad = norm_backward(tiny, normed_grad);
            dsl::output_port("input_grad", vec![input_grad]);
        });
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn missing_wgrad_is_reported() {
        let errors = errors_of(|tiny, output_grad| {
            let normed_grad = dgrad(tiny, output_grad);
            let input_grad = norm_backward(tiny, normed_grad);
            dsl::output_port("input_grad", vec![input_grad]);
        });
        assert!(errors.iter().any(|error| error.contains("proj.weight 有 0 次梯度写入")), "{errors:?}");
    }

    #[test]
    fn backward_without_stash_is_reported() {
        let errors = errors_of(|tiny, output_grad| {
            let normed_grad = dgrad(tiny, output_grad);
            dsl::output_port("normed_grad", vec![normed_grad]);
        });
        assert!(errors.iter().any(|error| error.contains("没读任何 forward 的 stash")), "{errors:?}");
    }

    #[test]
    fn unused_gradient_is_reported() {
        let errors = errors_of(|tiny, output_grad| {
            let normed_grad = dgrad(tiny, output_grad);
            wgrad(tiny, output_grad);
            norm_backward(tiny, normed_grad); // 算了输入梯度却没交出去
        });
        assert!(errors.iter().any(|error| error.contains("没有被任何调用读到")), "{errors:?}");
    }

    #[test]
    fn reading_unstashed_forward_value_is_reported() {
        let errors = errors_of(|tiny, output_grad| {
            let normed_grad = dgrad(tiny, output_grad);
            wgrad(tiny, output_grad);
            let input_grad = norm_backward(tiny, normed_grad);
            let misuse = op::elementwise("uses_forward_output", &[tiny.output, tiny.output], vec![Dim::lit(8)], DType::Bf16);
            dsl::output_port("input_grad", vec![input_grad, misuse]);
        });
        assert!(errors.iter().any(|error| error.contains("不在那个程序的输出端口里")), "{errors:?}");
    }

    // ───── 异步 stream：漏 wait 和按时间的内存账 ─────

    use super::{program_memory, scheduled_memory, MemoryAccuracy};
    use crate::timing::kernels::{ElementwiseSpec, SingleGemmSpec};
    use crate::timing::{BackendDefaults, LeafMetrics, PerfApiBridge};
    use crate::unison::batch::IterationBatch;
    use crate::unison::compile::{CompiledProgram, LayerFolding};
    use crate::unison::dsl::{AsyncStream, Recording};

    /// async stream 上算 communicated，默认 stream 上算 computed，再把两者合起来。wait_before_use 为假时漏了 wait。
    #[program("forward")]
    fn async_combine(wait_before_use: bool) {
        let input = dsl::input_port("input", rows_by(128), DType::Bf16, false);
        let weight = dsl::parameter("proj.weight", vec![Dim::lit(1024), Dim::lit(128)], DType::Bf16);
        let (handle, communicated) = dsl::start_async(AsyncStream::new("communication_stream"), || op::gemm("communication", input, weight.transposed(), GemmOutput::New));
        let computed = op::gemm("compute", input, weight.transposed(), GemmOutput::New);
        if wait_before_use {
            dsl::wait(handle);
        }
        let combined = op::elementwise("combine", &[communicated, computed], vec![Dim::lit(1024)], DType::Bf16);
        dsl::output_port("outputs", vec![combined]);
    }

    #[test]
    fn missing_wait_is_reported() {
        let missing = dsl::record("NVIDIA H200", || async_combine(false));
        let result = check(&missing);
        assert!(result.errors.iter().any(|error| error.contains("combine") && error.contains("communication.output") && error.contains("没有 wait")),
            "{:?}", result.errors);
        assert!(result.warnings.iter().any(|warning| warning.contains("还没有 wait")), "{:?}", result.warnings);
        let waited = dsl::record("NVIDIA H200", || async_combine(true));
        let result = check(&waited);
        assert!(result.errors.is_empty() && result.warnings.is_empty(), "{:?} {:?}", result.errors, result.warnings);
    }

    /// 两条 stream 各算两步：async 上 first → second，默认 stream 上 first → second，最后 wait。
    #[program("forward")]
    fn two_streams() {
        let input = dsl::input_port("input", rows_by(128), DType::Bf16, false);
        let narrow = dsl::parameter("narrow.weight", vec![Dim::lit(1024), Dim::lit(128)], DType::Bf16);
        let wide = dsl::parameter("wide.weight", vec![Dim::lit(1024), Dim::lit(1024)], DType::Bf16);
        let (handle, communicated) = dsl::start_async(AsyncStream::new("communication_stream"), || {
            let first = op::gemm("communication.first", input, narrow.transposed(), GemmOutput::New);
            op::gemm("communication.second", first, wide.transposed(), GemmOutput::New)
        });
        let first = op::gemm("compute.first", input, narrow.transposed(), GemmOutput::New);
        let computed = op::gemm("compute.second", first, wide.transposed(), GemmOutput::New);
        dsl::wait(handle);
        dsl::output_port("outputs", vec![communicated, computed]);
    }

    fn compile_forward(recording: &Recording) -> CompiledProgram {
        let backend_defaults = BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"]).kind::<ElementwiseSpec>(&["triton"]);
        CompiledProgram::build(recording, "forward", "test", LayerFolding::AdjacentIdentical, &backend_defaults, &PerfApiBridge::structure_only()).unwrap()
    }

    #[test]
    fn scheduled_memory_stacks_concurrent_values() {
        let recording = dsl::record("NVIDIA H200", two_streams);
        let compiled = compile_forward(&recording);
        let mut unit = LeafMetrics::ZERO;
        unit.m.time_ms = 1.0;
        let schedule = compiled.schedule_from_slots(&vec![unit; compiled.n_slots()]);
        let batch = IterationBatch { token_count: 16, padded_token_count: 16, request_count: 1, ..Default::default() };
        let tokens = 16u64;
        // 每 token：input 128·2 = 256 字节，每个 gemm 输出 1024·2 = 2048 字节。
        // 按录制顺序：async 的两步排在前面，communication.first 的输出在 compute.first 之前就释放，峰值在 compute.second：
        // communication.second + compute.first + compute.second = 3·2048。
        let sequential = program_memory(&recording, 0, &batch);
        assert_eq!(sequential.peak, 3 * 2048 * tokens);
        assert!(matches!(&sequential.accuracy, MemoryAccuracy::Approximate { reasons } if reasons.iter().any(|reason| reason.contains("start_async"))));
        // 按时间（每步 1 ms）：t = 1 时两条 stream 的 first 输出（各被自己的 second 读到 t = 2）和两个 second 的输出同时活着，
        // 正好比按顺序多出 async 一侧的 first：4·2048。
        let scheduled = scheduled_memory(&recording, 0, &batch, &schedule);
        assert_eq!(scheduled.peak, 4 * 2048 * tokens);
        assert!(scheduled.peak >= sequential.peak);
        assert_eq!(scheduled.peak_time_ms, 1.0);
        assert_eq!(scheduled.accuracy, MemoryAccuracy::Reliable);
        let names: Vec<&str> = scheduled.live_at_peak.iter().map(|(name, _, _)| name.as_str()).collect();
        assert_eq!(names.len(), 4);
        assert!(names.contains(&"communication.first.output") && names.contains(&"compute.first.output"), "{names:?}");
        // 通信很慢（每步 10 ms）：t = 1 时 input（还被 communication.first 读着，到 t = 10）、communication.first 的输出、
        // compute.first 的输出（被 compute.second 读到 t = 2）和 compute.second 的输出同时活着：256 + 3·2048。默认 stream 在
        // t = 2 算完，wait 空等到 t = 20。
        let mut slow = vec![unit; compiled.n_slots()];
        for (slot, metrics) in compiled.tree().slots.iter().zip(slow.iter_mut()) {
            if slot.name.contains("communication") {
                metrics.m.time_ms = 10.0;
            }
        }
        let slow_schedule = compiled.schedule_from_slots(&slow);
        assert_eq!(slow_schedule.total_ms, 20.0);
        assert!((slow_schedule.exposed_wait_ms - 18.0).abs() < 1e-9);
        assert_eq!(scheduled_memory(&recording, 0, &batch, &slow_schedule).peak, (256 + 3 * 2048) * tokens);
    }
}
