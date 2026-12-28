//! DSL 核心：张量与存储、程序与端口、调用记录。op 签名在 `unison::op` 下，用这里的原语录制。
//!
//! 录制状态放在 thread-local 里：`record(settings, || …)` 开始一次录制，组件和 op 函数不传 builder。
//! 程序用 `#[program(…)]` 写在方法上（见 `unison-derive`）。在 record 之外、或在程序之外录调用都会 panic。
//! 调用前缀：`op::` 发射 L1 kernel；`dsl::` 是这里的零成本原语。

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Debug;

pub use unison_derive::{program, Stash};

use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::{BatchPath, BatchPredicate, BatchStep, IterationBatch, RowCountSource};
use crate::unison::op::math::OpMath;
use crate::unison::op::OpDescription;

/// 录制里的一个张量：录制表（[`Recording::tensors`]）的下标。可以随意复制传递；shape、dtype 等只在表里存一份，
/// 因为 `define_parts`、视图和梯度标记会在创建之后修改它。模型代码用下面的方法查询，框架内部用 [`tensor_info`]。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Tensor(pub usize);

impl Tensor {
    pub fn shape(self) -> Vec<Extent> {
        with_recording(|recording| recording.tensor_info(self).shape.clone())
    }
    pub fn dtype(self) -> DType {
        with_recording(|recording| recording.tensor_info(self).dtype)
    }
    /// 最后一维（必须是常数）。
    pub fn last_dim(self) -> Dim {
        with_recording(|recording| recording.tensor_info(self).last_fixed_dimension().clone())
    }
    /// 元素个数（每一维都必须是常数，例如参数）。
    pub fn element_count(self) -> u64 {
        with_recording(|recording| recording.tensor_info(self).fixed_element_count())
    }
}

/// shape 的一维：每迭代变化的行数（符号），或带公式来源的常数。
///
/// A row dimension belongs to the batch in use where it was written. Making a tensor turns `BatchRows` into `BatchRowsOn`
/// that batch, and an op that copies a dimension from its input copies the batch with it.
#[derive(Clone, Eq, Debug)]
pub enum Extent {
    /// Rows of the batch in use here.
    BatchRows(RowCountSource),
    /// Rows of the batch at this path; the form in every recorded shape.
    BatchRowsOn(RowCountSource, BatchPath),
    Fixed(Dim),
}
/// Two row dimensions are equal when they name the same count, whichever batch it is taken from.
impl PartialEq for Extent {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Extent::Fixed(dim), Extent::Fixed(other)) => dim == other,
            (Extent::Fixed(_), _) | (_, Extent::Fixed(_)) => false,
            _ => self.row_count_source() == other.row_count_source(),
        }
    }
}
impl Extent {
    /// The size in this iteration, or None when the deployment did not give this row count.
    pub fn resolve(&self, batch: &IterationBatch) -> Option<u32> {
        match self {
            Extent::BatchRows(source) => batch.find_row_count(*source),
            Extent::BatchRowsOn(source, path) => batch.find_at_path(path)?.find_row_count(*source),
            Extent::Fixed(dim) => Some(dim.get()),
        }
    }
    /// Equal, and rows are taken from the same batch.
    pub fn same_on_every_batch(&self, other: &Extent) -> bool {
        let batch_path = |extent: &Extent| if let Extent::BatchRowsOn(_, path) = extent { Some(path.clone()) } else { None };
        self == other && batch_path(self) == batch_path(other)
    }

    fn on_batch_in_use(self, path: &BatchPath) -> Extent {
        match self {
            Extent::BatchRows(source) => Extent::BatchRowsOn(source, path.clone()),
            recorded => recorded,
        }
    }
    pub fn label(&self) -> String {
        match self {
            Extent::BatchRows(source) | Extent::BatchRowsOn(source, _) => format!("{source:?}"),
            Extent::Fixed(dim) => dim.get().to_string(),
        }
    }
    pub fn fixed(&self) -> &Dim {
        match self {
            Extent::Fixed(dim) => dim,
            Extent::BatchRows(source) | Extent::BatchRowsOn(source, _) => panic!("维度是每迭代的 {source:?}，不是常数"),
        }
    }
    pub fn row_count_source(&self) -> RowCountSource {
        match self {
            Extent::BatchRows(source) | Extent::BatchRowsOn(source, _) => *source,
            Extent::Fixed(dim) => panic!("维度是常数 {dim}，不是每迭代的行数"),
        }
    }
}
impl From<Dim> for Extent {
    fn from(dim: Dim) -> Self {
        Extent::Fixed(dim)
    }
}
impl From<RowCountSource> for Extent {
    fn from(source: RowCountSource) -> Self {
        Extent::BatchRows(source)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TensorKind {
    Activation,
    /// 程序的输入端口（token id、上一 stage 的激活、输出梯度）。
    InputPort,
    Parameter,
    /// 参数梯度缓冲（Megatron 的 main_grad，fp32）：常驻。
    ParameterGradient { parameter: Tensor },
    /// optimizer 状态：常驻。
    OptimizerState,
    /// 每个请求跨迭代保留的状态（KDA 的递推状态、卷积窗口）：常驻。
    RequestState,
}
impl TensorKind {
    /// 常驻的张量不属于任何程序，任何程序都能读写。
    pub fn is_resident(self) -> bool {
        matches!(self, TensorKind::Parameter | TensorKind::ParameterGradient { .. } | TensorKind::OptimizerState | TensorKind::RequestState)
    }
}

/// Which row of its base a [`View::WithRows`] starts at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FirstRow {
    /// The model does not say, and the rows may not be consecutive (the last token of each request).
    Unstated,
    Zero,
    /// After this many rows.
    After(Extent),
}

/// 视图：不分配存储，读视图等于读它底下的存储。
#[derive(Clone, Debug)]
pub enum View {
    /// 打包张量按名字取的一段。
    Part { base: Tensor },
    /// 同一块存储的另一个名字。
    Alias { base: Tensor },
    /// 同一块存储按另一种行数看（每个请求的最后一个 token、CUDA graph 补齐的行），不计价。
    WithRows { base: Tensor, first_row: FirstRow },
    /// 两个条件分支的汇合：谓词在 batch_path 那份批次上成立时是 when_true，否则是 when_false。
    Select { predicate: BatchPredicate, batch_path: BatchPath, when_true: Tensor, when_false: Tensor },
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<Extent>,
    pub dtype: DType,
    /// 参数在 checkpoint 里的 dtype，加载时转成 dtype；None 是没有写明要转换（两者相同，或这个模型还没查）。
    pub checkpoint_dtype: Option<DType>,
    pub kind: TensorKind,
    pub view: Option<View>,
    /// 打包张量最后一维的各段（名字, 宽度）。
    pub parts: Vec<(String, Dim)>,
    /// 是不是梯度：端口显式声明；op 的输出只要有一个输入是梯度就是梯度。
    pub is_gradient: bool,
    /// 由哪个程序产生；常驻的张量为 None。
    pub program_index: Option<usize>,
}
impl TensorInfo {
    pub fn row_count_source(&self) -> RowCountSource {
        self.shape[0].row_count_source()
    }
    pub fn last_fixed_dimension(&self) -> &Dim {
        self.shape.last().expect("标量没有最后一维").fixed()
    }
    pub fn part_width(&self, part: &str) -> &Dim {
        &self.parts.iter().find(|(name, _)| name == part).unwrap_or_else(|| panic!("{} 没有名为 {part} 的段", self.name)).1
    }
    /// 一个常数 shape 的张量的元素数（参数、optimizer 状态）。
    pub fn fixed_element_count(&self) -> u64 {
        self.shape.iter().map(|extent| u64::from(extent.fixed().get())).product()
    }
}

/// A buffer the engine allocates beside a tensor and hands on with it, such as the scales of a quantized one. No call names it as an
/// operand; it lives with the tensor, or until the next one attached to that tensor replaces it.
#[derive(Clone, Debug)]
pub struct AttachedBuffer {
    pub tensor: Tensor,
    pub name: String,
    /// The recorded call that writes it. None: it is loaded with the tensor.
    pub call: Option<usize>,
    /// None: not known.
    pub bytes_per_row: Option<u64>,
    /// The tensor's rows are rounded up to a multiple of this.
    pub row_multiple: u32,
}

/// 调用的种类。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CallKind {
    /// 发射 L1 kernel（或复用现有复合 L2 op 的一组 kernel）。
    Op,
    /// 恒等，不发射 kernel、不分配（Megatron 的 f 的 forward）。
    Identity,
    /// `dsl::wait`：默认（计算）stream 等 handle 的最后一个调用结束（CUDA 的 `cudaStreamWaitEvent`）。不发射 kernel、
    /// 不读写张量。
    Wait { handle_id: usize },
}

/// 调用所在的结构区域（由外到内）。`region_id` 是录制里区域实例的编号，同一个区域的调用编号相同。
#[derive(Clone, Debug, PartialEq)]
pub enum Scope {
    /// `dsl::per_rank` 的第 rank_index 个 rank：墙钟 = 最慢的 rank。
    Rank { region_id: usize, rank_index: u32 },
    /// `dsl::start_async` 的区域：调用跑在名为 stream 的 CUDA stream 上，不在默认（计算）stream 上。handle_id 和
    /// 区域编号共用一个计数器（层折叠的键按层内相对编号比较）。
    Async { handle_id: usize, stream: AsyncStream },
}

/// 一次录下来的调用。
pub struct RecordedCall {
    pub kind: CallKind,
    /// 层内的相对名字，如 "qkv_proj.gemm"。
    pub name: String,
    pub reads: Vec<Tensor>,
    pub writes: Vec<Tensor>,
    /// 发射的 op：config 和每迭代的 Input 表达式。Op 种类的调用一定有。
    pub op_description: Option<Box<dyn OpDescription>>,
    /// 算的是什么、常数是多少；只有导出读它。op 没说明的是 None。
    pub math: Option<OpMath>,
    /// What the blueprint may not copy from this call: (call name, how it differs from the engine). More than one only when the call
    /// was merged from several (`op::repeat`).
    pub approximations: Vec<(String, Approximation)>,
    /// Something the reader must know although the step is exact, e.g. which launch converts the dtype.
    pub note: Option<&'static str>,
    /// Set on the call [`own_rank`] or [`one_rank_for_all`] records.
    pub rank_choice: Option<RankChoice>,
    pub layer_index: Option<usize>,
    /// 所在 `dsl::in_micro_batch` 的 micro-batch 编号。
    pub micro_batch_index: Option<usize>,
    pub program_index: usize,
    pub scopes: Vec<Scope>,
    /// 所在 `dsl::when` 区域的谓词（含外层）和写 `when` 时用的批次：任何一个不成立的迭代里，这个调用写零。
    pub predicates: Vec<(BatchPredicate, BatchPath)>,
    /// 在 `dsl::include_cost_if(false, …)` 里时为假：slot 照样铸出、照样求值，但编成 `Scale{0}`，不计入总和。
    pub include_in_total: bool,
    /// 求值时用哪份批次：外面各层 `dsl::per_rank_with_local_batch` / [`on_batch`] 连成的路径。
    pub batch_path: BatchPath,
}

/// The outputs [`own_rank`] was given, by rank: the program goes on with the first rank's, rank r with `ranks[r]`.
#[derive(Clone, Debug)]
pub struct OwnOutputs {
    /// The rank regions the call was in, outermost first.
    pub enclosing_regions: Vec<usize>,
    pub ranks: Vec<Vec<Tensor>>,
}

/// What the first rank's tensors stand for when the program goes on outside a rank region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankChoice {
    /// Every rank goes on with its own tensors: rank 3 reads what rank 3 wrote.
    Own,
    /// One rank is priced in place of all of them.
    Representative,
}

/// 一个程序：独立编译出 cost tree 和内存时间线。程序之间只通过输出端口传张量。
#[derive(Clone, Debug)]
pub struct Program {
    pub name: String,
    /// 交给后续程序的张量：stash（forward → backward）和发送（PP 相邻 stage）。
    pub output_ports: Vec<(String, Vec<Tensor>)>,
}

/// 一段有几种实现的计算（[`variant`]）：部署选了哪条，还有哪些可选。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentVariant {
    pub segment: String,
    pub chosen: String,
    pub options: Vec<String>,
    pub program_index: usize,
    pub layer_index: Option<usize>,
}

/// How a recorded call differs from what the engine runs. Set on one call: by its op, or with [`Tensor::approximated`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Approximation {
    /// The engine runs this step as written; only its price is borrowed from another kernel, estimated or left out.
    PriceOnly(&'static str),
    /// The recording does not say what the engine runs here. Nobody can write the step from the blueprint.
    Undefined(&'static str),
}

/// Two element counts that only the batch can compare, checked on every evaluated iteration in which `predicates` hold.
#[derive(Clone, Debug, PartialEq)]
pub struct ElementCountCheck {
    pub name: String,
    pub program_index: usize,
    pub predicates: Vec<(BatchPredicate, BatchPath)>,
    pub shapes: [Vec<Extent>; 2],
}

/// 录制结果：所有张量、调用和程序。
pub struct Recording {
    /// 部署的 GPU：op 签名写进 L1 config 的 `gpu_name`。候选 backend 不在录制里，编译时由
    /// [`BackendDefaults`](crate::timing::BackendDefaults) 给。
    pub gpu_name: String,
    pub tensors: Vec<TensorInfo>,
    pub calls: Vec<RecordedCall>,
    pub programs: Vec<Program>,
    /// Row counts the deployment promises to give with every batch ([`provide_row_counts`]).
    pub provided_row_counts: BTreeSet<&'static str>,
    pub element_count_checks: Vec<ElementCountCheck>,
    current_program: Option<usize>,
    current_layer: Option<usize>,
    current_micro_batch: Option<usize>,
    current_scopes: Vec<Scope>,
    current_predicates: Vec<(BatchPredicate, BatchPath)>,
    excluded_depth: usize,
    current_batch_path: BatchPath,
    regions: usize,
    /// 每个 [`variant`] 段选了哪条，按录制次序。
    pub segment_variants: Vec<SegmentVariant>,
    /// Of every [`own_rank`]; other than the listing, nothing reads the later ranks' tensors.
    pub own_outputs: Vec<OwnOutputs>,
    pub attached_buffers: Vec<AttachedBuffer>,
    part_cache: HashMap<(Tensor, String), Tensor>,
    parameter_gradient_buffers: HashMap<Tensor, Tensor>,
}

impl Recording {
    pub fn tensor_info(&self, id: Tensor) -> &TensorInfo {
        &self.tensors[id.0]
    }
    /// A copy without what the ops say (config, Input), only their math: enough for the accounts of `report` and `listing`.
    pub(crate) fn without_ops(&self) -> Recording {
        let calls = self.calls.iter().map(|call| RecordedCall {
            kind: call.kind, name: call.name.clone(), reads: call.reads.clone(), writes: call.writes.clone(), op_description: None, math: call.math.clone(),
            approximations: call.approximations.clone(), note: call.note, rank_choice: call.rank_choice, layer_index: call.layer_index, micro_batch_index: call.micro_batch_index, program_index: call.program_index, scopes: call.scopes.clone(),
            predicates: call.predicates.clone(), include_in_total: call.include_in_total, batch_path: call.batch_path.clone(),
        }).collect();
        Recording {
            gpu_name: self.gpu_name.clone(), tensors: self.tensors.clone(), calls, programs: self.programs.clone(),
            current_program: None, current_layer: None, current_micro_batch: None, current_scopes: Vec::new(), current_predicates: Vec::new(),
            excluded_depth: 0, current_batch_path: Vec::new(), regions: self.regions, segment_variants: self.segment_variants.clone(), own_outputs: self.own_outputs.clone(), attached_buffers: self.attached_buffers.clone(),
            part_cache: HashMap::new(), parameter_gradient_buffers: HashMap::new(),
            element_count_checks: Vec::new(), provided_row_counts: self.provided_row_counts.clone(),
        }
    }
    /// What a view shows on this batch: its base, or the side of a select that `batch` takes. None for a storage.
    pub(crate) fn viewed_on(&self, id: Tensor, batch: &IterationBatch) -> Option<Tensor> {
        self.tensor_info(id).view.as_ref().map(|view| match view {
            View::Part { base } | View::Alias { base } | View::WithRows { base, .. } => *base,
            View::Select { predicate, batch_path, when_true, when_false } => if predicate.is_met(batch.at_path(batch_path)) { *when_true } else { *when_false },
        })
    }
    /// 视图底下真正占存储的张量。
    pub fn storage_of(&self, id: Tensor) -> Tensor {
        match &self.tensor_info(id).view {
            None => id,
            Some(View::Part { base }) | Some(View::Alias { base }) | Some(View::WithRows { base, .. }) => self.storage_of(*base),
            // 两个分支写不同的存储；汇合张量本身不分配，按 when_true 一侧计。
            Some(View::Select { when_true, .. }) => self.storage_of(*when_true),
        }
    }
    pub fn program_index(&self, name: &str) -> usize {
        self.programs.iter().position(|program| program.name == name).unwrap_or_else(|| panic!("没有程序 {name}"))
    }
}

// ───── 录制状态 ─────

thread_local! {
    static RECORDING: RefCell<Option<Recording>> = const { RefCell::new(None) };
}

/// 录制 region 里的一切，返回录制结果。`gpu_name` 是部署的 GPU。
pub fn record(gpu_name: &str, region: impl FnOnce()) -> Recording {
    /// Clears the recording when `region` panics, so the thread can record again.
    struct ClearOnExit;
    impl Drop for ClearOnExit {
        fn drop(&mut self) {
            RECORDING.with(|recording| recording.borrow_mut().take());
        }
    }
    RECORDING.with(|recording| {
        let mut slot = recording.borrow_mut();
        assert!(slot.is_none(), "record 不能嵌套");
        *slot = Some(Recording {
            gpu_name: gpu_name.to_string(),
            tensors: Vec::new(),
            calls: Vec::new(),
            programs: Vec::new(),
            provided_row_counts: BTreeSet::new(),
            element_count_checks: Vec::new(),
            current_program: None,
            current_layer: None,
            current_micro_batch: None,
            current_scopes: Vec::new(),
            current_predicates: Vec::new(),
            excluded_depth: 0,
            current_batch_path: Vec::new(),
            regions: 0,
            segment_variants: Vec::new(),
            own_outputs: Vec::new(),
            attached_buffers: Vec::new(),
            part_cache: HashMap::new(),
            parameter_gradient_buffers: HashMap::new(),
        });
    });
    let _clear = ClearOnExit;
    region();
    RECORDING.with(|recording| recording.borrow_mut().take().unwrap())
}

/// 在当前录制上做一件事。借用只持续这一次调用，不跨过用户代码。
fn with_recording<Output>(action: impl FnOnce(&mut Recording) -> Output) -> Output {
    RECORDING.with(|recording| action(recording.borrow_mut().as_mut().expect("不在 record 里")))
}

pub fn tensor_info(id: Tensor) -> TensorInfo {
    with_recording(|recording| recording.tensor_info(id).clone())
}

pub fn gpu_name() -> String {
    with_recording(|recording| recording.gpu_name.clone())
}

// ───── 程序与端口 ─────

/// 由 #[program] 展开调用。
pub fn begin_program(name: String) {
    with_recording(|recording| {
        assert!(recording.current_program.is_none(), "程序 {name} 开始时，上一个程序还没结束");
        recording.programs.push(Program { name, output_ports: Vec::new() });
        recording.current_program = Some(recording.programs.len() - 1);
    });
}
pub fn end_program() {
    with_recording(|recording| recording.current_program = None);
}

pub fn input_port(name: &str, shape: Vec<Extent>, dtype: DType, is_gradient: bool) -> Tensor {
    let id = new_tensor(name, shape, dtype, TensorKind::InputPort);
    with_recording(|recording| recording.tensors[id.0].is_gradient = is_gradient);
    id
}

pub fn output_port(name: &str, values: Vec<Tensor>) {
    with_recording(|recording| {
        let program = recording.current_program.expect("output_port 必须在程序里");
        recording.programs[program].output_ports.push((name.to_string(), values));
    });
}

/// forward 交给 backward 的东西。`#[derive(Stash)]` 按字段顺序生成 tensor_ids()。
pub trait Stash {
    fn tensor_ids(&self) -> Vec<Tensor>;
}
impl Stash for Tensor {
    fn tensor_ids(&self) -> Vec<Tensor> {
        vec![*self]
    }
}
impl<Inner: Stash> Stash for Option<Inner> {
    fn tensor_ids(&self) -> Vec<Tensor> {
        self.iter().flat_map(Stash::tensor_ids).collect()
    }
}
impl<Inner: Stash> Stash for Vec<Inner> {
    fn tensor_ids(&self) -> Vec<Tensor> {
        self.iter().flat_map(Stash::tensor_ids).collect()
    }
}
impl Stash for () {
    fn tensor_ids(&self) -> Vec<Tensor> {
        Vec::new()
    }
}
impl<First: Stash, Second: Stash> Stash for (First, Second) {
    fn tensor_ids(&self) -> Vec<Tensor> {
        [self.0.tensor_ids(), self.1.tensor_ids()].concat()
    }
}

// ───── 张量 ─────

fn new_tensor(name: &str, shape: Vec<Extent>, dtype: DType, kind: TensorKind) -> Tensor {
    with_recording(|recording| {
        let program_index = if kind.is_resident() { None } else { recording.current_program };
        let shape = shape.into_iter().map(|extent| extent.on_batch_in_use(&recording.current_batch_path)).collect();
        recording.tensors.push(TensorInfo { name: name.to_string(), shape, dtype, checkpoint_dtype: None, kind, view: None, parts: Vec::new(), is_gradient: false, program_index });
        Tensor(recording.tensors.len() - 1)
    })
}

pub fn parameter(name: &str, shape: Vec<Dim>, dtype: DType) -> Tensor {
    new_tensor(name, shape.into_iter().map(Extent::Fixed).collect(), dtype, TensorKind::Parameter)
}

/// 引擎里的 dtype 和 checkpoint 不同的参数：加载时从 checkpoint_dtype 转成 dtype。没核对过 checkpoint 的给 None。
pub fn parameter_converted_from(name: &str, shape: Vec<Dim>, dtype: DType, checkpoint_dtype: Option<DType>) -> Tensor {
    let id = parameter(name, shape, dtype);
    with_recording(|recording| recording.tensors[id.0].checkpoint_dtype = checkpoint_dtype);
    id
}

/// 参数的梯度缓冲（fp32，与参数同 shape），第一次用到时建立。
pub fn parameter_gradient_buffer(parameter: Tensor) -> Tensor {
    if let Some(buffer) = with_recording(|recording| recording.parameter_gradient_buffers.get(&parameter).copied()) {
        return buffer;
    }
    let parameter_info = tensor_info(parameter);
    let buffer = new_tensor(&format!("{}.main_grad", parameter_info.name), parameter_info.shape, DType::Fp32, TensorKind::ParameterGradient { parameter });
    with_recording(|recording| recording.parameter_gradient_buffers.insert(parameter, buffer));
    buffer
}

/// 每个请求的跨迭代状态。shape 的第一维是 `RowCountSource::Requests`。
pub fn request_state(name: &str, shape: Vec<Extent>, dtype: DType) -> Tensor {
    assert_eq!(shape.first(), Some(&Extent::BatchRows(RowCountSource::Requests)), "{name}: 请求状态的第一维应是 Requests");
    new_tensor(name, shape, dtype, TensorKind::RequestState)
}

/// 每个请求的状态占多少字节（第一维之外的元素数 × dtype）。
pub fn bytes_per_request(state: Tensor) -> u64 {
    let state_info = tensor_info(state);
    state_info.shape[1..].iter().map(|extent| u64::from(extent.fixed().get())).product::<u64>() * u64::from(state_info.dtype.size_bytes())
}

pub fn optimizer_state(name: &str, elements: Dim) -> Tensor {
    new_tensor(name, vec![Extent::Fixed(elements)], DType::Fp32, TensorKind::OptimizerState)
}

/// 给打包张量的最后一维的各段命名，之后可以用 part 按名字取。
pub fn define_parts(id: Tensor, parts: &[(&str, Dim)]) {
    with_recording(|recording| recording.tensors[id.0].parts = parts.iter().map(|(name, width)| (name.to_string(), width.clone())).collect());
}

/// 按名字取打包张量的一段（零成本视图）。
pub fn part(base: Tensor, part_name: &str) -> Tensor {
    if let Some(existing) = with_recording(|recording| recording.part_cache.get(&(base, part_name.to_string())).copied()) {
        return existing;
    }
    let base_info = tensor_info(base);
    let mut shape = base_info.shape.clone();
    *shape.last_mut().unwrap() = Extent::Fixed(base_info.part_width(part_name).clone());
    let id = new_tensor(&format!("{}.{part_name}", base_info.name), shape, base_info.dtype, base_info.kind);
    with_recording(|recording| {
        recording.tensors[id.0].view = Some(View::Part { base });
        recording.tensors[id.0].is_gradient = base_info.is_gradient;
        recording.part_cache.insert((base, part_name.to_string()), id);
    });
    id
}

/// 同一块存储的另一个名字（零成本视图），继承各段和"是不是梯度"。
pub fn alias(base: Tensor, local: &str) -> Tensor {
    let base_info = tensor_info(base);
    let id = new_tensor(&layer_qualified_name(local), base_info.shape, base_info.dtype, base_info.kind);
    with_recording(|recording| {
        recording.tensors[id.0].view = Some(View::Alias { base });
        recording.tensors[id.0].parts = base_info.parts;
        recording.tensors[id.0].is_gradient = base_info.is_gradient;
    });
    id
}

/// 同一块存储按另一种行数看（零成本视图，不计价）：lm_head 只取每个请求的最后一个 token（`RowCountSource::Requests`）；
/// CUDA graph 里补齐的行（`RowCountSource::PaddedTokens`）进出 graph 之外的 attention 时取真实行（`RowCountSource::Tokens`）。
pub fn view_with_rows(base: Tensor, row_count_source: RowCountSource, local: &str) -> Tensor {
    view_of_rows(base, row_count_source, FirstRow::Unstated, local)
}

/// The first rows of `base`: the decode rows, or the used part of a buffer.
pub fn view_leading_rows(base: Tensor, row_count_source: RowCountSource, local: &str) -> Tensor {
    view_of_rows(base, row_count_source, FirstRow::Zero, local)
}

/// The rows of `base` after its first `skipped` rows: the prefill rows, after the decode rows.
pub fn view_rows_after(base: Tensor, skipped: RowCountSource, row_count_source: RowCountSource, local: &str) -> Tensor {
    let skipped = with_recording(|recording| Extent::BatchRowsOn(skipped, recording.current_batch_path.clone()));
    view_of_rows(base, row_count_source, FirstRow::After(skipped), local)
}

fn view_of_rows(base: Tensor, row_count_source: RowCountSource, first_row: FirstRow, local: &str) -> Tensor {
    let base_info = tensor_info(base);
    let mut shape = base_info.shape.clone();
    shape[0] = Extent::BatchRows(row_count_source);
    let id = new_tensor(&layer_qualified_name(local), shape, base_info.dtype, base_info.kind);
    with_recording(|recording| {
        recording.tensors[id.0].view = Some(View::WithRows { base, first_row });
        recording.tensors[id.0].is_gradient = base_info.is_gradient;
    });
    id
}

/// 同一块存储按固定行数的一块看（零成本视图，不计价）：分块的 cross entropy 按 `RowCountSource::TokenChunk` 一块一块读
/// lm_head 的输入和 labels。和 [`view_with_rows`] 一样是 `View::WithRows`；块的位置不进录制（每块同 shape）。
pub fn view_row_chunk(base: Tensor, chunk_tokens: u32, local: &str) -> Tensor {
    assert_eq!(tensor_info(base).row_count_source(), RowCountSource::Tokens, "{local}: 只能按块看 Tokens 行的张量");
    view_with_rows(base, RowCountSource::TokenChunk { chunk_tokens }, local)
}

/// [`Recording::storage_of`] of the recording under way.
pub fn storage_of(id: Tensor) -> Tensor {
    with_recording(|recording| recording.storage_of(id))
}

/// 一块先建名字、之后由调用原地写满的激活（例如分块 dgrad 一块块写进的完整输入梯度）。不录调用：内存账里它在第一个写它的
/// 调用开始时分配。
pub fn uninitialized_activation(local: &str, shape: Vec<Extent>, dtype: DType, is_gradient: bool) -> Tensor {
    let id = new_tensor(&layer_qualified_name(local), shape, dtype, TensorKind::Activation);
    with_recording(|recording| recording.tensors[id.0].is_gradient = is_gradient);
    id
}

// ───── 结构 ─────

pub fn in_layer<Output>(layer_index: usize, region: impl FnOnce() -> Output) -> Output {
    let previous = with_recording(|recording| recording.current_layer.replace(layer_index));
    let output = region();
    with_recording(|recording| recording.current_layer = previous);
    output
}

/// 一个 step 里的第 micro_batch_index 个 micro-batch（训练的 train_step 程序：几个 micro-batch 依次 forward + backward）。
/// 张量名加上 `micro_batch.{k}.` 前缀；编译时 micro-batch 里层外的调用（embedding、lm_head、cross entropy）也像层一样参加
/// 折叠，于是各 micro-batch 的同构部分合并成一份 slot，slot 数不随 micro-batch 数增长。层号照旧是模型的层号。
/// 为什么要这个原语：只靠层号区分 micro-batch，层外的调用每个 micro-batch 各铸一份 slot。不能嵌套。
pub fn in_micro_batch<Output>(micro_batch_index: usize, region: impl FnOnce() -> Output) -> Output {
    let previous = with_recording(|recording| recording.current_micro_batch.replace(micro_batch_index));
    assert!(previous.is_none(), "in_micro_batch 不能嵌套");
    let output = region();
    with_recording(|recording| recording.current_micro_batch = previous);
    output
}

/// 条件区域：region 里的调用只在 predicate 成立（在写 `when` 的地方所用的批次上判断）的迭代里计价，否则写零（slot 照样占着，布局不随批次变）。
/// 两个互斥分支各写一个 when，用 [`select`] 汇合结果。
pub fn when<Output>(predicate: &BatchPredicate, region: impl FnOnce() -> Output) -> Output {
    with_recording(|recording| {
        let batch_path = recording.current_batch_path.clone();
        recording.current_predicates.push((predicate.clone(), batch_path));
    });
    let output = region();
    with_recording(|recording| recording.current_predicates.pop());
    output
}

/// 由部署决定的 kernel：include 为假时 slot 照样铸出、照样求值，但编成 `Scale{0}` 不计入总和，所以 slot 集合不随部署变化。
/// 录制时不知道 backend：由 backend 属性决定的 kernel 在 op 的 build 里决定是否编成 `Scale{0}`（见 `op::kda_beta_sigmoid`）。
pub fn include_cost_if<Output>(include: bool, region: impl FnOnce() -> Output) -> Output {
    if include {
        return region();
    }
    with_recording(|recording| recording.excluded_depth += 1);
    let output = region();
    with_recording(|recording| recording.excluded_depth -= 1);
    output
}

/// 同一段计算的几种实现（例如普通 MoE 的三次发射，或一次 MegaMoE）：只录 chosen 那条，其余不占 slot。
/// 选哪条由部署定，和批次无关；随批次变的分支用 [`when`]。各条返回同一种 Output，后面的代码不用知道选了哪条；
/// 需要的状态可以不同，由模型按同一个选择声明。
///
/// ```ignore
/// dsl::variant("moe", self.path.exchange, [
///     (MoeExchange::GatherScatter, &|| self.gather_scatter(inputs)),
///     (MoeExchange::MegaMoe, &|| self.mega_moe(inputs)),
/// ])
/// ```
pub fn variant<Choice: PartialEq + Debug, Output, const COUNT: usize>(segment: &str, chosen: Choice, implementations: [(Choice, &dyn Fn() -> Output); COUNT]) -> Output {
    let options: Vec<String> = implementations.iter().map(|(choice, _)| format!("{choice:?}")).collect();
    let mut matching = implementations.iter().filter(|(choice, _)| *choice == chosen);
    let (_, implementation) = matching.next().unwrap_or_else(|| panic!("{segment}: 没有实现 {chosen:?}，可选 {options:?}"));
    assert!(matching.next().is_none(), "{segment}: {chosen:?} 写了两次");
    with_recording(|recording| {
        let entry = SegmentVariant {
            segment: segment.to_string(),
            chosen: format!("{chosen:?}"),
            options,
            program_index: recording.current_program.expect("variant 要写在程序里"),
            layer_index: recording.current_layer,
        };
        // 同一段在各 rank、各 micro-batch 上重复录制时只记一次。
        if !recording.segment_variants.contains(&entry) {
            recording.segment_variants.push(entry);
        }
    });
    implementation()
}

/// 两个条件分支的汇合（零成本视图）。两边 shape 和 dtype 必须相同。
pub fn select(predicate: &BatchPredicate, when_true: Tensor, when_false: Tensor, local: &str) -> Tensor {
    let (true_info, false_info) = (tensor_info(when_true), tensor_info(when_false));
    assert_eq!(true_info.shape, false_info.shape, "{local}: 两个分支的 shape 不同（谓词 {predicate:?}）");
    assert_eq!(true_info.dtype, false_info.dtype, "{local}: 两个分支的 dtype 不同");
    let id = new_tensor(&layer_qualified_name(local), true_info.shape, true_info.dtype, TensorKind::Activation);
    with_recording(|recording| {
        let batch_path = recording.current_batch_path.clone();
        recording.tensors[id.0].view = Some(View::Select { predicate: predicate.clone(), batch_path, when_true, when_false });
        recording.tensors[id.0].is_gradient = true_info.is_gradient || false_info.is_gradient;
    });
    id
}

fn new_region() -> usize {
    with_recording(|recording| {
        recording.regions += 1;
        recording.regions - 1
    })
}

fn in_scope<Output>(scope: Scope, region: impl FnOnce() -> Output) -> Output {
    with_recording(|recording| recording.current_scopes.push(scope));
    let output = region();
    with_recording(|recording| recording.current_scopes.pop());
    output
}

/// 一组 rank 各跑一段（工作量可以不同，例如 EP rank 按负载排名的专家）：墙钟 = 最慢的 rank。
/// 每个 rank 单独编译，不折叠。返回各 rank 的输出。
pub fn per_rank<Output>(ranks: u32, mut region: impl FnMut(u32) -> Output) -> Vec<Output> {
    let region_id = new_region();
    (0..ranks).map(|rank_index| in_scope(Scope::Rank { region_id, rank_index }, || region(rank_index))).collect()
}

/// DP attention 的各 rank 各跑一段：和 [`per_rank`] 一样编成 `Max`（墙钟 = 最慢的 rank），另外 rank r 里的调用
/// 在第 r 个 rank 的批次上求值（`IterationBatch::rank_batches[r]`：自己的 token 数、请求列表、谓词）。可以嵌套，也可以和 [`on_batch`] 互相嵌套。
pub fn per_rank_with_local_batch<Output>(ranks: u32, mut region: impl FnMut(u32) -> Output) -> Vec<Output> {
    let region_id = new_region();
    (0..ranks).map(|rank_index| {
        in_scope(Scope::Rank { region_id, rank_index }, || with_batch_step(BatchStep::Rank(rank_index), || region(rank_index)))
    }).collect()
}

/// The rows of rank `rank_index`'s own batch, for an op that runs once on the whole batch and writes one tensor per rank.
/// Inside `per_rank_with_local_batch`, `BatchRows` already means the same.
pub fn rank_rows(row_count_source: RowCountSource, rank_index: u32) -> Extent {
    let mut path = with_recording(|recording| recording.current_batch_path.clone());
    path.push(BatchStep::Rank(rank_index));
    Extent::BatchRowsOn(row_count_source, path)
}

/// region 里的调用在部署给的另一份批次上求值（[`IterationBatch::with_named_batch`](crate::unison::batch::IterationBatch::with_named_batch)）：
/// 只换行数、请求列表和条件，不改变先后和并行关系。名字相对当前批次找，所以写在 rank 区域里取的是这个 rank 的那份。
pub fn on_batch<Output>(name: &'static str, region: impl FnOnce() -> Output) -> Output {
    with_batch_step(BatchStep::Named(name), region)
}

fn with_batch_step<Output>(step: BatchStep, region: impl FnOnce() -> Output) -> Output {
    with_recording(|recording| recording.current_batch_path.push(step));
    let output = region();
    with_recording(|recording| recording.current_batch_path.pop());
    output
}

// ───── Leaving a rank region ─────

/// Every rank goes on with its own output of the region: `outputs[rank]` on that rank. The program is written once, so the returned
/// tensors are rank 0's; they never mean that the other ranks read rank 0. Every rank is priced in its own `per_rank` branch. If the
/// shapes are not provably the same (they differ, or each rank counts rows on its own batch), the step is marked as an approximation.
pub fn own_rank<Output: Stash>(name: &str, outputs: Vec<Output>) -> Output {
    let same_tensor = |(left, right): (Tensor, Tensor)| {
        let (left, right) = (tensor_info(left), tensor_info(right));
        left.dtype == right.dtype && left.shape.len() == right.shape.len()
            && left.shape.iter().zip(&right.shape).all(|(extent, other)| extent.same_on_every_batch(other))
    };
    let same_shapes = outputs.windows(2).all(|pair| {
        let (left, right) = (pair[0].tensor_ids(), pair[1].tensor_ids());
        left.len() == right.len() && left.into_iter().zip(right).all(same_tensor)
    });
    let ranks: Vec<Vec<Tensor>> = outputs.iter().map(Stash::tensor_ids).collect();
    let own = outputs.into_iter().next().expect("at least one rank");
    with_recording(|recording| {
        let enclosing_regions = recording.current_scopes.iter().filter_map(|scope| match scope {
            Scope::Rank { region_id, .. } => Some(*region_id),
            Scope::Async { .. } => None,
        }).collect();
        recording.own_outputs.push(OwnOutputs { enclosing_regions, ranks });
    });
    record_rank_choice(name, own.tensor_ids(), RankChoice::Own);
    if !same_shapes {
        approximate_last_call(Approximation::PriceOnly("the ranks' tensors are not provably the same shape; the next step is priced on the first rank's"));
    }
    own
}

/// Goes on with one rank's tensor although the ranks differ or only one of them is priced. Marked with the reason.
pub fn one_rank_for_all(name: &str, representative: Tensor, approximation: Approximation) -> Tensor {
    record_rank_choice(name, vec![representative], RankChoice::Representative);
    approximate_last_call(approximation);
    representative
}

fn record_rank_choice(name: &str, tensors: Vec<Tensor>, choice: RankChoice) {
    record_call(CallKind::Identity, name, tensors, Vec::new(), None);
    with_recording(|recording| recording.calls.last_mut().expect("a call was just recorded").rank_choice = Some(choice));
}

// ───── Approximations ─────

impl Tensor {
    /// Marks the call that wrote this tensor ([`Approximation`]); replaces the mark its op set.
    pub fn approximated(self, approximation: Approximation) -> Tensor {
        with_recording(|recording| {
            let storage = recording.storage_of(self);
            let writer = recording.calls.iter().rposition(|call| call.writes.iter().any(|&written| recording.storage_of(written) == storage));
            mark(&mut recording.calls[writer.expect("no call writes this tensor")], approximation);
        });
        self
    }
}

/// [`Tensor::approximated`] for the call just recorded, when it has no output to hang it on.
pub fn approximate_last_call(approximation: Approximation) {
    with_recording(|recording| mark(recording.calls.last_mut().expect("a call was just recorded"), approximation));
}

fn mark(call: &mut RecordedCall, approximation: Approximation) {
    let (Approximation::PriceOnly(reason) | Approximation::Undefined(reason)) = approximation;
    assert!(!reason.trim().is_empty(), "{}: an approximation needs a reason", call.name);
    call.approximations.retain(|(name, _)| *name != call.name);
    call.approximations.push((call.name.clone(), approximation));
}

/// What the recording says about a kernel priced by the bytes it reads and writes: with [`OpMath`] or a signature that says what it
/// computes only the price is an estimate, otherwise nothing but the bytes is known.
pub const PRICED_BY_BYTES: Approximation = Approximation::PriceOnly("priced by the bytes it reads and writes per row, the kernel itself is not measured");
pub const ONLY_BYTES_KNOWN: Approximation = Approximation::Undefined("only the bytes read and written per row are recorded, not what the kernel computes");

/// A launch the engine runs here and the recording leaves out, with what it does. `reads` place it in the data flow; it has no slot.
pub fn omitted_launch(name: &str, reads: &[Tensor], what: &'static str) {
    record_call(CallKind::Identity, name, reads.to_vec(), Vec::new(), None);
    approximate_last_call(Approximation::Undefined(what));
}

/// [`omitted_launch`] whose output a recorded call reads: a new tensor, with where the engine gets it in `what`. For what the engine
/// hands to the program use [`input_port`].
pub fn omitted_writer(name: &str, reads: &[Tensor], shape: Vec<Extent>, dtype: DType, what: &'static str) -> Tensor {
    let output = uninitialized_activation(&format!("{name}.output"), shape, dtype, false);
    record_call(CallKind::Identity, name, reads.to_vec(), vec![output], None);
    approximate_last_call(Approximation::Undefined(what));
    output
}

/// The call just recorded replaces calls that carried these approximations (`op::fastest`, `op::repeat`).
pub fn inherit_approximations(approximations: Vec<(String, Approximation)>) {
    with_recording(|recording| recording.calls.last_mut().expect("a call was just recorded").approximations.extend(approximations));
}

pub fn set_note(note: &'static str) {
    with_recording(|recording| recording.calls.last_mut().expect("a call was just recorded").note = Some(note));
}

// ───── Checks that need the batch ─────

/// The deployment promises that every batch gives these row counts where they are used. Building a program that uses a
/// [`RowCountSource::Named`] not listed here fails; listing one that no call uses is fine.
pub fn provide_row_counts(row_counts: &[RowCountSource]) {
    let names = row_counts.iter().filter_map(|source| if let RowCountSource::Named(name) = source { Some(*name) } else { None });
    with_recording(|recording| recording.provided_row_counts.extend(names));
}

/// Compares two shapes' element counts whenever a batch is evaluated (see [`ElementCountCheck`]).
pub fn check_element_count_per_batch(name: &str, shapes: [Vec<Extent>; 2]) {
    with_recording(|recording| {
        let shapes = shapes.map(|shape| shape.into_iter().map(|extent| extent.on_batch_in_use(&recording.current_batch_path)).collect());
        let check = ElementCountCheck {
            name: layer_qualified(recording, name),
            program_index: recording.current_program.expect("a check belongs to a program"),
            predicates: recording.current_predicates.clone(),
            shapes,
        };
        recording.element_count_checks.push(check);
    });
}

/// `[Tokens, heads*head_dim=8192]`.
pub fn shape_label(shape: &[Extent]) -> String {
    let labels: Vec<String> = shape.iter().map(|extent| match extent {
        Extent::BatchRows(source) | Extent::BatchRowsOn(source, _) => format!("{source:?}"),
        Extent::Fixed(dim) => format!("{dim:?}"),
    }).collect();
    format!("[{}]", labels.join(", "))
}

// ───── 异步 stream ─────
//
// 建模对象就是 CUDA stream：`start_async` 里录的调用按录制顺序排在一条命名的 stream 上，`wait` 让默认（计算）stream
// 等这个 handle 的最后一个调用结束。start 和 wait 可以在不同层、相隔任意远，张量照常跨层流动；per_rank 的
// 跨层规则不约束 async。推理（共享专家）和训练（FSDP 通信）用的是同一对原语。时间语义见 `unison::blocks`，漏 wait 由 `report::check` 报出。

/// 默认（计算）stream 的名字：不在任何 `start_async` 里的调用都在它上面。
pub const DEFAULT_STREAM: &str = "default";

/// 默认 stream 之外的一条 CUDA stream。
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct AsyncStream {
    pub name: &'static str,
    /// 与默认 stream 重叠时的争用系数：从发出点到 `wait` 结束这一段的墙钟除以它。1 表示不争用。
    pub overlap: f32,
}

impl AsyncStream {
    /// 不建模争用的 stream。
    pub const fn new(name: &'static str) -> Self {
        AsyncStream { name, overlap: 1.0 }
    }
}

/// `start_async` 发出的一段工作：`wait` 用它。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct AsyncHandle {
    pub handle_id: usize,
}

/// region 里录的调用跑在 stream 上，发出点就是录制位置（GPU 上计算走到这里，这段通信才能开始）。
/// 返回 handle 和 region 的输出。不能嵌套（async 里再 start_async），也不能用默认 stream 的名字。
pub fn start_async<Output>(stream: AsyncStream, region: impl FnOnce() -> Output) -> (AsyncHandle, Output) {
    assert_ne!(stream.name, DEFAULT_STREAM, "start_async 的 stream 不能是默认 stream");
    let nested = with_recording(|recording| recording.current_scopes.iter().any(|scope| matches!(scope, Scope::Async { .. })));
    assert!(!nested, "start_async（stream {}）不能嵌套在另一个 start_async 里", stream.name);
    let handle_id = new_region();
    let output = in_scope(Scope::Async { handle_id, stream }, region);
    (AsyncHandle { handle_id }, output)
}

/// 默认（计算）stream 等 handle 的最后一个调用结束。录一个不发射 kernel 的 `CallKind::Wait` 调用；只能在默认 stream
/// 上（不在 start_async 里）。
pub fn wait(handle: AsyncHandle) {
    let in_async = with_recording(|recording| recording.current_scopes.iter().any(|scope| matches!(scope, Scope::Async { .. })));
    assert!(!in_async, "wait 只能录在默认 stream 上，不能在 start_async 里");
    record_call(CallKind::Wait { handle_id: handle.handle_id }, "wait", Vec::new(), Vec::new(), None);
}

/// 调用跑在哪条 stream 上：所在的 `start_async` 区域的 (handle_id, stream)；不在 async 里（默认 stream）为 None。
pub fn async_scope_of(call: &RecordedCall) -> Option<(usize, &str)> {
    call.scopes.iter().find_map(|scope| match scope {
        Scope::Async { handle_id, stream } => Some((*handle_id, stream.name)),
        _ => None,
    })
}

// ───── 调用记录：op 签名用 ─────

/// 一个新输出的描述：局部名、shape、dtype。
pub struct NewOutput {
    pub name: String,
    pub shape: Vec<Extent>,
    pub dtype: DType,
}

/// 记录一次发射 kernel 的调用：建立新输出（只要有一个输入是梯度，输出就是梯度），另外原地写 in_place_writes 里的张量。
/// 返回新输出。
pub fn record_op(name: &str, op_description: Box<dyn OpDescription>, reads: Vec<Tensor>, new_outputs: Vec<NewOutput>,
    in_place_writes: Vec<Tensor>) -> Vec<Tensor> {
    let is_gradient = reads.iter().any(|read| tensor_info(*read).is_gradient);
    let new_output_ids: Vec<Tensor> = new_outputs
        .into_iter()
        .map(|output| {
            let id = new_tensor(&layer_qualified_name(&output.name), output.shape, output.dtype, TensorKind::Activation);
            with_recording(|recording| recording.tensors[id.0].is_gradient = is_gradient);
            id
        })
        .collect();
    let mut writes = new_output_ids.clone();
    writes.extend(in_place_writes);
    let approximation = op_description.approximation();
    record_call(CallKind::Op, name, reads, writes, Some(op_description));
    if let Some(approximation) = approximation {
        approximate_last_call(approximation);
    }
    new_output_ids
}

/// 同 [`record_op`]，另外记下算的是什么（[`OpMath`]）。
pub fn record_op_with_math(name: &str, op_description: Box<dyn OpDescription>, math: OpMath, reads: Vec<Tensor>, new_outputs: Vec<NewOutput>,
    in_place_writes: Vec<Tensor>) -> Vec<Tensor> {
    let by_bytes = op_description.approximation() == Some(ONLY_BYTES_KNOWN);
    let outputs = record_op(name, op_description, reads, new_outputs, in_place_writes);
    with_recording(|recording| recording.calls.last_mut().expect("刚记录了一次").math = Some(math));
    if by_bytes {
        approximate_last_call(PRICED_BY_BYTES);
    }
    outputs
}

/// 记录一次调用。
pub fn record_call(kind: CallKind, name: &str, reads: Vec<Tensor>, writes: Vec<Tensor>, op_description: Option<Box<dyn OpDescription>>) {
    with_recording(|recording| {
        let program_index = recording.current_program.unwrap_or_else(|| panic!("{name}：调用必须在程序里"));
        let call = RecordedCall {
            kind,
            name: name.to_string(),
            reads,
            writes,
            op_description,
            math: None,
            approximations: Vec::new(),
            note: None,
            rank_choice: None,
            layer_index: recording.current_layer,
            micro_batch_index: recording.current_micro_batch,
            program_index,
            scopes: recording.current_scopes.clone(),
            predicates: recording.current_predicates.clone(),
            include_in_total: recording.excluded_depth == 0,
            batch_path: recording.current_batch_path.clone(),
        };
        recording.calls.push(call);
    });
}

/// The call recorded last writes an [`AttachedBuffer`] of `tensor`, named `{tensor}.{suffix}`.
pub fn attach_buffer(tensor: Tensor, suffix: &str, bytes_per_row: Option<u64>, row_multiple: u32) {
    with_recording(|recording| {
        let name = format!("{}.{suffix}", recording.tensors[tensor.0].name);
        let call = Some(recording.calls.len() - 1);
        recording.attached_buffers.push(AttachedBuffer { tensor, name, call, bytes_per_row, row_multiple });
    });
}

/// An [`AttachedBuffer`] loaded with the parameter it belongs to, such as the scales of an FP8 weight.
pub fn attach_loaded_buffer(parameter: Tensor, suffix: &str, bytes_per_row: u64, row_multiple: u32) {
    with_recording(|recording| {
        let name = format!("{}.{suffix}", recording.tensors[parameter.0].name);
        recording.attached_buffers.push(AttachedBuffer { tensor: parameter, name, call: None, bytes_per_row: Some(bytes_per_row), row_multiple });
    });
}

/// 运行 region，把它录制的调用从录制里取走，和 region 的结果一起返回：由别的 op 组成的 op（`op::fastest`、`op::repeat`）用。
/// region 里的调用必须和外面在同一个区域、批次和谓词下，因为取走后整段合成一次调用。
pub fn take_calls<Output>(name: &str, region: impl FnOnce() -> Output) -> (Output, Vec<RecordedCall>) {
    let first = with_recording(|recording| recording.calls.len());
    let output = region();
    let calls = with_recording(|recording| {
        let calls = recording.calls.split_off(first);
        for attached in &mut recording.attached_buffers {
            attached.call = attached.call.map(|call| call.min(first));
        }
        for call in &calls {
            let same_context = call.scopes == recording.current_scopes && call.predicates == recording.current_predicates
                && call.batch_path == recording.current_batch_path && call.layer_index == recording.current_layer;
            assert!(same_context, "{name}: 组合里的 {} 不能写在 dsl::when / on_batch / per_rank / start_async 里，把它们写在组合外面", call.name);
        }
        calls
    });
    (output, calls)
}

/// 层内的张量名加上层前缀。
pub fn layer_qualified_name(local: &str) -> String {
    with_recording(|recording| layer_qualified(recording, local))
}

fn layer_qualified(recording: &Recording, local: &str) -> String {
    let in_layer = match recording.current_layer {
        Some(layer_index) => format!("layers.{layer_index}.{local}"),
        None => local.to_string(),
    };
    match recording.current_micro_batch {
        Some(micro_batch_index) => format!("micro_batch.{micro_batch_index}.{in_layer}"),
        None => in_layer,
    }
}

pub fn expect_shape(name: &str, id: Tensor, expected: &[Extent]) {
    let actual_info = tensor_info(id);
    assert_eq!(actual_info.shape.as_slice(), expected, "{name}: {} 的 shape 是 {:?}，应为 {:?}", actual_info.name, actual_info.shape, expected);
}

/// 去掉 "layers.N." 前缀。
pub fn strip_layer_prefix(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("layers.") {
        if let Some(dot) = rest.find('.') {
            return rest[dot + 1..].to_string();
        }
    }
    name.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_while_recording_does_not_block_the_next_record() {
        let failed = std::panic::catch_unwind(|| record("NVIDIA H200", || panic!("deliberate")));
        assert!(failed.is_err());
        assert!(record("NVIDIA H200", || {}).calls.is_empty());
    }
}
