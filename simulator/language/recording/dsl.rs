//! DSL core: tensors and storage, programs and ports, recorded calls. The op signatures in `op` record with these primitives.
//!
//! The recording is thread-local, started by `record(gpu_name, || …)`: components and op functions pass no builder. A program is a
//! method marked `#[program(…)]` (see `unison-derive`). Recording a call outside `record` or outside a program panics.
//! Call prefixes: `op::` launches L1 kernels; `dsl::` is a zero-cost primitive from this file.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Debug;

pub use unison_derive::{program, Stash};

use cost_tree::StreamContention;

use kernel::bridge::DType;
use kernel::Dim;
use crate::batch::{BatchPath, BatchPredicate, BatchStep, IterationBatch, RowCountSource};
use crate::math::OpMath;
use crate::op_description::OpDescription;

/// A tensor of the recording: its index in [`Recording::tensors`], free to copy. Shape, dtype and the rest are only in that table,
/// since `define_parts`, views and gradient marks change them later. Models use the methods below, the framework [`tensor_info`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Tensor(pub usize);

impl Tensor {
    pub fn shape(self) -> Vec<Extent> {
        with_recording(|recording| recording.tensor_info(self).shape.clone())
    }
    pub fn dtype(self) -> DType {
        with_recording(|recording| recording.tensor_info(self).dtype)
    }
    /// The last dimension, which must be a constant.
    pub fn last_dim(self) -> Dim {
        with_recording(|recording| recording.tensor_info(self).last_fixed_dimension().clone())
    }
    /// The number of elements. Every dimension must be a constant, as in a parameter.
    pub fn element_count(self) -> u64 {
        with_recording(|recording| recording.tensor_info(self).fixed_element_count())
    }
}

/// One dimension of a shape: a row count that changes per iteration (symbolic), or a constant that keeps its formula.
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
            Extent::BatchRows(source) | Extent::BatchRowsOn(source, _) => panic!("the dimension is {source:?}, which changes per iteration, not a constant"),
        }
    }
    pub fn row_count_source(&self) -> RowCountSource {
        match self {
            Extent::BatchRows(source) | Extent::BatchRowsOn(source, _) => *source,
            Extent::Fixed(dim) => panic!("the dimension is the constant {dim}, not a per-iteration row count"),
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
    /// An input port of the program (token ids, the previous stage's activations, output gradients).
    InputPort,
    Parameter,
    /// A parameter's gradient buffer (Megatron's main_grad, fp32): resident.
    ParameterGradient { parameter: Tensor },
    /// Optimizer state: resident.
    OptimizerState,
    /// State each request keeps across iterations (KDA's recurrent state, a convolution window): resident.
    RequestState,
}
impl TensorKind {
    /// A resident tensor belongs to no program; every program can read and write it.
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

/// A view allocates nothing: reading it reads the storage underneath.
#[derive(Clone, Debug)]
pub enum View {
    /// One named part of a packed tensor.
    Part { base: Tensor },
    /// Another name for the same storage.
    Alias { base: Tensor },
    /// The same storage with another row count (each request's last token, the rows a CUDA graph pads). Not priced.
    WithRows { base: Tensor, first_row: FirstRow },
    /// Joins two conditional branches: when_true if the predicate holds on the batch at batch_path, otherwise when_false.
    Select { predicate: BatchPredicate, batch_path: BatchPath, when_true: Tensor, when_false: Tensor },
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<Extent>,
    pub dtype: DType,
    /// Dtype in the checkpoint, converted to dtype at load. None: no conversion stated (same dtype, or not checked for this model).
    pub checkpoint_dtype: Option<DType>,
    pub kind: TensorKind,
    pub view: Option<View>,
    /// The parts of a packed tensor's last dimension (name, width).
    pub parts: Vec<(String, Dim)>,
    /// Whether it is a gradient: a port says so; an op's output is one as soon as any input is.
    pub is_gradient: bool,
    /// The program that produces it; None for a resident tensor.
    pub program_index: Option<usize>,
}
impl TensorInfo {
    pub fn row_count_source(&self) -> RowCountSource {
        self.shape[0].row_count_source()
    }
    pub fn last_fixed_dimension(&self) -> &Dim {
        self.shape.last().expect("a scalar has no last dimension").fixed()
    }
    /// Elements per row: all the dimensions after the first.
    pub fn elements_per_row(&self) -> u64 {
        self.shape[1..].iter().map(|extent| u64::from(extent.fixed().get())).product()
    }
    pub fn bytes_per_row(&self) -> u64 {
        self.elements_per_row() * u64::from(self.dtype.size_bytes())
    }
    pub fn part_width(&self, part: &str) -> &Dim {
        &self.parts.iter().find(|(name, _)| name == part).unwrap_or_else(|| panic!("{} has no part named {part}", self.name)).1
    }
    /// The element count of a tensor with a constant shape (a parameter, optimizer state).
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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CallKind {
    /// Launches L1 kernels (one, or the group of a composite op).
    Op,
    /// Identity: launches no kernel and allocates nothing (the forward of Megatron's f).
    Identity,
    /// `dsl::wait`: the default (compute) stream waits for the handle's last call to end (CUDA's `cudaStreamWaitEvent`). Launches no
    /// kernel, reads and writes no tensor.
    Wait { handle_id: usize },
}

/// A structural region around a call, outermost first. Calls of one region instance share its `region_id`.
#[derive(Clone, Debug, PartialEq)]
pub enum Scope {
    /// Rank rank_index of a `dsl::per_rank`: wall time = the slowest rank.
    Rank { region_id: usize, rank_index: u32 },
    /// A `dsl::start_async` region: its calls run on the CUDA stream `stream`, not on the default (compute) stream. handle_id comes
    /// from the same counter as region ids (the layer folding key compares ids relative to the layer).
    Async { handle_id: usize, stream: AsyncStream },
}

/// One recorded call.
pub struct RecordedCall {
    pub kind: CallKind,
    /// The name within its layer, such as "qkv_proj.gemm"; in [`call_prefix`], with the prefix.
    pub name: String,
    /// Of the enclosing [`call_prefix`].
    pub prefix: Option<&'static str>,
    pub reads: Vec<Tensor>,
    pub writes: Vec<Tensor>,
    /// Of a call that a whole rank group runs together, what each rank reads for itself, by rank ([`set_rank_reads`]).
    pub rank_reads: Vec<Vec<Tensor>>,
    /// The launched op: its config and the expression of its per-iteration Input. Every call of kind Op has one.
    pub op_description: Option<Box<dyn OpDescription>>,
    /// What it computes and with which constants; only the export reads it. None: the op does not say.
    pub math: Option<OpMath>,
    /// What the blueprint may not copy from this call: (call name, how it differs from the engine). More than one only when the call
    /// was merged from several (`op::repeat`).
    pub approximations: Vec<(String, Approximation)>,
    /// Something the reader must know although the step is exact, e.g. which launch converts the dtype.
    pub note: Option<&'static str>,
    /// Set on the call [`own_rank`] or [`one_rank_for_all`] records.
    pub rank_choice: Option<RankChoice>,
    pub layer_index: Option<usize>,
    /// The index of the enclosing `dsl::in_micro_batch`.
    pub micro_batch_index: Option<usize>,
    pub program_index: usize,
    pub scopes: Vec<Scope>,
    /// Predicates of the enclosing `dsl::when` regions, each with the batch in use at that `when`. If any fails, the call writes
    /// zero.
    pub predicates: Vec<(BatchPredicate, BatchPath)>,
    /// False in `dsl::include_cost_if(false, …)`: the slot is created and evaluated, but as `Scale{0}`, outside the total.
    pub include_in_total: bool,
    /// The batch it is evaluated on: the path of the enclosing `dsl::per_rank_with_local_batch` and [`on_batch`] regions.
    pub batch_path: BatchPath,
}

impl RecordedCall {
    /// The name without its [`call_prefix`]. [`BackendDefaults`](kernel::BackendDefaults) entries match this one.
    pub fn local_name(&self) -> &str {
        self.prefix.map_or(&self.name, |prefix| &self.name[prefix.len() + 1..])
    }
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

/// A program: compiled on its own into a cost tree and a memory timeline. Programs pass tensors only through output ports.
#[derive(Clone, Debug)]
pub struct Program {
    pub name: String,
    /// Tensors handed to later programs: a stash (forward → backward) or a send (to the adjacent PP stage).
    pub output_ports: Vec<(String, Vec<Tensor>)>,
}

/// A segment with several implementations ([`variant`]): the one the deployment chose, and the others it could.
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

/// What was recorded: all tensors, calls and programs.
pub struct Recording {
    /// The deployment's GPU, the `gpu_name` op signatures put in the L1 config. Candidate backends are not recorded: compilation
    /// takes them from [`BackendDefaults`](kernel::BackendDefaults).
    pub gpu_name: String,
    pub tensors: Vec<TensorInfo>,
    pub calls: Vec<RecordedCall>,
    pub programs: Vec<Program>,
    /// Row counts the deployment promises to give with every batch ([`provide_row_counts`]).
    pub provided_row_counts: BTreeSet<&'static str>,
    pub element_count_checks: Vec<ElementCountCheck>,
    current_program: Option<usize>,
    current_layer: Option<usize>,
    current_call_prefix: Option<&'static str>,
    current_micro_batch: Option<usize>,
    current_scopes: Vec<Scope>,
    current_predicates: Vec<(BatchPredicate, BatchPath)>,
    excluded_depth: usize,
    current_batch_path: BatchPath,
    regions: usize,
    /// What each [`variant`] segment chose, in recording order.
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
            kind: call.kind, name: call.name.clone(), prefix: call.prefix, reads: call.reads.clone(), writes: call.writes.clone(), rank_reads: call.rank_reads.clone(), op_description: None, math: call.math.clone(),
            approximations: call.approximations.clone(), note: call.note, rank_choice: call.rank_choice, layer_index: call.layer_index, micro_batch_index: call.micro_batch_index, program_index: call.program_index, scopes: call.scopes.clone(),
            predicates: call.predicates.clone(), include_in_total: call.include_in_total, batch_path: call.batch_path.clone(),
        }).collect();
        Recording {
            gpu_name: self.gpu_name.clone(), tensors: self.tensors.clone(), calls, programs: self.programs.clone(),
            current_program: None, current_layer: None, current_call_prefix: None, current_micro_batch: None, current_scopes: Vec::new(), current_predicates: Vec::new(),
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
    /// The tensor that owns the storage under a view.
    pub fn storage_of(&self, id: Tensor) -> Tensor {
        match &self.tensor_info(id).view {
            None => id,
            Some(View::Part { base }) | Some(View::Alias { base }) | Some(View::WithRows { base, .. }) => self.storage_of(*base),
            // The two branches write different storages; the join allocates nothing and counts as its when_true side.
            Some(View::Select { when_true, .. }) => self.storage_of(*when_true),
        }
    }
    pub fn program_index(&self, name: &str) -> usize {
        self.programs.iter().position(|program| program.name == name).unwrap_or_else(|| panic!("no program {name}"))
    }
}

// ───── Recording state ─────

thread_local! {
    static RECORDING: RefCell<Option<Recording>> = const { RefCell::new(None) };
}

/// Records everything in region and returns the recording. `gpu_name` is the deployment's GPU.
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
        assert!(slot.is_none(), "record cannot be nested");
        *slot = Some(Recording {
            gpu_name: gpu_name.to_string(),
            tensors: Vec::new(),
            calls: Vec::new(),
            programs: Vec::new(),
            provided_row_counts: BTreeSet::new(),
            element_count_checks: Vec::new(),
            current_program: None,
            current_layer: None,
            current_call_prefix: None,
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
    let recording = RECORDING.with(|recording| recording.borrow_mut().take().unwrap());
    RECORDED_TENSORS.with_borrow_mut(|kept| if let Some(tensors) = kept { tensors.extend(recording.tensors.iter().cloned()) });
    recording
}

thread_local! {
    static RECORDED_TENSORS: RefCell<Option<Vec<TensorInfo>>> = const { RefCell::new(None) };
}

/// The tensors of every [`record`] in `build`, which builds a model and keeps no recording.
pub fn recorded_tensors(build: impl FnOnce()) -> Vec<TensorInfo> {
    RECORDED_TENSORS.set(Some(Vec::new()));
    build();
    RECORDED_TENSORS.take().unwrap()
}

/// Runs action on the current recording. The borrow lasts only for this call and never spans user code.
fn with_recording<Output>(action: impl FnOnce(&mut Recording) -> Output) -> Output {
    RECORDING.with(|recording| action(recording.borrow_mut().as_mut().expect("not inside record")))
}

pub fn tensor_info(id: Tensor) -> TensorInfo {
    with_recording(|recording| recording.tensor_info(id).clone())
}

pub fn gpu_name() -> String {
    with_recording(|recording| recording.gpu_name.clone())
}

// ───── Programs and ports ─────

/// Called by the expansion of #[program].
pub fn begin_program(name: String) {
    with_recording(|recording| {
        assert!(recording.current_program.is_none(), "program {name} starts before the previous one has ended");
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
        let program = recording.current_program.expect("output_port must be in a program");
        recording.programs[program].output_ports.push((name.to_string(), values));
    });
}

/// A value made of tensors: what forward hands to backward, what a rank ([`own_rank`]) or a branch ([`if_else`]) returns.
/// `#[derive(Stash)]` generates it field by field.
pub trait Stash: Sized {
    /// Every tensor, in field order.
    fn tensor_ids(&self) -> Vec<Tensor>;
    /// [`select`] on every tensor. A field's join is named `{name}.{field}`; tuples and vectors use the position.
    fn select(predicate: &BatchPredicate, when_true: Self, when_false: Self, name: &str) -> Self;
}
impl Stash for Tensor {
    fn tensor_ids(&self) -> Vec<Tensor> {
        vec![*self]
    }
    fn select(predicate: &BatchPredicate, when_true: Self, when_false: Self, name: &str) -> Self {
        select(predicate, when_true, when_false, name)
    }
}
impl<Inner: Stash> Stash for Option<Inner> {
    fn tensor_ids(&self) -> Vec<Tensor> {
        self.iter().flat_map(Stash::tensor_ids).collect()
    }
    fn select(predicate: &BatchPredicate, when_true: Self, when_false: Self, name: &str) -> Self {
        assert_eq!(when_true.is_some(), when_false.is_some(), "{name}: only one branch returns a value");
        when_true.zip(when_false).map(|(when_true, when_false)| Inner::select(predicate, when_true, when_false, name))
    }
}
impl<Inner: Stash> Stash for Vec<Inner> {
    fn tensor_ids(&self) -> Vec<Tensor> {
        self.iter().flat_map(Stash::tensor_ids).collect()
    }
    fn select(predicate: &BatchPredicate, when_true: Self, when_false: Self, name: &str) -> Self {
        assert_eq!(when_true.len(), when_false.len(), "{name}: the branches return different numbers of values");
        when_true.into_iter().zip(when_false).enumerate()
            .map(|(index, (when_true, when_false))| Inner::select(predicate, when_true, when_false, &format!("{name}.{index}"))).collect()
    }
}
impl Stash for () {
    fn tensor_ids(&self) -> Vec<Tensor> {
        Vec::new()
    }
    fn select(_predicate: &BatchPredicate, _when_true: Self, _when_false: Self, _name: &str) -> Self {
    }
}
impl<First: Stash, Second: Stash> Stash for (First, Second) {
    fn tensor_ids(&self) -> Vec<Tensor> {
        [self.0.tensor_ids(), self.1.tensor_ids()].concat()
    }
    fn select(predicate: &BatchPredicate, when_true: Self, when_false: Self, name: &str) -> Self {
        (First::select(predicate, when_true.0, when_false.0, &format!("{name}.0")), Second::select(predicate, when_true.1, when_false.1, &format!("{name}.1")))
    }
}

// ───── Tensors ─────

fn new_tensor(name: &str, shape: Vec<Extent>, dtype: DType, kind: TensorKind) -> Tensor {
    with_recording(|recording| {
        let program_index = if kind.is_resident() { None } else { recording.current_program };
        let shape = shape.into_iter().map(|extent| extent.on_batch_in_use(&recording.current_batch_path)).collect();
        recording.tensors.push(TensorInfo { name: name.to_string(), shape, dtype, checkpoint_dtype: None, kind, view: None, parts: Vec::new(), is_gradient: false, program_index });
        Tensor(recording.tensors.len() - 1)
    })
}

/// A 4-bit weight [.., out, in] comes with one scale byte per group of inputs, as stored in the checkpoint: 16 for NVFP4 (E4M3), 32 for
/// MXFP4 (UE8M0). A kernel's own padded scale layout is not counted.
pub fn parameter(name: &str, shape: Vec<Dim>, dtype: DType) -> Tensor {
    let scale_group = match dtype {
        DType::Nvfp4E2m1 => Some(16),
        DType::Mxfp4E2m1 => Some(32),
        _ => None,
    };
    let scales_per_row = scale_group.map(|group| {
        let (inputs, outer) = shape[1..].split_last().expect("a 4-bit weight has at least two dimensions");
        outer.iter().map(|extent| u64::from(extent.get())).product::<u64>() * u64::from(inputs.get().div_ceil(group))
    });
    let parameter = new_tensor(name, shape.into_iter().map(Extent::Fixed).collect(), dtype, TensorKind::Parameter);
    if let Some(scale_bytes) = scales_per_row {
        attach_loaded_buffer(parameter, "scale", scale_bytes, 1);
    }
    parameter
}

/// A parameter that loading converts from checkpoint_dtype to dtype. None: the checkpoint was not checked.
pub fn parameter_converted_from(name: &str, shape: Vec<Dim>, dtype: DType, checkpoint_dtype: Option<DType>) -> Tensor {
    let id = parameter(name, shape, dtype);
    with_recording(|recording| recording.tensors[id.0].checkpoint_dtype = checkpoint_dtype);
    id
}

/// The parameter's gradient buffer (fp32, same shape), created on first use.
pub fn parameter_gradient_buffer(parameter: Tensor) -> Tensor {
    if let Some(buffer) = with_recording(|recording| recording.parameter_gradient_buffers.get(&parameter).copied()) {
        return buffer;
    }
    let parameter_info = tensor_info(parameter);
    let buffer = new_tensor(&format!("{}.main_grad", parameter_info.name), parameter_info.shape, DType::Fp32, TensorKind::ParameterGradient { parameter });
    with_recording(|recording| recording.parameter_gradient_buffers.insert(parameter, buffer));
    buffer
}

/// State each request keeps across iterations. The first dimension is `RowCountSource::Requests`.
pub fn request_state(name: &str, shape: Vec<Extent>, dtype: DType) -> Tensor {
    assert_eq!(shape.first(), Some(&Extent::BatchRows(RowCountSource::Requests)), "{name}: the first dimension of a request state must be Requests");
    new_tensor(name, shape, dtype, TensorKind::RequestState)
}

/// Bytes of this state per request (elements beyond the first dimension × dtype).
pub fn bytes_per_request(state: Tensor) -> u64 {
    let state_info = tensor_info(state);
    state_info.shape[1..].iter().map(|extent| u64::from(extent.fixed().get())).product::<u64>() * u64::from(state_info.dtype.size_bytes())
}

pub fn optimizer_state(name: &str, elements: Dim) -> Tensor {
    new_tensor(name, vec![Extent::Fixed(elements)], DType::Fp32, TensorKind::OptimizerState)
}

/// Names the parts of a packed tensor's last dimension, so that `part` can take them by name. The names differ, the widths fit in the
/// dimension, and a tensor has one split: defining it again is allowed only with the same parts.
pub fn define_parts(id: Tensor, parts: &[(&str, Dim)]) {
    let info = tensor_info(id);
    let defined: Vec<(&str, Dim)> = info.parts.iter().map(|(name, width)| (name.as_str(), width.clone())).collect();
    assert!(defined.is_empty() || defined == parts, "{} is already split into other parts", info.name);
    for (index, (name, _)) in parts.iter().enumerate() {
        assert!(parts[..index].iter().all(|(earlier, _)| earlier != name), "{} has two parts named {name}", info.name);
    }
    let (total, width) = (parts.iter().map(|(_, width)| u64::from(width.get())).sum::<u64>(), info.last_fixed_dimension().get());
    assert!(total <= u64::from(width), "the parts of {} take {total} of its {width} columns", info.name);
    with_recording(|recording| recording.tensors[id.0].parts = parts.iter().map(|(name, width)| (name.to_string(), width.clone())).collect());
}

/// One named part of a packed tensor (a zero-cost view).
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

/// Another name for the same storage (a zero-cost view); keeps the parts and the gradient mark.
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

/// The same storage with another row count (a zero-cost view, not priced): lm_head takes each request's last token (`Requests`);
/// attention outside a CUDA graph takes the real rows (`RowCountSource::Tokens`) of the padded ones (`RowCountSource::PaddedTokens`).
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

/// One chunk of rows of the same storage (a zero-cost view, not priced): chunked cross entropy reads the lm_head input and labels one
/// `RowCountSource::TokenChunk` at a time. Like [`view_with_rows`] a `View::WithRows`; the chunk's position is not recorded.
pub fn view_row_chunk(base: Tensor, chunk_tokens: u32, local: &str) -> Tensor {
    assert_eq!(tensor_info(base).row_count_source(), RowCountSource::Tokens, "{local}: only a tensor with Tokens rows can be viewed in chunks");
    view_with_rows(base, RowCountSource::TokenChunk { chunk_tokens }, local)
}

/// [`Recording::storage_of`] of the recording under way.
pub fn storage_of(id: Tensor) -> Tensor {
    with_recording(|recording| recording.storage_of(id))
}

/// An activation named first and then filled in place by later calls (the full input gradient that a chunked dgrad writes chunk by
/// chunk). Records no call: the memory account allocates it when the first call that writes it starts.
pub fn uninitialized_activation(local: &str, shape: Vec<Extent>, dtype: DType, is_gradient: bool) -> Tensor {
    let id = new_tensor(&layer_qualified_name(local), shape, dtype, TensorKind::Activation);
    with_recording(|recording| recording.tensors[id.0].is_gradient = is_gradient);
    id
}

// ───── Structure ─────

pub fn in_layer<Output>(layer_index: usize, region: impl FnOnce() -> Output) -> Output {
    let previous = with_recording(|recording| recording.current_layer.replace(layer_index));
    let output = region();
    with_recording(|recording| recording.current_layer = previous);
    output
}

/// Names the calls in region `{prefix}.{name}`: a draft layer runs the target's modules, and its slots must be told apart from the
/// target's. Tensor names do not change. Cannot be nested.
pub fn call_prefix<Output>(prefix: &'static str, region: impl FnOnce() -> Output) -> Output {
    let previous = with_recording(|recording| recording.current_call_prefix.replace(prefix));
    assert!(previous.is_none(), "call_prefix cannot be nested");
    let output = region();
    with_recording(|recording| recording.current_call_prefix = None);
    output
}

/// Micro-batch micro_batch_index of a step (train_step runs forward + backward for several in turn). Tensor names get the prefix
/// `micro_batch.{k}.`; layer numbers stay the model's. In compilation a micro-batch's calls outside layers (embedding, lm_head, cross
/// entropy) fold like a layer, so the slot count does not grow with the number of micro-batches; layer numbers alone could not do
/// that for calls outside layers. Cannot be nested.
pub fn in_micro_batch<Output>(micro_batch_index: usize, region: impl FnOnce() -> Output) -> Output {
    let previous = with_recording(|recording| recording.current_micro_batch.replace(micro_batch_index));
    assert!(previous.is_none(), "in_micro_batch cannot be nested");
    let output = region();
    with_recording(|recording| recording.current_micro_batch = previous);
    output
}

/// Calls in region are priced only in iterations where predicate holds on the batch in use at the `when`; otherwise they write zero
/// and keep their slots, so the layout does not depend on the batch. For work that some batches skip; two branches that give the
/// same result are an [`if_else`].
pub fn when<Output>(predicate: &BatchPredicate, region: impl FnOnce() -> Output) -> Output {
    with_recording(|recording| {
        let batch_path = recording.current_batch_path.clone();
        recording.current_predicates.push((predicate.clone(), batch_path));
    });
    let output = region();
    with_recording(|recording| recording.current_predicates.pop());
    output
}

/// Two ways to one result, chosen by the batch: `when_true` where predicate holds, `when_false` elsewhere. Both are recorded, in this
/// order, and both keep their slots ([`when`]); later calls read the returned value, which is the side the batch takes. A branch may
/// return a tensor that exists either way and launch nothing. Both return the same shapes; for the joins' names see [`Stash::select`].
/// Return a struct that derives Stash rather than a tuple: its field names go into the export.
///
/// ```ignore
/// let MoeOutputs { shared, routed } = dsl::if_else(&few_rows, "moe", || self.overlapped(hidden),
///     || MoeOutputs { shared: self.shared(hidden), routed: self.routed(hidden) });
/// ```
pub fn if_else<Output: Stash>(predicate: &BatchPredicate, name: &str, when_true: impl FnOnce() -> Output, when_false: impl FnOnce() -> Output) -> Output {
    let taken = when(predicate, when_true);
    let otherwise = when(&predicate.negated(), when_false);
    Output::select(predicate, taken, otherwise, name)
}

/// A kernel the deployment decides on. With include false its slot is created and evaluated as `Scale{0}`, outside the total, so
/// every deployment has the same slots. The backend is unknown while recording: if it decides, the op's build does this (see
/// `op::kda_beta_sigmoid`).
pub fn include_cost_if<Output>(include: bool, region: impl FnOnce() -> Output) -> Output {
    if include {
        return region();
    }
    with_recording(|recording| recording.excluded_depth += 1);
    let output = region();
    with_recording(|recording| recording.excluded_depth -= 1);
    output
}

/// Several implementations of one segment (the three launches of a plain MoE, or one MegaMoE): records only the chosen one, the
/// others take no slot. The deployment chooses, not the batch (for that, use [`if_else`]). All return the same Output, so later code
/// need not know the choice; the model declares the state each needs by the same choice.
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
    let (_, implementation) = matching.next().unwrap_or_else(|| panic!("{segment}: no implementation {chosen:?}, options {options:?}"));
    assert!(matching.next().is_none(), "{segment}: {chosen:?} appears twice");
    with_recording(|recording| {
        let entry = SegmentVariant {
            segment: segment.to_string(),
            chosen: format!("{chosen:?}"),
            options,
            program_index: recording.current_program.expect("variant must be in a program"),
            layer_index: recording.current_layer,
        };
        // Recorded once although the segment repeats on every rank and micro-batch.
        if !recording.segment_variants.contains(&entry) {
            recording.segment_variants.push(entry);
        }
    });
    implementation()
}

/// Joins two results of which each batch makes one (a zero-cost view), with the same shape and dtype. [`if_else`] does this for two
/// whole branches; use it directly only when other calls sit between the branches or their conditions are not each other's opposite.
pub fn select(predicate: &BatchPredicate, when_true: Tensor, when_false: Tensor, local: &str) -> Tensor {
    let (true_info, false_info) = (tensor_info(when_true), tensor_info(when_false));
    assert_eq!(true_info.shape, false_info.shape, "{local}: the two branches have different shapes (predicate {predicate:?})");
    assert_eq!(true_info.dtype, false_info.dtype, "{local}: the two branches have different dtypes");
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

/// Each rank of a group runs region, possibly with different work (EP ranks with experts ranked by load): wall time = the slowest
/// rank. Every rank is compiled on its own, without folding. Returns each rank's output.
pub fn per_rank<Output>(ranks: u32, mut region: impl FnMut(u32) -> Output) -> Vec<Output> {
    let region_id = new_region();
    (0..ranks).map(|rank_index| in_scope(Scope::Rank { region_id, rank_index }, || region(rank_index))).collect()
}

/// [`per_rank`] for DP attention: also a `Max` (wall time = the slowest rank), but rank r's calls are evaluated on its own batch
/// (`IterationBatch::rank_batches[r]`: token count, request list, predicates). Nests in itself and with [`on_batch`].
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

/// Evaluates region on another batch of the deployment
/// ([`IterationBatch::with_named_batch`](crate::batch::IterationBatch::with_named_batch)): other row counts, requests and
/// conditions, same order and parallelism. The name is looked up from the current batch: in a rank region, that rank's.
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

/// The call just recorded is one launch of a whole rank group, and rank r alone reads `rank_reads[r]`. Every other read is on all ranks.
pub fn set_rank_reads(rank_reads: Vec<Vec<Tensor>>) {
    with_recording(|recording| recording.calls.last_mut().expect("a call was just recorded").rank_reads = rank_reads);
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

// ───── Async streams ─────
//
// CUDA streams: calls in `start_async` run in recording order on a named stream; `wait` makes the default (compute) stream wait for
// the handle's last call. The two may be layers apart; tensors flow across layers as usual, and per_rank's rule on crossing layers
// does not apply. Inference (shared expert) and training (FSDP communication) use the same pair. Timing: `language::compile::blocks`; missing
// waits: `report::check`.

/// The default (compute) stream: every call outside `start_async` runs on it.
pub const DEFAULT_STREAM: &str = "default";

/// A CUDA stream other than the default one.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct AsyncStream {
    pub name: &'static str,
    /// How much this stream and the default one slow each other while both run. None: not modeled.
    pub contention: Option<&'static StreamContention>,
}

impl AsyncStream {
    /// A stream without modeled contention.
    pub const fn new(name: &'static str) -> Self {
        AsyncStream { name, contention: None }
    }

    pub const fn contended(name: &'static str, contention: &'static StreamContention) -> Self {
        AsyncStream { name, contention: Some(contention) }
    }
}

/// Work started by `start_async`, for `wait`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct AsyncHandle {
    pub handle_id: usize,
}

/// Runs the calls of region on stream, starting where they are recorded: the communication cannot start before compute on the GPU
/// gets here. Returns the handle and region's output. Cannot be nested, and cannot use the default stream's name.
pub fn start_async<Output>(stream: AsyncStream, region: impl FnOnce() -> Output) -> (AsyncHandle, Output) {
    assert_ne!(stream.name, DEFAULT_STREAM, "start_async cannot use the default stream");
    let nested = with_recording(|recording| recording.current_scopes.iter().any(|scope| matches!(scope, Scope::Async { .. })));
    assert!(!nested, "start_async (stream {}) cannot be nested in another start_async", stream.name);
    let handle_id = new_region();
    let output = in_scope(Scope::Async { handle_id, stream }, region);
    (AsyncHandle { handle_id }, output)
}

/// The default (compute) stream waits for the handle's last call to end. Records a `CallKind::Wait` call that launches no kernel;
/// only allowed on the default stream, outside start_async.
pub fn wait(handle: AsyncHandle) {
    let in_async = with_recording(|recording| recording.current_scopes.iter().any(|scope| matches!(scope, Scope::Async { .. })));
    assert!(!in_async, "wait can only be recorded on the default stream, not inside start_async");
    record_call(CallKind::Wait { handle_id: handle.handle_id }, "wait", Vec::new(), Vec::new(), None);
}

/// The stream a call runs on: (handle_id, stream) of its `start_async` region; None on the default stream.
pub fn async_scope_of(call: &RecordedCall) -> Option<(usize, &str)> {
    call.scopes.iter().find_map(|scope| match scope {
        Scope::Async { handle_id, stream } => Some((*handle_id, stream.name)),
        _ => None,
    })
}

// ───── Recording calls, for op signatures ─────

/// A new output: local name, shape, dtype.
pub struct NewOutput {
    pub name: String,
    pub shape: Vec<Extent>,
    pub dtype: DType,
}

/// Records a call that launches kernels: creates its new outputs (gradients if any input is one) and also writes the tensors of
/// in_place_writes in place. Returns the new outputs.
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

/// [`record_op`] that also records what is computed ([`OpMath`]).
pub fn record_op_with_math(name: &str, op_description: Box<dyn OpDescription>, math: OpMath, reads: Vec<Tensor>, new_outputs: Vec<NewOutput>,
    in_place_writes: Vec<Tensor>) -> Vec<Tensor> {
    let by_bytes = op_description.approximation() == Some(ONLY_BYTES_KNOWN);
    let outputs = record_op(name, op_description, reads, new_outputs, in_place_writes);
    with_recording(|recording| recording.calls.last_mut().expect("a call was just recorded").math = Some(math));
    if by_bytes {
        approximate_last_call(PRICED_BY_BYTES);
    }
    outputs
}

pub fn record_call(kind: CallKind, name: &str, reads: Vec<Tensor>, writes: Vec<Tensor>, op_description: Option<Box<dyn OpDescription>>) {
    with_recording(|recording| {
        let program_index = recording.current_program.unwrap_or_else(|| panic!("{name}: a call must be in a program"));
        let call = RecordedCall {
            kind,
            name: recording.current_call_prefix.map_or_else(|| name.to_string(), |prefix| format!("{prefix}.{name}")),
            prefix: recording.current_call_prefix,
            reads,
            writes,
            rank_reads: Vec::new(),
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

/// Runs region and takes its calls out of the recording, for ops made of other ops (`op::fastest`, `op::repeat`). They must share the
/// region, batch and predicates outside, because they are merged into one call.
pub fn take_calls<Output>(name: &str, region: impl FnOnce() -> Output) -> (Output, Vec<RecordedCall>) {
    // The merged call takes the prefix, not the calls inside it.
    let (first, prefix) = with_recording(|recording| (recording.calls.len(), recording.current_call_prefix.take()));
    let output = region();
    let calls = with_recording(|recording| {
        recording.current_call_prefix = prefix;
        let calls = recording.calls.split_off(first);
        for attached in &mut recording.attached_buffers {
            attached.call = attached.call.map(|call| call.min(first));
        }
        for call in &calls {
            let same_context = call.scopes == recording.current_scopes && call.predicates == recording.current_predicates
                && call.batch_path == recording.current_batch_path && call.layer_index == recording.current_layer;
            assert!(same_context, "{name}: {} cannot be in a dsl::when / on_batch / per_rank / start_async inside the combined op; put those outside it", call.name);
        }
        calls
    });
    (output, calls)
}

/// A layer-local tensor name with the layer prefix.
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
    assert_eq!(actual_info.shape.as_slice(), expected, "{name}: {} has shape {:?}, expected {:?}", actual_info.name, actual_info.shape, expected);
}

/// Strips the "layers.N." prefix.
pub fn strip_layer_prefix(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("layers.") {
        if let Some(dot) = rest.find('.') {
            return rest[dot + 1..].to_string();
        }
    }
    name.to_string()
}

/// One GEMM operand: a tensor itself (pass the Tensor) or its transpose (`value.transposed()`).
#[derive(Clone, Copy)]
pub struct GemmOperand {
    pub value: Tensor,
    pub transposed: bool,
}

impl Tensor {
    /// Transposed as a GEMM operand. Only a mark on the argument: no launch, no allocation.
    pub fn transposed(self) -> GemmOperand {
        GemmOperand { value: self, transposed: true }
    }
}

impl From<Tensor> for GemmOperand {
    fn from(value: Tensor) -> Self {
        GemmOperand { value, transposed: false }
    }
}

impl GemmOperand {
    /// [rows, columns] as multiplied.
    pub fn dims(self) -> [Extent; 2] {
        let operand_info = tensor_info(self.value);
        let [rows, columns] = match operand_info.shape.as_slice() {
            [rows, columns] => [rows.clone(), columns.clone()],
            _ => panic!("{} is not 2-D", operand_info.name),
        };
        if self.transposed { [columns, rows] } else { [rows, columns] }
    }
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

    /// The names differ, the parts fit in the tensor, and the split does not change.
    #[test]
    fn define_parts_refuses_parts_that_are_not_one_split() {
        let dim = |width| Dim::lit(width);
        let panics = |region: fn(Tensor, &dyn Fn(u32) -> Dim)| std::panic::catch_unwind(|| in_program(|[packed, _]| region(packed, &|width| Dim::lit(width)))).is_err();
        in_program(|[packed, _]| {
            for _ in 0..2 {
                define_parts(packed, &[("key", dim(6)), ("weights", dim(2))]);
            }
            assert_eq!(part(packed, "key").last_dim(), dim(6));
        });
        assert!(panics(|packed, dim| define_parts(packed, &[("key", dim(4)), ("key", dim(4))])), "one name twice");
        assert!(panics(|packed, dim| define_parts(packed, &[("key", dim(6)), ("weights", dim(3))])), "wider than the tensor");
        assert!(panics(|packed, dim| {
            define_parts(packed, &[("key", dim(6))]);
            part(packed, "key");
            define_parts(packed, &[("key", dim(4))]);
        }), "split again, another way");
    }

    #[derive(Stash)]
    struct Pair {
        hidden: Tensor,
        extra: Option<Tensor>,
    }

    #[derive(Stash)]
    enum Shaped {
        One(Tensor),
        Many { rows: Vec<Tensor> },
    }

    fn in_program(region: impl FnOnce([Tensor; 2])) -> Recording {
        record("NVIDIA H200", || {
            begin_program("forward".into());
            region(["fast", "slow"].map(|name| input_port(name, vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(8))], DType::Bf16, false)));
            end_program();
        })
    }

    /// Every tensor of the result is joined and named by its path; calls get the branch's condition.
    #[test]
    fn if_else_joins_whatever_the_branches_return() {
        let few_rows = BatchPredicate::row_count_at_most(RowCountSource::Tokens, 16);
        let recording = in_program(|[fast, slow]| {
            let side = |tensor: Tensor| {
                record_call(CallKind::Identity, &tensor_info(tensor).name, vec![tensor], Vec::new(), None);
                (Pair { hidden: tensor, extra: Some(tensor) }, (Shaped::Many { rows: vec![tensor, tensor] }, (Shaped::One(tensor), None::<Tensor>)))
            };
            let (pair, (many, (one, none))) = if_else(&few_rows, "ffn", || side(fast), || side(slow));
            assert!(none.is_none());
            let joined = [pair.tensor_ids(), many.tensor_ids(), one.tensor_ids()].concat();
            let names: Vec<String> = joined.iter().map(|&tensor| tensor_info(tensor).name).collect();
            assert_eq!(names, ["ffn.0.hidden", "ffn.0.extra", "ffn.1.0.rows.0", "ffn.1.0.rows.1", "ffn.1.1.0"]);
            output_port("outputs", joined);
        });
        for (rows, taken) in [(8, "fast"), (32, "slow")] {
            let batch = IterationBatch { token_count: rows, ..Default::default() };
            for &output in &recording.programs[0].output_ports[0].1 {
                assert_eq!(recording.tensor_info(recording.viewed_on(output, &batch).unwrap()).name, taken);
            }
            let launched: Vec<&str> = recording.calls.iter().filter(|call| call.predicates.iter().all(|(predicate, _)| predicate.is_met(&batch))).map(|call| call.name.as_str()).collect();
            assert_eq!(launched, [taken]);
        }
    }

    #[test]
    #[should_panic(expected = "different variants of Shaped")]
    fn if_else_needs_the_same_variant_from_both_branches() {
        in_program(|[fast, slow]| {
            if_else(&BatchPredicate::has_prefill(), "ffn", || Shaped::One(fast), || Shaped::Many { rows: vec![slow] });
        });
    }
}
