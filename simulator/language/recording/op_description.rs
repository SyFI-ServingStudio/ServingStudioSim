//! What the recording and the compiler ask of an op. The ops themselves are in `simulator/op/`.

use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, PerfApiBridge, SlotInput};

use crate::batch::IterationBatch;
use crate::dsl::Approximation;
use crate::workspace::{Workspace, WorkspaceQuery};

/// An op's parameter names, one per position in `RecordedCall.reads` / `writes`. A tensor written in place has the same name in both.
#[derive(Clone, Copy, Debug, Default)]
pub struct OperandNames {
    pub reads: &'static [&'static str],
    pub writes: &'static [&'static str],
}

/// The real launches of one slot: `inputs` are launched one by one (the slot's metrics are their sum) and the whole group repeats `repeat`
/// times (`Scale{repeat}` in the cost tree). Each entry is an Input of the slot's L1 kernel.
#[derive(Clone)]
pub struct SlotLaunches {
    pub inputs: Vec<SlotInput>,
    pub repeat: u32,
    /// (index in `inputs`, its candidate backends) of the launches that can run on only some of the slot's candidates.
    pub restricted_backends: Vec<(usize, Vec<&'static str>)>,
}

impl SlotLaunches {
    /// The candidate backends of one launch, when fewer than the slot's.
    pub fn restricted_to(&self, launch: usize) -> Option<&[&'static str]> {
        self.restricted_backends.iter().find(|(index, _)| *index == launch).map(|(_, backends)| backends.as_slice())
    }
}

/// An op as recorded, before profile.db is queried.
pub trait OpDescription: Send + Sync {
    /// The fold key: two calls with the same L1 kind, config (with formulas) and Input expression count as one kernel.
    fn fold_key(&self) -> String;
    /// Parameter names by position in `RecordedCall.reads` / `writes`, for the export ([`language::compile::export`]): the executor
    /// binds tensors by name. Empty by default, and the export then uses `read_{i}` / `write_{i}`, as for ops with a variable
    /// number of inputs (elementwise).
    fn operand_names(&self) -> OperandNames {
        OperandNames::default()
    }
    /// Set by ops whose price or meaning is never the engine's own, such as kernels priced by bytes.
    fn approximation(&self) -> Option<Approximation> {
        None
    }
    /// Builds the L1 kernels. `name` is the slot name prefix in the cost tree; `call_name` is the call name without a layer index
    /// (`RecordedCall.name`). Each kernel looks up its candidate backends in `backend_defaults` by (call_name, L1 kind, the config's
    /// compute dtype); a composite op does so for every kernel inside it. `Kernel::build` handles the preset's overrides by slot name.
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError>;
}

/// A built op: creates slots and evaluates each iteration.
pub trait BuiltOp: Send + Sync {
    /// Creates the slots. A composite L2 op (such as FlashInfer attention's append / prefill / decode) creates several.
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode;
    /// Writes the iteration's results, in the order `compile` created the slots.
    ///
    /// When `active` is false (the enclosing `dsl::when` predicate does not hold), the op did not run:
    /// - push `LeafMetrics::ZERO` once for each slot, in order;
    /// - do not time any kernel, and do not plan launches / chunks in order to time them;
    /// - the Input is still the one a running op would record, constructed only inside the `Evaluator::push` closure: it is built
    ///   when Inputs are recorded (cost_log), and otherwise the call only writes zeros.
    ///
    /// Single-kernel ops use `op::eval_atomic_op`. A wrapper around a composite op does not call that op's eval when inactive; it
    /// constructs each slot's Input by the same rules (see `attention.rs`, `mhc.rs`, `dsa.rs`).
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator);
    /// When the predicate holds, whether slot number `slot` in `compile`'s order really launches in this iteration (for timelines
    /// and the export, which need it without evaluating). True by default. An op whose eval skips a kernel for some batches
    /// overrides it to say so; debug builds check the two against each other whenever a program is evaluated.
    fn launches_slot(&self, _batch: &IterationBatch, _slot: usize) -> bool {
        true
    }
    /// The op never launches on the selected backend, and readers of its output read its first input instead (such as when the
    /// chunk kernel does the sigmoid itself).
    fn forwards_input(&self) -> bool {
        false
    }
    /// Every launch of slot number `slot`. `None` (default): exactly one, with the Input the slot records. An op whose slot sums
    /// several launches (over requests / chunks, or `Scale{n}`) overrides it. Asked only when `launches_slot` is true.
    fn slot_launches(&self, _batch: &IterationBatch, _slot: usize) -> Option<SlotLaunches> {
        None
    }
    /// The memory one launch of a slot needs beside its operands, written per backend from the engine source. An empty list: the source was
    /// read and it needs none; `None` (default): unknown. Asked only for slots whose `launches_slot` is true; pricing does not read it.
    fn workspace(&self, _query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        None
    }
}
