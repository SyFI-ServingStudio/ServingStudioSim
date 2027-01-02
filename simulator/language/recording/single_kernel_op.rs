//! An op that launches one kernel, at most once per iteration. It answers the questions of [`SingleKernelOp`]; the rest of
//! [`OpDescription`] follows. An op with several slots or several launches implements [`OpDescription`] itself.

use std::fmt::Debug;

use kernel::kernels::engine::{Kernel, KernelConfig, KernelSpec};
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, Probe, SlotInput};

use crate::batch::IterationBatch;
use crate::dsl::Approximation;
use crate::op_description::{BuiltOp, OpDescription, OperandNames};
use crate::workspace::{Workspace, WorkspaceQuery};

/// `Debug` is derived, so that it prints every field: calls of one name whose fields print the same share one kernel
/// ([`OpDescription::fold_key`]), and the compiler reads the named row counts from it.
pub trait SingleKernelOp: Clone + Debug + Send + Sync + 'static {
    type Spec: KernelSpec;

    /// The kernel's config, without backends: the deployment chooses them.
    fn config(&self) -> &<Self::Spec as KernelSpec>::Config;
    /// What the kernel is launched on in an iteration. Like [`Self::launches`], it must not read `config.backends`, which is empty here.
    fn input(&self, batch: &IterationBatch) -> <Self::Spec as KernelSpec>::Input;
    /// The launch that gives the call its FLOPs and bytes, when [`Self::input`] stands for its time alone.
    fn work_input(&self, _batch: &IterationBatch) -> Option<<Self::Spec as KernelSpec>::Input> {
        None
    }
    /// Whether it launches for this batch when the predicates around the call hold, such as only with decode requests. Both the price
    /// and [`BuiltOp::launches_slot`] ask this. The input is recorded either way.
    fn launches(&self, _batch: &IterationBatch) -> bool {
        true
    }
    /// See [`OpDescription::operand_names`].
    fn operand_names(&self) -> OperandNames {
        OperandNames::default()
    }
    /// See [`OpDescription::approximation`].
    fn approximation(&self) -> Option<Approximation> {
        None
    }
    /// See [`BuiltOp::workspace`]; `None` is unknown.
    fn workspace(&self, _query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        None
    }
}

impl<Op: SingleKernelOp> OpDescription for Op
where
    Kernel<Op::Spec>: Probe<Input = <Op::Spec as KernelSpec>::Input> + Send + Sync,
    <Op::Spec as KernelSpec>::Input: Into<SlotInput>,
{
    fn fold_key(&self) -> String {
        format!("{} {self:?}", Op::Spec::KIND)
    }
    fn operand_names(&self) -> OperandNames {
        SingleKernelOp::operand_names(self)
    }
    fn approximation(&self) -> Option<Approximation> {
        SingleKernelOp::approximation(self)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config().clone();
        config.set_backends(backend_defaults.backends_for::<Op::Spec>(call_name, config.compute_dtype())?);
        let kernel = Kernel::<Op::Spec>::build(name.clone(), config, bridge)?;
        Ok(Box::new(Built { name, op: self.clone(), kernel }))
    }
}

struct Built<Op: SingleKernelOp> {
    name: String,
    op: Op,
    kernel: Kernel<Op::Spec>,
}

impl<Op: SingleKernelOp> BuiltOp for Built<Op>
where
    Kernel<Op::Spec>: Probe<Input = <Op::Spec as KernelSpec>::Input> + Send + Sync,
    <Op::Spec as KernelSpec>::Input: Into<SlotInput>,
{
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), Probe::describe_config(&self.kernel))
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = self.op.input(batch);
        let mut metrics = LeafMetrics::ZERO;
        if active && self.op.launches(batch) {
            metrics = Probe::eval(&self.kernel, &input);
            if let Some(work) = self.op.work_input(batch) {
                let work = Probe::eval(&self.kernel, &work).m;
                (metrics.m.flops, metrics.m.bytes) = (work.flops, work.bytes);
            }
        }
        evaluator.push(metrics, || input.into());
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        self.op.launches(batch)
    }
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        self.op.workspace(query)
    }
}
