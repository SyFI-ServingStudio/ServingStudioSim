//! The built form of an op that launches one kernel, once, whenever it runs. An op with a condition of its own, several slots or several
//! launches implements [`BuiltOp`] itself.

use kernel::{CostNode, CostTreeBuilder, Evaluator, Probe, SlotInput};
use language::batch::IterationBatch;
use language::workspace::{Workspace, WorkspaceQuery};

use crate::{eval_atomic_op, BuiltOp};

pub struct AtomicOp<K, Input> {
    name: String,
    kernel: K,
    input: Input,
    workspace: fn(&WorkspaceQuery) -> Option<Vec<Workspace>>,
}

impl<K: Probe, Input: Fn(&IterationBatch) -> K::Input> AtomicOp<K, Input> {
    /// `input` is the kernel's Input in an iteration. It uses only fields of the op's description, which its `fold_key` has to name.
    pub fn new(name: String, kernel: K, input: Input) -> Self {
        AtomicOp { name, kernel, input, workspace: |_| None }
    }

    /// See [`BuiltOp::workspace`]; without this the workspace is unknown.
    pub fn with_workspace(self, workspace: fn(&WorkspaceQuery) -> Option<Vec<Workspace>>) -> Self {
        AtomicOp { workspace, ..self }
    }
}

impl<K, Input> BuiltOp for AtomicOp<K, Input>
where
    K: Probe + Send + Sync,
    K::Input: Into<SlotInput>,
    Input: Fn(&IterationBatch) -> K::Input + Send + Sync,
{
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, (self.input)(batch), active, evaluator);
    }
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        (self.workspace)(query)
    }
}
