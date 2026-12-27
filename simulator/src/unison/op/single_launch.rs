//! 一次发射、一个 slot 的 op 的公共部分：config 由签名从张量推出，每迭代的 Input 由 [`LaunchRule`] 从批次算。

use std::fmt::Debug;

use crate::timing::kernels::engine::{Kernel, KernelConfig, KernelSpec};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, PerfApiBridge, Probe, SlotInput};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// 一个 kernel 每迭代的 Input，和这一迭代发不发射（例如没有 decode 请求时不发射）。
pub(super) trait LaunchRule<Spec: KernelSpec>: Clone + Debug + Send + Sync + 'static {
    fn launch(&self, config: &Spec::Config, batch: &IterationBatch) -> (Spec::Input, bool);
}

/// Input 只有一个行数。
#[derive(Clone, Copy, Debug)]
pub(super) struct Rows(pub RowCountSource);

pub(super) struct SingleLaunch<Spec: KernelSpec, Rule> {
    pub config: Spec::Config,
    pub rule: Rule,
}

impl<Spec, Rule> OpDescription for SingleLaunch<Spec, Rule>
where
    Spec: KernelSpec,
    Rule: LaunchRule<Spec>,
    Spec::Input: Into<SlotInput>,
    Kernel<Spec>: Probe<Input = Spec::Input> + Send + Sync,
{
    fn fold_key(&self) -> String {
        format!("{} {:?} {:?}", Spec::KIND, self.config, self.rule)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.set_backends(backend_defaults.backends_for::<Spec>(call_name, config.compute_dtype())?);
        let kernel = Kernel::<Spec>::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSingleLaunch { name, kernel, rule: self.rule.clone() }))
    }
}

struct BuiltSingleLaunch<Spec: KernelSpec, Rule> {
    name: String,
    kernel: Kernel<Spec>,
    rule: Rule,
}

impl<Spec, Rule> BuiltOp for BuiltSingleLaunch<Spec, Rule>
where
    Spec: KernelSpec,
    Rule: LaunchRule<Spec>,
    Spec::Input: Into<SlotInput>,
    Kernel<Spec>: Probe<Input = Spec::Input> + Send + Sync,
{
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let (input, launches) = self.rule.launch(&self.kernel.config, batch);
        eval_atomic_op(&self.kernel, input, active && launches, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        self.rule.launch(&self.kernel.config, batch).1
    }
}
