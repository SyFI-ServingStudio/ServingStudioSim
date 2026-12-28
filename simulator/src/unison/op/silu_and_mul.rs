//! vLLM's own SiLU-and-mul → L1 `silu_and_mul`. For the placeholder of a SwiGLU without its own implementation see
//! [`swiglu`](crate::unison::op::swiglu).

use crate::timing::kernels::{SiluAndMulKernel, SiluAndMulKernelConfig, SiluAndMulKernelInput, SiluAndMulSpec};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// gate_up is the packed input [rows, 2·intermediate]; the output is silu(gate)·up, [rows, intermediate].
pub fn silu_and_mul(name: &str, gate_up: Tensor, intermediate: Dim) -> Tensor {
    let gate_up_info = dsl::tensor_info(gate_up);
    assert_eq!(gate_up_info.last_fixed_dimension().get(), 2 * intermediate.get(), "{name}: {} must be 2·intermediate wide", gate_up_info.name);
    let description = SiluAndMulOpDescription {
        config: SiluAndMulKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden_dim: intermediate.clone(), dtype: gate_up_info.dtype },
        row_count_source: gate_up_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![gate_up_info.shape[0].clone(), Extent::Fixed(intermediate)], dtype: gate_up_info.dtype };
    dsl::record_op(name, Box::new(description), vec![gate_up], vec![output], vec![])[0]
}

struct SiluAndMulOpDescription {
    config: SiluAndMulKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for SiluAndMulOpDescription {
    fn fold_key(&self) -> String {
        format!("silu_and_mul {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<SiluAndMulSpec>(call_name, config.compute_dtype())?;
        let kernel = SiluAndMulKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSiluAndMulOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltSiluAndMulOp {
    name: String,
    kernel: SiluAndMulKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltSiluAndMulOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, SiluAndMulKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}
