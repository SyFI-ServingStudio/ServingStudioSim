//! The optimizer's multi-tensor kernels → L1 `multi_tensor_l2norm`, `multi_tensor_adam` (Apex / Transformer Engine).
//!
//! One launch handles a list of tensors, and its cost depends only on the total element count. That count is fixed at recording
//! by the parameters passed in (with DP1 this rank holds all of them, without DP sharding) and does not vary with the batch.

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    MultiTensorAdamKernel, MultiTensorAdamKernelConfig, MultiTensorAdamKernelInput, MultiTensorL2normKernel, MultiTensorL2normKernelConfig,
    MultiTensorL2normKernelInput,
};
use crate::timing::kernels::{MultiTensorAdamSpec, MultiTensorL2normSpec};
use crate::timing::{BackendDefaults, BuildError, KernelConfig, CostNode, CostTreeBuilder, Dim, Evaluator, PerfApiBridge, Probe};
use crate::unison::batch::IterationBatch;
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

fn total_elements(parameters: &[Tensor]) -> u64 {
    parameters.iter().map(|parameter| dsl::tensor_info(*parameter).fixed_element_count()).sum()
}

/// L2 norm of these parameters' gradients (fp32 gradient buffers), for gradient clipping: reads every gradient buffer and outputs
/// a new fp32 scalar.
pub fn multi_tensor_l2norm(name: &str, parameters: &[Tensor]) -> Tensor {
    let gradient_buffers: Vec<Tensor> = parameters.iter().map(|parameter| dsl::parameter_gradient_buffer(*parameter)).collect();
    let op_description = MultiTensorL2normOpDescription {
        config: MultiTensorL2normKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name() },
        num_elements: total_elements(parameters),
    };
    let norm = NewOutput { name: format!("{name}.output"), shape: vec![Extent::Fixed(Dim::lit(1))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(op_description), gradient_buffers, vec![norm], vec![])[0]
}

/// One AdamW step: reads every parameter's gradient buffer and optimizer states (fp32 master, exp_avg, exp_avg_sq) and the gradient norm,
/// writes the three states in place, and writes master back to the bf16 parameter.
pub fn multi_tensor_adam(name: &str, parameters: &[Tensor], optimizer_states: &[Tensor], gradient_norm: Tensor) {
    let mut reads: Vec<Tensor> = parameters.iter().map(|parameter| dsl::parameter_gradient_buffer(*parameter)).collect();
    reads.extend(optimizer_states);
    reads.push(gradient_norm);
    let mut writes = optimizer_states.to_vec();
    writes.extend(parameters);
    let op_description = MultiTensorAdamOpDescription {
        config: MultiTensorAdamKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name() },
        num_elements: total_elements(parameters),
    };
    dsl::record_op(name, Box::new(op_description), reads, vec![], writes);
}

struct MultiTensorL2normOpDescription {
    config: MultiTensorL2normKernelConfig,
    num_elements: u64,
}

impl OpDescription for MultiTensorL2normOpDescription {
    fn fold_key(&self) -> String {
        format!("multi_tensor_l2norm {:?} num_elements={}", self.config, self.num_elements)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MultiTensorL2normSpec>(call_name, config.compute_dtype())?;
        let kernel = MultiTensorL2normKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMultiTensorL2normOp { name, kernel, num_elements: self.num_elements }))
    }
}

struct BuiltMultiTensorL2normOp {
    name: String,
    kernel: MultiTensorL2normKernel,
    num_elements: u64,
}

impl BuiltOp for BuiltMultiTensorL2normOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, _batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MultiTensorL2normKernelInput { num_elements: self.num_elements }, active, evaluator);
    }
}

struct MultiTensorAdamOpDescription {
    config: MultiTensorAdamKernelConfig,
    num_elements: u64,
}

impl OpDescription for MultiTensorAdamOpDescription {
    fn fold_key(&self) -> String {
        format!("multi_tensor_adam {:?} num_elements={}", self.config, self.num_elements)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MultiTensorAdamSpec>(call_name, config.compute_dtype())?;
        let kernel = MultiTensorAdamKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMultiTensorAdamOp { name, kernel, num_elements: self.num_elements }))
    }
}

struct BuiltMultiTensorAdamOp {
    name: String,
    kernel: MultiTensorAdamKernel,
    num_elements: u64,
}

impl BuiltOp for BuiltMultiTensorAdamOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, _batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MultiTensorAdamKernelInput { num_elements: self.num_elements }, active, evaluator);
    }
}
