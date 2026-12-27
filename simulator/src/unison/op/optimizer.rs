//! optimizer 的 multi-tensor kernel → L1 `multi_tensor_l2norm`、`multi_tensor_adam`（Apex / Transformer Engine）。
//!
//! 一次 launch 处理一串 tensor，成本只由总元素数决定。元素数在录制时由传入的参数定（DP1 时这个 rank 持有全部参数，
//! 不按 DP 切分），不随批次变。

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

/// 这些参数的梯度（fp32 梯度缓冲）的 L2 范数（梯度裁剪用）：读每个参数的梯度缓冲，新输出一个 fp32 标量。
pub fn multi_tensor_l2norm(name: &str, parameters: &[Tensor]) -> Tensor {
    let gradient_buffers: Vec<Tensor> = parameters.iter().map(|parameter| dsl::parameter_gradient_buffer(*parameter)).collect();
    let op_description = MultiTensorL2normOpDescription {
        config: MultiTensorL2normKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name() },
        num_elements: total_elements(parameters),
    };
    let norm = NewOutput { name: format!("{name}.output"), shape: vec![Extent::Fixed(Dim::lit(1))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(op_description), gradient_buffers, vec![norm], vec![])[0]
}

/// AdamW 一步：读每个参数的梯度缓冲、optimizer 状态（fp32 master、exp_avg、exp_avg_sq）和梯度范数，
/// 原地写这三份状态，并把 master 写回 bf16 参数。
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
