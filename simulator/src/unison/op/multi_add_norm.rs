//! 1～3 项相加再过 RMSNorm，一次发射里按需写出和、bf16 norm、fp8 norm → L1 `multi_add_rms_norm`。

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    MultiAddRmsNormKernel, MultiAddRmsNormKernelConfig, MultiAddRmsNormKernelInput, MultiAddRmsNormSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// [`multi_add_rms_norm`] 要写出哪几个结果。
#[derive(Clone, Copy, Debug)]
pub struct MultiAddNormStores {
    pub sum: bool,
    pub normed: bool,
    pub fp8: bool,
}

/// [`multi_add_rms_norm`] 写出的张量；没要的是 None。
#[derive(Clone, Copy, Debug)]
pub struct MultiAddNormOutput {
    pub sum: Option<Tensor>,
    pub normed: Option<Tensor>,
    pub fp8: Option<Tensor>,
}

/// addends 逐元素相加、过 RMSNorm，一次发射里按 stores 写出：和（新的残差流）、norm 后的激活、它的静态 scale fp8 量化。
/// 只要一项时就是普通 norm。
pub fn multi_add_rms_norm(name: &str, addends: &[Tensor], norm_weight: Tensor, stores: MultiAddNormStores) -> MultiAddNormOutput {
    let info = dsl::tensor_info(addends[0]);
    addends.iter().for_each(|&addend| dsl::expect_shape(name, addend, &info.shape));
    let op_description = MultiAddRmsNormOpDescription {
        config: MultiAddRmsNormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden_dim: info.last_fixed_dimension().clone(),
            num_addends: addends.len() as u32,
            store_sum: stores.sum,
            store_normed: stores.normed,
            store_fp8: stores.fp8,
            dtype: info.dtype,
        },
        row_count_source: info.row_count_source(),
    };
    let requested = [("sum", stores.sum, info.dtype), ("normed", stores.normed, info.dtype), ("fp8", stores.fp8, DType::Fp8E4m3)];
    let outputs = requested.iter().filter(|(_, stored, _)| *stored)
        .map(|&(part, _, dtype)| NewOutput { name: format!("{name}.{part}"), shape: info.shape.clone(), dtype }).collect();
    let reads = addends.iter().copied().chain([norm_weight]).collect();
    let mut written = dsl::record_op(name, Box::new(op_description), reads, outputs, vec![]).into_iter();
    let [sum, normed, fp8] = requested.map(|(_, stored, _)| if stored { written.next() } else { None });
    MultiAddNormOutput { sum, normed, fp8 }
}

struct MultiAddRmsNormOpDescription {
    config: MultiAddRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MultiAddRmsNormOpDescription {
    fn fold_key(&self) -> String {
        format!("multi_add_rms_norm {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MultiAddRmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = MultiAddRmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMultiAddRmsNormOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMultiAddRmsNormOp {
    name: String,
    kernel: MultiAddRmsNormKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMultiAddRmsNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, MultiAddRmsNormKernelInput { num_tokens: rows }, active, evaluator);
    }
}
