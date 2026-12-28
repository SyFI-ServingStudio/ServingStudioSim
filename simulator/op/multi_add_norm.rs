//! Adds 1 to 3 terms and applies RMSNorm, writing the sum, the bf16 norm and the fp8 norm as needed in one launch → L1
//! `multi_add_rms_norm`.

use kernel::bridge::DType;
use kernel::kernels::{
    MultiAddRmsNormKernelConfig, MultiAddRmsNormKernelInput, MultiAddRmsNormSpec,
};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, NewOutput, Tensor};
use crate::SingleKernelOp;

/// Which results [`multi_add_rms_norm`] writes.
#[derive(Clone, Copy, Debug)]
pub struct MultiAddNormStores {
    pub sum: bool,
    pub normed: bool,
    pub fp8: bool,
}

/// The tensors [`multi_add_rms_norm`] writes; None for those not requested.
#[derive(Clone, Copy, Debug)]
pub struct MultiAddNormOutput {
    pub sum: Option<Tensor>,
    pub normed: Option<Tensor>,
    pub fp8: Option<Tensor>,
}

/// Adds the addends elementwise, applies RMSNorm, and writes what `stores` asks for in one launch: the sum (the new residual stream), the
/// normalized activation, and its static-scale fp8 quantization. With one addend it is a plain norm.
pub fn multi_add_rms_norm(name: &str, addends: &[Tensor], norm_weight: Tensor, stores: MultiAddNormStores) -> MultiAddNormOutput {
    let info = dsl::tensor_info(addends[0]);
    addends.iter().for_each(|&addend| dsl::expect_shape(name, addend, &info.shape));
    let op_description = MultiAddRmsNorm {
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

#[derive(Clone, Debug)]
struct MultiAddRmsNorm {
    config: MultiAddRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for MultiAddRmsNorm {
    type Spec = MultiAddRmsNormSpec;

    fn config(&self) -> &MultiAddRmsNormKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MultiAddRmsNormKernelInput {
        let rows = batch.resolve_row_count(self.row_count_source);
        MultiAddRmsNormKernelInput { num_tokens: rows }
    }
}

