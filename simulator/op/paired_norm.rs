//! Two RMSNorms in one launch → L1 `paired_rms_norm`.

use kernel::kernels::{PairedRmsNormKernelConfig, PairedRmsNormKernelInput, PairedRmsNormSpec};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, NewOutput, Tensor};
use crate::SingleKernelOp;

/// RMSNorm of two inputs with the same rows and dtype, each over its own width with its own weight [width]. Returns both outputs.
pub fn paired_rms_norm(name: &str, inputs: [Tensor; 2], weights: [Tensor; 2]) -> [Tensor; 2] {
    let infos = inputs.map(dsl::tensor_info);
    for (info, weight) in infos.iter().zip(weights) {
        assert_eq!(dsl::tensor_info(weight).shape[0].fixed(), info.last_fixed_dimension(), "{name}: the norm weight's width differs from {}'s", info.name);
    }
    let [first, second] = &infos;
    assert_eq!(first.dtype, second.dtype, "{name}: the inputs have different dtypes");
    assert_eq!(first.row_count_source(), second.row_count_source(), "{name}: the inputs have different rows");
    let description = PairedRmsNorm {
        config: PairedRmsNormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            first_hidden_size: first.last_fixed_dimension().clone(),
            second_hidden_size: second.last_fixed_dimension().clone(),
            hidden_dtype: first.dtype,
        },
        row_count_source: first.row_count_source(),
    };
    let output = |suffix: &str, info: &dsl::TensorInfo| NewOutput { name: format!("{name}.{suffix}"), shape: info.shape.clone(), dtype: info.dtype };
    let outputs = vec![output("first", first), output("second", second)];
    let written = dsl::record_op(name, Box::new(description), inputs.into_iter().chain(weights).collect(), outputs, vec![]);
    [written[0], written[1]]
}

#[derive(Clone, Debug)]
struct PairedRmsNorm {
    config: PairedRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for PairedRmsNorm {
    type Spec = PairedRmsNormSpec;

    fn config(&self) -> &PairedRmsNormKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> PairedRmsNormKernelInput {
        PairedRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}
