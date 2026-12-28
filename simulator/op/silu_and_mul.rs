//! vLLM's own SiLU-and-mul → L1 `silu_and_mul`. For the placeholder of a SwiGLU without its own implementation see
//! [`swiglu`](crate::swiglu).

use kernel::kernels::{SiluAndMulKernelConfig, SiluAndMulKernelInput, SiluAndMulSpec};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::SingleKernelOp;

/// gate_up is the packed input [rows, 2·intermediate]; the output is silu(gate)·up, [rows, intermediate].
pub fn silu_and_mul(name: &str, gate_up: Tensor, intermediate: Dim) -> Tensor {
    let gate_up_info = dsl::tensor_info(gate_up);
    assert_eq!(gate_up_info.last_fixed_dimension().get(), 2 * intermediate.get(), "{name}: {} must be 2·intermediate wide", gate_up_info.name);
    let description = SiluAndMul {
        config: SiluAndMulKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden_dim: intermediate.clone(), dtype: gate_up_info.dtype },
        rows: gate_up_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![gate_up_info.shape[0].clone(), Extent::Fixed(intermediate)], dtype: gate_up_info.dtype };
    dsl::record_op(name, Box::new(description), vec![gate_up], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct SiluAndMul {
    config: SiluAndMulKernelConfig,
    rows: RowCountSource,
}

impl SingleKernelOp for SiluAndMul {
    type Spec = SiluAndMulSpec;

    fn config(&self) -> &SiluAndMulKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> SiluAndMulKernelInput {
        SiluAndMulKernelInput { num_tokens: batch.resolve_row_count(self.rows) }
    }
}
