//! The engine's SiLU-and-mul → L1 `silu_and_mul`, and shared experts' weighted form → L1 `expert_weighted_silu_and_mul`. Training's SwiGLU, priced by bytes, is [`swiglu`](crate::swiglu).

use kernel::kernels::{
    ExpertWeightedSiluAndMulKernelConfig, ExpertWeightedSiluAndMulKernelInput, ExpertWeightedSiluAndMulSpec, SiluAndMulKernelConfig, SiluAndMulKernelInput, SiluAndMulSpec,
};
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

/// Shared experts side by side in one row: gate_up [rows, 2·intermediate] holds num_experts equal parts; each part's silu(gate)·up is scaled
/// by the token's weight for that expert, read from `weights`. Output [rows, intermediate].
pub fn expert_weighted_silu_and_mul(name: &str, gate_up: Tensor, weights: Tensor, num_experts: Dim, intermediate: Dim) -> Tensor {
    let gate_up_info = dsl::tensor_info(gate_up);
    assert_eq!(gate_up_info.last_fixed_dimension().get(), 2 * intermediate.get(), "{name}: {} must be 2·intermediate wide", gate_up_info.name);
    assert_eq!(intermediate.get() % num_experts.get(), 0, "{name}: {} columns are not {} equal experts", intermediate.get(), num_experts.get());
    let description = ExpertWeightedSiluAndMul {
        config: ExpertWeightedSiluAndMulKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden_dim: intermediate.clone() / num_experts.clone(),
            num_experts,
            dtype: gate_up_info.dtype,
        },
        rows: gate_up_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![gate_up_info.shape[0].clone(), Extent::Fixed(intermediate)], dtype: gate_up_info.dtype };
    dsl::record_op(name, Box::new(description), vec![gate_up, weights], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct ExpertWeightedSiluAndMul {
    config: ExpertWeightedSiluAndMulKernelConfig,
    rows: RowCountSource,
}

impl SingleKernelOp for ExpertWeightedSiluAndMul {
    type Spec = ExpertWeightedSiluAndMulSpec;

    fn config(&self) -> &ExpertWeightedSiluAndMulKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> ExpertWeightedSiluAndMulKernelInput {
        ExpertWeightedSiluAndMulKernelInput { num_tokens: batch.resolve_row_count(self.rows) }
    }
}
