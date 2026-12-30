//! The weighted sum of the routed experts as its own launch, which also adds the shared expert's output → L1 `moe_finalize_fuse_shared`
//! (SGLang: the fused MoE stops at one row per (token, expert) and leaves the sum to this kernel).

use kernel::kernels::{MoeFinalizeFuseSharedKernelConfig, MoeFinalizeFuseSharedKernelInput, MoeFinalizeFuseSharedSpec};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, NewOutput, Tensor};
use crate::SingleKernelOp;

/// routed: the output of the fused MoE without its final sum (shape counted by token, [rows, hidden]). shared: the shared
/// expert's output; None only sums. Returns [rows, hidden].
pub fn moe_finalize_fuse_shared(name: &str, routed: Tensor, shared: Option<Tensor>, experts_per_token: u32) -> Tensor {
    let routed_info = dsl::tensor_info(routed);
    let op_description = MoeFinalizeFuseShared {
        config: MoeFinalizeFuseSharedKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            top_k: experts_per_token,
            hidden_dim: routed_info.last_fixed_dimension().clone(),
            dtype: routed_info.dtype,
            fuse_shared_output: shared.is_some(),
        },
        row_count_source: routed_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: routed_info.shape.clone(), dtype: routed_info.dtype };
    dsl::record_op(name, Box::new(op_description), [routed].into_iter().chain(shared).collect(), vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct MoeFinalizeFuseShared {
    config: MoeFinalizeFuseSharedKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for MoeFinalizeFuseShared {
    type Spec = MoeFinalizeFuseSharedSpec;

    fn config(&self) -> &MoeFinalizeFuseSharedKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MoeFinalizeFuseSharedKernelInput {
        MoeFinalizeFuseSharedKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

