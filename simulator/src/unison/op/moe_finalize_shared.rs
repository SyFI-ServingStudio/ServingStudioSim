//! routed experts 的加权求和单独发射，顺便把共享专家的输出加进去 → L1 `moe_finalize_fuse_shared`（SGLang：fused MoE 只算到每个
//! (token, 专家) 一行，求和推迟到这里）。

use crate::timing::kernels::{MoeFinalizeFuseSharedKernel, MoeFinalizeFuseSharedKernelConfig, MoeFinalizeFuseSharedKernelInput, MoeFinalizeFuseSharedSpec};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// routed: 推迟求和的 fused MoE 的输出（形状按 token 记，[rows, hidden]），shared: 共享专家的输出，None 时只求和。返回 [rows, hidden]。
pub fn moe_finalize_fuse_shared(name: &str, routed: Tensor, shared: Option<Tensor>, experts_per_token: u32) -> Tensor {
    let routed_info = dsl::tensor_info(routed);
    let op_description = MoeFinalizeFuseSharedOpDescription {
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

struct MoeFinalizeFuseSharedOpDescription {
    config: MoeFinalizeFuseSharedKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MoeFinalizeFuseSharedOpDescription {
    fn fold_key(&self) -> String {
        format!("moe_finalize_fuse_shared {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MoeFinalizeFuseSharedSpec>(call_name, config.compute_dtype())?;
        let kernel = MoeFinalizeFuseSharedKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMoeFinalizeFuseSharedOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMoeFinalizeFuseSharedOp {
    name: String,
    kernel: MoeFinalizeFuseSharedKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMoeFinalizeFuseSharedOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MoeFinalizeFuseSharedKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}
