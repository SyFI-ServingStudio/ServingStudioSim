//! 从 logits 采样：先取每行最大的 k 个，再在候选里过滤、（验证时）拒绝采样。

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    DeepSelectLogitsTopkKernel, DeepSelectLogitsTopkKernelConfig, DeepSelectLogitsTopkKernelInput, DeepSelectLogitsTopkSpec, FusedSampleKernel, FusedSampleKernelConfig,
    FusedSampleKernelInput, FusedSampleSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// 每行 logits 取最大的 top_k 个 → `deep_select_logits_topk`。logits: [rows, columns]。返回 [rows, top_k] 的分数（ID 在旁边，同样大）。
pub fn select_logits_topk(name: &str, logits: Tensor, top_k: u32, sorted: bool) -> Tensor {
    let info = dsl::tensor_info(logits);
    let description = SelectLogitsTopkOpDescription {
        config: DeepSelectLogitsTopkKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_columns: info.last_fixed_dimension().clone(), top_k, sorted, dtype: info.dtype },
        row_count_source: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.values"), shape: vec![info.shape[0].clone(), Extent::Fixed(Dim::lit(top_k))], dtype: info.dtype };
    dsl::record_op(name, Box::new(description), vec![logits], vec![output], vec![])[0]
}

struct SelectLogitsTopkOpDescription {
    config: DeepSelectLogitsTopkKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for SelectLogitsTopkOpDescription {
    fn fold_key(&self) -> String {
        format!("deep_select_logits_topk {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DeepSelectLogitsTopkSpec>(call_name, config.compute_dtype())?;
        let kernel = DeepSelectLogitsTopkKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSelectLogitsTopkOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltSelectLogitsTopkOp {
    name: String,
    kernel: DeepSelectLogitsTopkKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltSelectLogitsTopkOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, DeepSelectLogitsTopkKernelInput { num_rows: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// 采样前开着哪些过滤。
#[derive(Clone, Copy, Debug, Default)]
pub struct SamplingFilters {
    pub top_p: bool,
    pub top_k: bool,
}

/// 一次发射里做 softmax、过滤、采样 → `fused_sample`；`rejects` 时每行还拿 draft 的 token 做拒绝采样。
/// candidates: [rows, 候选数]。返回每行一个 token。
pub fn fused_sample(name: &str, candidates: Tensor, filters: SamplingFilters, rejects: bool) -> Tensor {
    let info = dsl::tensor_info(candidates);
    let description = FusedSampleOpDescription {
        config: FusedSampleKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_columns: info.last_fixed_dimension().clone(),
            reject_sampling: rejects,
            top_p_filter: filters.top_p,
            top_k_filter: filters.top_k,
            dtype: info.dtype,
        },
        row_count_source: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.token_ids"), shape: vec![info.shape[0].clone(), Extent::Fixed(Dim::lit(1))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(description), vec![candidates], vec![output], vec![])[0]
}

struct FusedSampleOpDescription {
    config: FusedSampleKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for FusedSampleOpDescription {
    fn fold_key(&self) -> String {
        format!("fused_sample {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<FusedSampleSpec>(call_name, config.compute_dtype())?;
        let kernel = FusedSampleKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltFusedSampleOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltFusedSampleOp {
    name: String,
    kernel: FusedSampleKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltFusedSampleOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, FusedSampleKernelInput { num_rows: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}
