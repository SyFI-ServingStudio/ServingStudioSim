//! 融合的 all-reduce + 残差加 + RMSNorm → L1 `all_reduce_residual_rms_norm`（FlashInfer / TRT-LLM 的 allreduce_fusion）。
//! 行数超过 kernel 的上限（[`fused_all_reduce_norm_max_rows`]）时引擎退回分开的 all-reduce 和 norm，由模型用 `dsl::when` 写。

use crate::timing::bridge::DType;
use crate::timing::kernels::{AllReduceResidualRmsNormKernel, AllReduceResidualRmsNormKernelConfig, AllReduceResidualRmsNormKernelInput, AllReduceResidualRmsNormSpec};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{BatchPredicate, IterationBatch, RowCountSource};
use crate::unison::dsl::{self, NewOutput, Tensor};
use crate::unison::op::{self, eval_atomic_op, BuiltOp, CommunicationGroup, OpDescription};

fn config(gpu_name: String, hidden: u32, dtype: DType, group: CommunicationGroup, fused_token_limit: Option<u32>) -> AllReduceResidualRmsNormKernelConfig {
    AllReduceResidualRmsNormKernelConfig {
        backends: Vec::new(),
        gpu_name,
        num_gpus: group.rank_count,
        hidden_dim: hidden,
        dtype,
        fabric: group.fabric,
        strategy: "auto".to_string(),
        launch_with_pdl: true,
        fp32_acc: true,
        fused_token_limit,
    }
}

/// 一次融合发射最多多少行：fused_token_limit 给了就用它，否则按 FlashInfer 的消息上限推。
pub fn fused_all_reduce_norm_max_rows(hidden: &Dim, dtype: DType, group: CommunicationGroup, fused_token_limit: Option<u32>) -> u32 {
    AllReduceResidualRmsNormSpec::max_fused_tokens(&config(dsl::gpu_name(), hidden.get(), dtype, group, fused_token_limit))
}

/// 各 rank 的部分和 partial [rows, hidden] 求和、加进残差流 residual、再过下一个子层的 RMSNorm。返回 (新的残差流, norm 后的激活)。
pub fn all_reduce_residual_rms_norm(name: &str, partial: Tensor, residual: Tensor, norm_weight: Tensor, group: CommunicationGroup, fused_token_limit: Option<u32>)
    -> (Tensor, Tensor) {
    let partial_info = dsl::tensor_info(partial);
    let hidden = partial_info.last_fixed_dimension();
    let op_description = AllReduceResidualRmsNormOpDescription {
        config: config(dsl::gpu_name(), hidden.get(), partial_info.dtype, group, fused_token_limit),
        row_count_source: partial_info.row_count_source(),
    };
    let output = |part: &str| NewOutput { name: format!("{name}.{part}"), shape: partial_info.shape.clone(), dtype: partial_info.dtype };
    let outputs = dsl::record_op(name, Box::new(op_description), vec![partial, residual, norm_weight], vec![output("residual"), output("normed")], vec![]);
    (outputs[0], outputs[1])
}

/// [`all_reduce_then_norm`] 里通信调用的名字。
pub struct AllReduceNormNames<'a> {
    pub all_reduce: &'a str,
    /// None：这个部署没有融合 kernel，总是拆开。
    pub fused: Option<&'a str>,
}

/// 一次“求和、加残差、norm”的边界：行数不超过融合 kernel 的上限时发射 names.fused，否则发射 names.all_reduce，再由 separate_norm 发射
/// 拆开时的 norm（输入是求和后的张量；引擎拆开时不另计 norm 就原样返回）。组只有一个 rank 时只有 separate_norm；空批次什么都不发射。
/// 返回 (新的残差流, norm 后的激活)。拆开时的残差加法由 separate_norm 决定计不计。
pub fn all_reduce_then_norm(names: &AllReduceNormNames, partial: Tensor, residual: Tensor, norm_weight: Tensor, group: CommunicationGroup, fused_token_limit: Option<u32>,
    separate_norm: impl Fn(Tensor) -> Tensor) -> (Tensor, Tensor) {
    let partial_info = dsl::tensor_info(partial);
    let rows = partial_info.row_count_source();
    let has_rows = BatchPredicate::row_count_at_most(rows, 0).negated();
    if group.rank_count == 1 {
        return (partial, dsl::when(&has_rows, || separate_norm(partial)));
    }
    let Some(fused) = names.fused else {
        let summed = op::all_reduce(names.all_reduce, partial, group);
        return (summed, dsl::when(&has_rows, || separate_norm(summed)));
    };
    let fused_max_rows = fused_all_reduce_norm_max_rows(partial_info.last_fixed_dimension(), partial_info.dtype, group, fused_token_limit);
    let runs_fused = BatchPredicate::row_count_at_most(rows, fused_max_rows);
    let separate = &runs_fused.negated();
    let summed = dsl::when(separate, || op::all_reduce(names.all_reduce, partial, group));
    let (fused_residual, fused_normed) = dsl::when(&runs_fused, || dsl::when(&has_rows, || {
        all_reduce_residual_rms_norm(fused, partial, residual, norm_weight, group, fused_token_limit)
    }));
    let normed = dsl::when(separate, || separate_norm(summed));
    (dsl::select(&runs_fused, fused_residual, summed, &format!("{fused}.selected_residual")),
        dsl::select(&runs_fused, fused_normed, normed, &format!("{fused}.selected_normed")))
}

struct AllReduceResidualRmsNormOpDescription {
    config: AllReduceResidualRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for AllReduceResidualRmsNormOpDescription {
    fn fold_key(&self) -> String {
        format!("all_reduce_residual_rms_norm {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<AllReduceResidualRmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = AllReduceResidualRmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltAllReduceResidualRmsNormOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltAllReduceResidualRmsNormOp {
    name: String,
    kernel: AllReduceResidualRmsNormKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltAllReduceResidualRmsNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, AllReduceResidualRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}
