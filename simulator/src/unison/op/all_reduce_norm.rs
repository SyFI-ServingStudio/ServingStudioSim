//! Fused all-reduce + residual add + RMSNorm → L1 `all_reduce_residual_rms_norm` (allreduce_fusion in FlashInfer / TRT-LLM). Above its row
//! limit ([`fused_all_reduce_norm_max_rows`]) the engine launches all-reduce and norm separately; models write that with `dsl::when`.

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

/// The most rows one fused launch takes: fused_token_limit when given, otherwise derived from FlashInfer's message limit.
pub fn fused_all_reduce_norm_max_rows(hidden: &Dim, dtype: DType, group: CommunicationGroup, fused_token_limit: Option<u32>) -> u32 {
    AllReduceResidualRmsNormSpec::max_fused_tokens(&config(dsl::gpu_name(), hidden.get(), dtype, group, fused_token_limit))
}

/// Sums the ranks' partial [rows, hidden] into the residual stream, then applies the next sublayer's norm. Returns (residual, normalized).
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

/// Names of the communication calls in [`all_reduce_then_norm`].
pub struct AllReduceNormNames<'a> {
    pub all_reduce: &'a str,
    /// None: this deployment has no fused kernel and always splits.
    pub fused: Option<&'a str>,
}

/// One "sum, add residual, norm" boundary. Up to the fused kernel's row limit names.fused launches; above it names.all_reduce launches,
/// then separate_norm launches the norm on the summed tensor (or returns it as is when the engine counts no norm there) and decides whether
/// to price the residual add. A one-rank group has only separate_norm; an empty batch launches nothing. Returns (residual, normalized).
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
