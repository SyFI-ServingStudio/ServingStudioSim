//! Two fused kernels with short convolution around a sublayer. Before attention, the QKV projection output goes through short
//! convolution, norm and the KV write → L1 `sconv_qkvr_prep`. On the sublayer output, reduce-scatter + short convolution +
//! all-gather + residual add + RMSNorm → L1 `rs_sconv_ag_residual_rms_norm`.

use crate::unison::dsl::Extent;
use crate::timing::kernels::{
    RsSconvAgResidualRmsNormKernel, RsSconvAgResidualRmsNormKernelConfig, RsSconvAgResidualRmsNormKernelInput, RsSconvAgResidualRmsNormSpec, SconvQkvrPrepKernel, SconvQkvrPrepKernelConfig, SconvQkvrPrepKernelInput, SconvQkvrPrepSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};
use crate::unison::op::{CommunicationGroup, VarlenAttentionHeads};

/// Relative position features: `width` numbers per query head, covering `extent` distances.
#[derive(Clone, Copy, Debug)]
pub struct RelativeFeature {
    pub width: u32,
    pub extent: u32,
}

/// The outputs of [`sconv_qkvr_prep`].
#[derive(Clone, Copy, Debug)]
pub struct PreparedQuery {
    pub query: Tensor,
    pub relative: Tensor,
}

/// Applies short convolution (history in conv_state) and QK norm to the packed [rows, query + key + value +
/// query_heads·relative.width] and writes key/value to the paged KV cache, in one launch. applies_log_scaling: query is also
/// multiplied by a factor computed from the context length.
pub fn sconv_qkvr_prep(name: &str, packed: Tensor, conv_state: Tensor, heads: &VarlenAttentionHeads, relative: RelativeFeature, applies_log_scaling: bool,
    conv_kernel_size: u32, page_size: u32) -> PreparedQuery {
    let info = dsl::tensor_info(packed);
    let (query_heads, kv_heads, head_dim) = (heads.query_heads.get(), heads.kv_heads.get(), heads.head_dim.get());
    let width = (query_heads + kv_heads) * head_dim + kv_heads * heads.value_head_dim.get() + query_heads * relative.width;
    assert_eq!(info.last_fixed_dimension().get(), width, "{name}: the input must be query + key + value + query_heads·relative wide");
    assert_eq!(heads.value_head_dim.get(), head_dim, "{name}: this kernel's value heads are as wide as its key heads");
    let op_description = SconvQkvrPrepOpDescription {
        config: SconvQkvrPrepKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_q_heads: query_heads,
            num_kv_heads: kv_heads,
            head_dim,
            d_rel: relative.width,
            rel_extent: relative.extent,
            apply_log_scaling: applies_log_scaling,
            sconv_kernel_size: conv_kernel_size,
            conv_block_size: conv_kernel_size,
            page_size,
            dtype: info.dtype,
        },
        row_count_source: info.row_count_source(),
    };
    let output = |part: &str, width| NewOutput { name: format!("{name}.{part}"), shape: vec![info.shape[0].clone(), Extent::Fixed(width)], dtype: info.dtype };
    let new_outputs = vec![output("query", heads.query_heads.clone() * heads.head_dim.clone()), output("relative", heads.query_heads.clone() * relative.width)];
    let outputs = dsl::record_op(name, Box::new(op_description), vec![packed, conv_state], new_outputs, vec![conv_state]);
    PreparedQuery { query: outputs[0], relative: outputs[1] }
}

/// Reduce-scatters the ranks' partial sums partial [rows, hidden] in the group, applies short convolution (history in
/// conv_state), all-gathers, adds to residual and applies the next sublayer's RMSNorm, in one launch. shared is a second partial
/// sum added along (MoE's always-on experts). Returns (new residual stream, normalized activation).
pub fn rs_sconv_ag_residual_rms_norm(name: &str, partial: Tensor, shared: Option<Tensor>, residual: Tensor, conv_state: Tensor, norm_weight: Tensor,
    conv_kernel_size: u32, group: CommunicationGroup) -> (Tensor, Tensor) {
    let info = dsl::tensor_info(partial);
    [Some(residual), shared].into_iter().flatten().for_each(|tensor| dsl::expect_shape(name, tensor, &info.shape));
    let op_description = RsSconvAgResidualRmsNormOpDescription {
        config: RsSconvAgResidualRmsNormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_gpus: group.rank_count,
            hidden_dim: info.last_fixed_dimension().get(),
            dtype: info.dtype,
            fabric: group.fabric,
            conv_kernel_size,
            has_shared: shared.is_some(),
        },
        row_count_source: info.row_count_source(),
    };
    let output = |part: &str| NewOutput { name: format!("{name}.{part}"), shape: info.shape.clone(), dtype: info.dtype };
    let reads = [partial].into_iter().chain(shared).chain([residual, conv_state, norm_weight]).collect();
    let outputs = dsl::record_op(name, Box::new(op_description), reads, vec![output("residual"), output("normed")], vec![conv_state]);
    (outputs[0], outputs[1])
}

struct SconvQkvrPrepOpDescription {
    config: SconvQkvrPrepKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for SconvQkvrPrepOpDescription {
    fn fold_key(&self) -> String {
        format!("sconv_qkvr_prep {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<SconvQkvrPrepSpec>(call_name, config.compute_dtype())?;
        let kernel = SconvQkvrPrepKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSconvQkvrPrepOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltSconvQkvrPrepOp {
    name: String,
    kernel: SconvQkvrPrepKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltSconvQkvrPrepOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, SconvQkvrPrepKernelInput { num_tokens: rows }, active, evaluator);
    }
}

struct RsSconvAgResidualRmsNormOpDescription {
    config: RsSconvAgResidualRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for RsSconvAgResidualRmsNormOpDescription {
    fn fold_key(&self) -> String {
        format!("rs_sconv_ag_residual_rms_norm {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<RsSconvAgResidualRmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = RsSconvAgResidualRmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltRsSconvAgResidualRmsNormOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltRsSconvAgResidualRmsNormOp {
    name: String,
    kernel: RsSconvAgResidualRmsNormKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltRsSconvAgResidualRmsNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, RsSconvAgResidualRmsNormKernelInput { num_tokens: rows }, active, evaluator);
    }
}
