//! Hyper-connection (HC) with a low-rank gate → L1 `hc_combine_norm`, `hc_combine`, `grouped_rms_norm`, `scaled_silu`, `hc_gate_mix`.
//!
//! The residual stream is [rows, stream_count·hidden], one stream per `hidden` columns. A sublayer output stays a [`PendingCombine`] until
//! the next HC module's first kernel writes it back and also applies each stream's RMSNorm. The three `hc_*` kernels share config and
//! Input with mHC.

use std::marker::PhantomData;

use crate::timing::kernels::engine::{Kernel, KernelSpec};
use crate::timing::kernels::{
    GroupedRmsNormKernel, GroupedRmsNormKernelConfig, GroupedRmsNormKernelInput, GroupedRmsNormSpec, HcCombineNormSpec, HcCombineSpec, HcGateMixSpec,
    MhcRmsNormKernelConfig, MhcRmsNormKernelInput, ScaledSiluKernel, ScaledSiluKernelConfig, ScaledSiluKernelInput, ScaledSiluSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// A sublayer output not yet written back to the residual stream.
#[derive(Clone, Copy, Debug)]
pub struct PendingCombine {
    /// [rows, hidden].
    pub sublayer_output: Tensor,
    /// Write-back logits per stream [rows, stream_count]; None means every stream's coefficient is 1.
    pub injection: Option<Tensor>,
}

impl PendingCombine {
    fn reads(self) -> impl Iterator<Item = Tensor> {
        [Some(self.sublayer_output), self.injection].into_iter().flatten()
    }
}

/// Writes `pending` back to the streams (in place) and returns their RMSNorm [rows, stream_count·hidden]. weight: [stream_count, hidden].
pub fn hc_combine_norm(name: &str, pending: PendingCombine, streams: Tensor, weight: Tensor) -> Tensor {
    let info = dsl::tensor_info(streams);
    let output = NewOutput { name: format!("{name}.output"), shape: info.shape.clone(), dtype: info.dtype };
    let reads = pending.reads().chain([streams, weight]).collect();
    let stream_count = dsl::tensor_info(weight).shape[0].fixed().get();
    dsl::record_op(name, Box::new(StreamOpDescription::<HcCombineNormSpec>::new(name, streams, stream_count)), reads, vec![output], vec![streams])[0]
}

/// Only writes `pending` back to the streams (in place), for when the next reader of the streams is not an HC module.
pub fn hc_combine(name: &str, pending: PendingCombine, streams: Tensor, stream_count: u32) {
    let reads = pending.reads().chain([streams]).collect();
    dsl::record_op(name, Box::new(StreamOpDescription::<HcCombineSpec>::new(name, streams, stream_count)), reads, vec![], vec![streams]);
}

/// Averages the normalized streams, weighted by the gate, into the sublayer input [rows, hidden]. gate has the shape of normed_streams.
pub fn hc_gate_mix(name: &str, normed_streams: Tensor, gate: Tensor, stream_count: u32) -> Tensor {
    let info = dsl::tensor_info(normed_streams);
    dsl::expect_shape(name, gate, &info.shape);
    let output = NewOutput { name: format!("{name}.output"), shape: vec![info.shape[0].clone(), Extent::Fixed(info.last_fixed_dimension().clone() / stream_count)], dtype: info.dtype };
    dsl::record_op(name, Box::new(StreamOpDescription::<HcGateMixSpec>::new(name, normed_streams, stream_count)), vec![normed_streams, gate], vec![output], vec![])[0]
}

/// Splits each row into groups and applies RMSNorm to each group. weight is [group count, group width]. The output has the input's shape.
pub fn grouped_rms_norm(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    let info = dsl::tensor_info(input);
    let (group_count, group_width) = weight_groups(weight);
    assert_eq!(info.last_fixed_dimension().get(), group_count * group_width.get(), "{name}: the input must be group count · group width wide");
    let op_description = GroupedRmsNormOpDescription {
        config: GroupedRmsNormKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden_size: group_width, num_groups: group_count, hidden_dtype: info.dtype },
        row_count_source: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: info.shape.clone(), dtype: info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![input, weight], vec![output], vec![])[0]
}

/// Divides the input by a constant, then applies SiLU. The constant does not affect the time, so it is not in the config.
pub fn scaled_silu(name: &str, input: Tensor) -> Tensor {
    let info = dsl::tensor_info(input);
    let op_description = ScaledSiluOpDescription {
        config: ScaledSiluKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), width: info.last_fixed_dimension().clone(), hidden_dtype: info.dtype },
        row_count_source: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: info.shape.clone(), dtype: info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![input], vec![output], vec![])[0]
}

fn weight_groups(weight: Tensor) -> (u32, Dim) {
    let info = dsl::tensor_info(weight);
    let [group_count, group_width] = info.shape.as_slice() else { panic!("{} must be [group count, group width]", info.name) };
    (group_count.fixed().get(), group_width.fixed().clone())
}

/// The three `hc_*` kernels: the config is the stream shape and the Input is the row count; only the L1 kind differs.
struct StreamOpDescription<Spec> {
    config: MhcRmsNormKernelConfig,
    row_count_source: RowCountSource,
    spec: PhantomData<fn() -> Spec>,
}

impl<Spec> StreamOpDescription<Spec> {
    fn new(name: &str, streams: Tensor, stream_count: u32) -> Self {
        let info = dsl::tensor_info(streams);
        let width = info.last_fixed_dimension().clone();
        assert_eq!(width.get() % stream_count, 0, "{name}: stream width {} is not a multiple of the stream count {stream_count}", width.get());
        StreamOpDescription {
            config: MhcRmsNormKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden_size: width / stream_count, hc_mult: stream_count, hidden_dtype: info.dtype },
            row_count_source: info.row_count_source(),
            spec: PhantomData,
        }
    }
}

impl<Spec> OpDescription for StreamOpDescription<Spec>
where
    Spec: KernelSpec<Config = MhcRmsNormKernelConfig, Input = MhcRmsNormKernelInput>,
{
    fn fold_key(&self) -> String {
        format!("{} {:?} num_tokens={:?}", Spec::KIND, self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<Spec>(call_name, config.compute_dtype())?;
        let kernel = Kernel::<Spec>::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltStreamOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltStreamOp<Spec: KernelSpec> {
    name: String,
    kernel: Kernel<Spec>,
    row_count_source: RowCountSource,
}

impl<Spec> BuiltOp for BuiltStreamOp<Spec>
where
    Spec: KernelSpec<Config = MhcRmsNormKernelConfig, Input = MhcRmsNormKernelInput>,
{
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MhcRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

struct GroupedRmsNormOpDescription {
    config: GroupedRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for GroupedRmsNormOpDescription {
    fn fold_key(&self) -> String {
        format!("grouped_rms_norm {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GroupedRmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = GroupedRmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGroupedRmsNormOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltGroupedRmsNormOp {
    name: String,
    kernel: GroupedRmsNormKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltGroupedRmsNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, GroupedRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

struct ScaledSiluOpDescription {
    config: ScaledSiluKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for ScaledSiluOpDescription {
    fn fold_key(&self) -> String {
        format!("scaled_silu {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<ScaledSiluSpec>(call_name, config.compute_dtype())?;
        let kernel = ScaledSiluKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltScaledSiluOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltScaledSiluOp {
    name: String,
    kernel: ScaledSiluKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltScaledSiluOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, ScaledSiluKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}
