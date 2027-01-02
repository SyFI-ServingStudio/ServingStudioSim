//! Hyper-connection (HC) with a low-rank gate → L1 `hc_combine_norm`, `hc_combine`, `grouped_rms_norm`, `scaled_silu`,
//! `hc_down_silu`, `hc_up_gate_mix`; with a linear gate per stream, the whole boundary in one launch → L1 `hc_fused_post_pre_rms_norm`.
//!
//! The residual stream is [rows, stream_count·hidden], one stream per `hidden` columns. A sublayer output stays a [`PendingCombine`] until
//! the next HC module's first kernel writes it back and also applies each stream's RMSNorm.

use std::marker::PhantomData;

use kernel::bridge::DType;
use kernel::kernels::engine::{Kernel, KernelSpec};
use kernel::kernels::{
    GroupedRmsNormKernelConfig, GroupedRmsNormKernelInput, GroupedRmsNormSpec, HcCombineKernelConfig, HcCombineNormSpec, HcCombineSpec,
    HcDownSiluSpec, HcFusedPostPreRmsNormKernelConfig, HcFusedPostPreRmsNormKernelInput, HcFusedPostPreRmsNormSpec, HcLowRankKernelConfig, HcLowRankKernelInput, HcUpGateMixSpec,
    MhcRmsNormKernelInput, ScaledSiluKernelConfig, ScaledSiluKernelInput, ScaledSiluSpec,
};
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Stash, Tensor};
use crate::{eval_atomic_op, BuiltOp, OpDescription, SingleKernelOp};

/// What a sublayer returns: [rows, hidden], or a sum the kernel that writes it back still has to make.
#[derive(Clone, Copy, Debug)]
pub struct SublayerOutput {
    pub output: Tensor,
    pub gated_addend: Option<GatedAddend>,
}

/// A second output [rows, hidden], to be added after multiplying it by the sigmoid of its gate logit [rows, 1].
#[derive(Clone, Copy, Debug, Stash)]
pub struct GatedAddend {
    pub output: Tensor,
    pub gate: Tensor,
}

impl From<Tensor> for SublayerOutput {
    fn from(output: Tensor) -> Self {
        SublayerOutput { output, gated_addend: None }
    }
}

/// A sublayer output not yet written back to the residual stream.
#[derive(Clone, Copy, Debug)]
pub struct PendingCombine {
    pub sublayer_output: SublayerOutput,
    /// Write-back logits per stream [rows, stream_count]; None means every stream's coefficient is 1.
    pub injection: Option<Tensor>,
}

impl PendingCombine {
    fn reads(self) -> impl Iterator<Item = Tensor> {
        let SublayerOutput { output, gated_addend } = self.sublayer_output;
        [Some(output), self.injection, gated_addend.map(|addend| addend.output), gated_addend.map(|addend| addend.gate)].into_iter().flatten()
    }
}

/// Writes `pending` back to the streams (in place) and returns their RMSNorm [rows, stream_count·hidden]. weight: [stream_count, hidden].
pub fn hc_combine_norm(name: &str, pending: PendingCombine, streams: Tensor, weight: Tensor) -> Tensor {
    let info = dsl::tensor_info(streams);
    let output = NewOutput { name: format!("{name}.output"), shape: info.shape.clone(), dtype: info.dtype };
    let reads = pending.reads().chain([streams, weight]).collect();
    let stream_count = dsl::tensor_info(weight).shape[0].fixed().get();
    dsl::record_op(name, Box::new(StreamOpDescription::<HcCombineNormSpec>::new(name, pending, streams, stream_count)), reads, vec![output], vec![streams])[0]
}

/// Only writes `pending` back to the streams (in place), for when the next reader of the streams is not an HC module.
pub fn hc_combine(name: &str, pending: PendingCombine, streams: Tensor, stream_count: u32) {
    let reads = pending.reads().chain([streams]).collect();
    dsl::record_op(name, Box::new(StreamOpDescription::<HcCombineSpec>::new(name, pending, streams, stream_count)), reads, vec![], vec![streams]);
}

/// The weights of a sublayer's input: the gates [2·stream_count, stream_count·hidden] (fp32), one half to mix the streams
/// and one to write the sublayer's output back, and the RMSNorm of the mix [hidden].
#[derive(Clone, Copy, Debug)]
pub struct StreamGateWeights {
    pub gates: Tensor,
    pub input_norm: Tensor,
}

/// Mixes the streams into the next sublayer's input by gates computed from them, and normalizes it. With `pending`, the same launch first
/// normalizes that output by `output_norm` and writes it back to the streams (in place), so no RMSNorm of it belongs beside this call.
/// Returns (input [rows, hidden], the logits that write the next output back [rows, stream_count], fp32).
pub fn hc_fused_post_pre_rms_norm(name: &str, pending: Option<(PendingCombine, Tensor)>, streams: Tensor, weights: StreamGateWeights, stream_count: u32) -> (Tensor, Tensor) {
    let info = dsl::tensor_info(streams);
    let width = info.last_fixed_dimension().clone();
    assert_eq!(width.get() % stream_count, 0, "{name}: stream width {} is not a multiple of the stream count {stream_count}", width.get());
    assert_eq!(dsl::tensor_info(weights.gates).dtype, DType::Fp32, "{name}: the gates are computed in fp32");
    let hidden = width / stream_count;
    let op_description = HcFusedPostPreRmsNorm {
        config: HcFusedPostPreRmsNormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden_size: hidden.clone(),
            hc_mult: stream_count,
            fused_post: pending.is_some(),
            hidden_dtype: info.dtype,
        },
        row_count_source: info.row_count_source(),
    };
    let reads = pending.into_iter().flat_map(|(pending, norm)| pending.reads().chain([norm])).chain([streams, weights.gates, weights.input_norm]).collect();
    let output = |part: &str, width: Dim, dtype| NewOutput { name: format!("{name}.{part}"), shape: vec![info.shape[0].clone(), Extent::Fixed(width)], dtype };
    let outputs = vec![output("input", hidden, info.dtype), output("injection", stream_count.into(), DType::Fp32)];
    let outputs = dsl::record_op(name, Box::new(op_description), reads, outputs, if pending.is_some() { vec![streams] } else { vec![] });
    (outputs[0], outputs[1])
}

#[derive(Clone, Debug)]
struct HcFusedPostPreRmsNorm {
    config: HcFusedPostPreRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for HcFusedPostPreRmsNorm {
    type Spec = HcFusedPostPreRmsNormSpec;

    fn config(&self) -> &HcFusedPostPreRmsNormKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> HcFusedPostPreRmsNormKernelInput {
        HcFusedPostPreRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

/// Projects the normalized streams to low_rank columns and applies SiLU to them; the same launch computes the logits that write the next
/// sublayer's output back. weight: [low_rank + stream_count and padding, stream_count·hidden]. Returns ([rows, low_rank], [rows, stream_count]).
pub fn hc_down_silu(name: &str, normed_streams: Tensor, weight: Tensor, low_rank: Dim, stream_count: u32) -> (Tensor, Tensor) {
    let info = dsl::tensor_info(normed_streams);
    let weight_info = dsl::tensor_info(weight);
    let [weight_rows, weight_width] = weight_info.shape.as_slice() else { panic!("{name}: the weight must be a matrix") };
    assert!(weight_rows.fixed().get() >= low_rank.get() + stream_count, "{name}: the weight has too few rows");
    assert_eq!(weight_width.fixed().get(), info.last_fixed_dimension().get(), "{name}: the weight must be as wide as the streams");
    let output = |part: &str, width: Dim| NewOutput { name: format!("{name}.{part}"), shape: vec![info.shape[0].clone(), Extent::Fixed(width)], dtype: info.dtype };
    let outputs = vec![output("low_rank", low_rank.clone()), output("injection", stream_count.into())];
    let outputs = dsl::record_op(name, Box::new(HcDownSilu(LowRankProjection::new(name, normed_streams, low_rank, stream_count))), vec![normed_streams, weight], outputs, vec![]);
    (outputs[0], outputs[1])
}

/// Projects the low-rank rows to a gate per stream feature and averages the normalized streams, weighted by the gate's sigmoid, into the
/// sublayer input [rows, hidden]. weight: [stream_count·hidden, low_rank].
pub fn hc_up_gate_mix(name: &str, low_rank_rows: Tensor, normed_streams: Tensor, weight: Tensor, stream_count: u32) -> Tensor {
    let info = dsl::tensor_info(normed_streams);
    let low_rank = low_rank_rows.last_dim();
    dsl::expect_shape(name, weight, &[Extent::Fixed(info.last_fixed_dimension().clone()), Extent::Fixed(low_rank.clone())]);
    let output = NewOutput { name: format!("{name}.output"), shape: vec![info.shape[0].clone(), Extent::Fixed(info.last_fixed_dimension().clone() / stream_count)], dtype: info.dtype };
    dsl::record_op(name, Box::new(HcUpGateMix(LowRankProjection::new(name, normed_streams, low_rank, stream_count))), vec![low_rank_rows, normed_streams, weight], vec![output], vec![])[0]
}

/// Splits each row into groups and applies RMSNorm to each group. weight is [group count, group width]. The output has the input's shape.
pub fn grouped_rms_norm(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    let info = dsl::tensor_info(input);
    let (group_count, group_width) = weight_groups(weight);
    assert_eq!(info.last_fixed_dimension().get(), group_count * group_width.get(), "{name}: the input must be group count · group width wide");
    let op_description = GroupedRmsNorm {
        config: GroupedRmsNormKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden_size: group_width, num_groups: group_count, hidden_dtype: info.dtype },
        row_count_source: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: info.shape.clone(), dtype: info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![input, weight], vec![output], vec![])[0]
}

/// Divides the input by a constant, then applies SiLU. The constant does not affect the time, so it is not in the config.
pub fn scaled_silu(name: &str, input: Tensor) -> Tensor {
    let info = dsl::tensor_info(input);
    let op_description = ScaledSilu {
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

/// The two combining kernels: the config is the stream shape and the Input is the row count; only the L1 kind differs.
struct StreamOpDescription<Spec> {
    config: HcCombineKernelConfig,
    row_count_source: RowCountSource,
    spec: PhantomData<fn() -> Spec>,
}

impl<Spec> StreamOpDescription<Spec> {
    fn new(name: &str, pending: PendingCombine, streams: Tensor, stream_count: u32) -> Self {
        let info = dsl::tensor_info(streams);
        let width = info.last_fixed_dimension().clone();
        assert_eq!(width.get() % stream_count, 0, "{name}: stream width {} is not a multiple of the stream count {stream_count}", width.get());
        StreamOpDescription {
            config: HcCombineKernelConfig {
                backends: Vec::new(),
                gpu_name: dsl::gpu_name(),
                hidden_size: width / stream_count,
                hc_mult: stream_count,
                gated_addend: pending.sublayer_output.gated_addend.is_some(),
                hidden_dtype: info.dtype,
            },
            row_count_source: info.row_count_source(),
            spec: PhantomData,
        }
    }
}

impl<Spec> OpDescription for StreamOpDescription<Spec>
where
    Spec: KernelSpec<Config = HcCombineKernelConfig, Input = MhcRmsNormKernelInput>,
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
    Spec: KernelSpec<Config = HcCombineKernelConfig, Input = MhcRmsNormKernelInput>,
{
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MhcRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// What the two fused projections share: config and Input. Only the L1 kind differs.
#[derive(Clone, Debug)]
struct LowRankProjection {
    config: HcLowRankKernelConfig,
    row_count_source: RowCountSource,
}

impl LowRankProjection {
    fn new(name: &str, streams: Tensor, low_rank: Dim, stream_count: u32) -> Self {
        let info = dsl::tensor_info(streams);
        let width = info.last_fixed_dimension().clone();
        assert_eq!(width.get() % stream_count, 0, "{name}: stream width {} is not a multiple of the stream count {stream_count}", width.get());
        LowRankProjection {
            config: HcLowRankKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden_size: width / stream_count, hc_mult: stream_count, low_rank, hidden_dtype: info.dtype },
            row_count_source: info.row_count_source(),
        }
    }
    fn input(&self, batch: &IterationBatch) -> HcLowRankKernelInput {
        HcLowRankKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

#[derive(Clone, Debug)]
struct HcDownSilu(LowRankProjection);

impl SingleKernelOp for HcDownSilu {
    type Spec = HcDownSiluSpec;

    fn config(&self) -> &HcLowRankKernelConfig {
        &self.0.config
    }
    fn input(&self, batch: &IterationBatch) -> HcLowRankKernelInput {
        self.0.input(batch)
    }
}

#[derive(Clone, Debug)]
struct HcUpGateMix(LowRankProjection);

impl SingleKernelOp for HcUpGateMix {
    type Spec = HcUpGateMixSpec;

    fn config(&self) -> &HcLowRankKernelConfig {
        &self.0.config
    }
    fn input(&self, batch: &IterationBatch) -> HcLowRankKernelInput {
        self.0.input(batch)
    }
}

#[derive(Clone, Debug)]
struct GroupedRmsNorm {
    config: GroupedRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for GroupedRmsNorm {
    type Spec = GroupedRmsNormSpec;

    fn config(&self) -> &GroupedRmsNormKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> GroupedRmsNormKernelInput {
        GroupedRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

#[derive(Clone, Debug)]
struct ScaledSilu {
    config: ScaledSiluKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for ScaledSilu {
    type Spec = ScaledSiluSpec;

    fn config(&self) -> &ScaledSiluKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> ScaledSiluKernelInput {
        ScaledSiluKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_write_back_logits_are_fp32_beside_bf16_streams() {
        drop(dsl::record("NVIDIA B200", || {
            let streams = dsl::input_port("streams", vec![Extent::BatchRows(RowCountSource::PaddedTokens), Extent::Fixed(Dim::lit(4 * 64))], DType::Bf16, false);
            let weights = StreamGateWeights {
                gates: dsl::parameter("gates", vec![8.into(), (4 * 64).into()], DType::Fp32),
                input_norm: dsl::parameter("norm", vec![64.into()], DType::Bf16),
            };
            dsl::begin_program("forward".into());
            let (input, injection) = hc_fused_post_pre_rms_norm("hc", None, streams, weights, 4);
            dsl::end_program();
            assert_eq!((input.dtype(), injection.dtype()), (DType::Bf16, DType::Fp32));
        }));
    }
}
