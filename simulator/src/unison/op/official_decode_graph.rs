//! Four L1 kinds the vendor (MSA) measured launch by launch in its own decode graph: `official_target_attention`, `official_target_moe`,
//! `official_verify_head`, `official_dspark`. A launch is one whole fused kernel of the graph (weights, KV and cross-rank exchange are
//! inside it, as the config describes), so the signatures only have the hidden states and tokens it reads and writes, not the weights.
//!
//! A graph is captured per range of request counts: a launch has a different specialization in each range, picked at run time by
//! request count ([`BatchDispatch`], sharing one slot).

use crate::unison::op::compound::batch_dispatch::BatchDispatch;
use crate::unison::op::compound::Op;
use crate::timing::kernels::engine::{Kernel, KernelSpec};
use crate::timing::kernels::{
    OfficialDsparkKernel, OfficialDsparkKernelConfig, OfficialDsparkKernelInput, OfficialDsparkSpec, OfficialTargetAttentionKernelConfig,
    OfficialTargetAttentionKernelInput, OfficialTargetAttentionSpec, OfficialTargetMoeKernel, OfficialTargetMoeKernelConfig, OfficialTargetMoeKernelInput,
    OfficialTargetMoeSpec, OfficialVerifyHeadKernelConfig, OfficialVerifyHeadKernelInput, OfficialVerifyHeadSpec,
};
use crate::timing::slot_input::OfficialMoeLayersLog;
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge, Probe, SlotInput};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};
use std::sync::Arc;

/// A launch's specialization for one range of request counts.
#[derive(Clone, Debug)]
pub struct CapturedSegment<Config> {
    pub min_requests: u32,
    pub max_requests: u32,
    pub config: Config,
}

/// An attention or indexer launch in a target layer: updates hidden and the selected blocks in place. The Input is each request's
/// context before this step (`kv_len` of the batch's decode requests).
pub fn official_target_attention(name: &str, segments: Vec<CapturedSegment<OfficialTargetAttentionKernelConfig>>, hidden: Tensor, selected_blocks: Tensor) {
    let input = |batch: &IterationBatch| OfficialTargetAttentionKernelInput { histories: batch.decode_kv_lens() };
    dsl::record_op(name, Box::new(SegmentedDescription::<OfficialTargetAttentionSpec> { segments, input }), vec![hidden], vec![], vec![hidden, selected_blocks]);
}

/// One launch of the verify graph's input, LM head or finish: reads `reads` and produces a tensor [reads[0]'s rows, output].
pub fn official_verify_head(name: &str, segments: Vec<CapturedSegment<OfficialVerifyHeadKernelConfig>>, reads: Vec<Tensor>, output: NewOutput) -> Tensor {
    let input = |batch: &IterationBatch| OfficialVerifyHeadKernelInput { batch_size: batch.request_count };
    dsl::record_op(name, Box::new(SegmentedDescription::<OfficialVerifyHeadSpec> { segments, input }), reads, vec![output], vec![])[0]
}

struct SegmentedDescription<Spec: KernelSpec> {
    segments: Vec<CapturedSegment<Spec::Config>>,
    input: fn(&IterationBatch) -> Spec::Input,
}

impl<Spec: KernelSpec + 'static> OpDescription for SegmentedDescription<Spec>
where
    Kernel<Spec>: Probe<Input = Spec::Input>,
    Spec::Input: Clone + Into<SlotInput>,
{
    fn fold_key(&self) -> String {
        format!("{} {:?}", Spec::KIND, self.segments)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let variants = self.segments.iter()
            .map(|segment| {
                let mut config = segment.config.clone();
                config.set_backends(backend_defaults.backends_for::<Spec>(call_name, config.compute_dtype())?);
                let variant = format!("{name}.b{}_{}", segment.min_requests, segment.max_requests);
                let kernel = Kernel::<Spec>::build(variant.clone(), config, bridge)?;
                Ok((segment.min_requests, segment.max_requests, Op::new(variant, Arc::new(kernel))))
            })
            .collect::<Result<Vec<_>, BuildError>>()?;
        Ok(Box::new(BuiltSegmentedOp { dispatch: BatchDispatch::new(name, variants), input: self.input }))
    }
}

struct BuiltSegmentedOp<K: Probe> {
    dispatch: BatchDispatch<K>,
    input: fn(&IterationBatch) -> K::Input,
}

impl<K: Probe> BuiltOp for BuiltSegmentedOp<K>
where
    BatchDispatch<K>: Send + Sync,
    K::Input: Clone + Into<SlotInput>,
{
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.dispatch.compile(builder)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        if active {
            self.dispatch.eval(batch.request_count, &(self.input)(batch), evaluator);
        } else {
            evaluator.push(LeafMetrics::ZERO, || (self.input)(batch).into());
        }
    }
}

/// The FFN launches of consecutive layers. They use the same kernel but this batch hits a different number of distinct experts in
/// each layer: each layer is priced once and the slot holds the mean. The caller puts it in a
/// [`repeat`](crate::unison::op::repeat) over these layers, which multiplies it back to their sum.
#[derive(Clone, Debug)]
pub struct OfficialMoeLayers {
    pub first_layer: u32,
    /// `[requests - 1][layer]`: how many distinct experts the verify rows of a batch hit in total.
    pub distinct_experts: Vec<Vec<u32>>,
    /// The price also depends on the context length (graphs that serve a single request).
    pub depends_on_history: bool,
}

pub fn official_target_moe(name: &str, config: OfficialTargetMoeKernelConfig, layers: OfficialMoeLayers, hidden: Tensor) {
    dsl::record_op(name, Box::new(MoeDescription { config, layers }), vec![hidden], vec![], vec![hidden]);
}

struct MoeDescription {
    config: OfficialTargetMoeKernelConfig,
    layers: OfficialMoeLayers,
}

impl OpDescription for MoeDescription {
    fn fold_key(&self) -> String {
        format!("official_target_moe {:?} {:?}", self.config, self.layers)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<OfficialTargetMoeSpec>(call_name, config.compute_dtype())?;
        let kernel = OfficialTargetMoeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMoeOp { name, kernel, layers: self.layers.clone() }))
    }
}

struct BuiltMoeOp {
    name: String,
    kernel: OfficialTargetMoeKernel,
    layers: OfficialMoeLayers,
}

impl BuiltOp for BuiltMoeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let batch_size = batch.request_count;
        let history_tokens = if self.layers.depends_on_history { batch.decode_requests[0].kv_len } else { 0 };
        let distinct_experts_by_layer = &self.layers.distinct_experts[batch_size as usize - 1];
        let mut average = LeafMetrics::ZERO;
        if active {
            for &distinct_experts in distinct_experts_by_layer {
                average.add_fanin(self.kernel.eval(&OfficialTargetMoeKernelInput { batch_size, history_tokens, distinct_experts }));
            }
            average.scale(1.0 / distinct_experts_by_layer.len() as f32);
        }
        evaluator.push(average, || {
            OfficialMoeLayersLog { batch_size, first_layer: self.layers.first_layer, history_tokens, distinct_experts_by_layer: distinct_experts_by_layer.clone() }.into()
        });
    }
}

/// One launch of the draft graph: reads rows and produces a tensor [rows' rows, output]. `work` is the total work of all requests
/// (retired rows, or context in the window), which the kernel prices by its mean per request; None is a launch with fixed work.
pub fn official_dspark(name: &str, config: OfficialDsparkKernelConfig, work: Option<RowCountSource>, rows: Tensor, output: Vec<Extent>) -> Tensor {
    let output = NewOutput { name: format!("{name}.output"), shape: output, dtype: rows.dtype() };
    dsl::record_op(name, Box::new(DsparkDescription { config, work }), vec![rows], vec![output], vec![])[0]
}

struct DsparkDescription {
    config: OfficialDsparkKernelConfig,
    work: Option<RowCountSource>,
}

impl OpDescription for DsparkDescription {
    fn fold_key(&self) -> String {
        format!("official_dspark {:?} work={:?}", self.config, self.work)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<OfficialDsparkSpec>(call_name, config.compute_dtype())?;
        OfficialDsparkSpec::validate_config(&config).map_err(|error| BuildError::FitFailed { kind: OfficialDsparkSpec::KIND, reason: error.to_string() })?;
        let kernel = OfficialDsparkKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltDsparkOp { name, kernel, work: self.work }))
    }
}

struct BuiltDsparkOp {
    name: String,
    kernel: OfficialDsparkKernel,
    work: Option<RowCountSource>,
}

impl BuiltOp for BuiltDsparkOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let requests = batch.request_count;
        let total_work = self.work.map_or(0, |work| batch.resolve_row_count(work));
        let work_per_request = if requests == 0 { 0.0 } else { f64::from(total_work) / f64::from(requests) };
        eval_atomic_op(&self.kernel, OfficialDsparkKernelInput { batch_size: requests, work_per_request }, active, evaluator);
    }
}
