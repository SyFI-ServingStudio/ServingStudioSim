//! 厂商（MSA）在自己的 decode 图里逐次发射测出来的四个 L1 kind：`official_target_attention`、`official_target_moe`、
//! `official_verify_head`、`official_dspark`。每次发射是图里的一整个融合 kernel（权重、KV 和跨 rank 的交换都在里面，由 config 说明），
//! 所以签名里只有它读写的 hidden states 和 token，权重不单列。
//!
//! 图按请求数的区间各捕获一份：一次发射在每个区间是不同的特化，运行时按请求数选（[`BatchDispatch`]，共用一个 slot）。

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

/// 一次发射在一段请求数上的特化。
#[derive(Clone, Debug)]
pub struct CapturedSegment<Config> {
    pub min_requests: u32,
    pub max_requests: u32,
    pub config: Config,
}

/// 一个 target 层里的 attention 或 indexer 发射：就地更新 hidden 和选中的块。Input 是每个请求这一步之前已有的上下文
/// （批次里 decode 请求的 `kv_len`）。
pub fn official_target_attention(name: &str, segments: Vec<CapturedSegment<OfficialTargetAttentionKernelConfig>>, hidden: Tensor, selected_blocks: Tensor) {
    let input = |batch: &IterationBatch| OfficialTargetAttentionKernelInput { histories: batch.decode_kv_lens() };
    dsl::record_op(name, Box::new(SegmentedDescription::<OfficialTargetAttentionSpec> { segments, input }), vec![hidden], vec![], vec![hidden, selected_blocks]);
}

/// verify 图的输入、LM head 和收尾的一次发射：读 reads，产生一个 [reads[0] 的行, output] 的张量。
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

/// 连续几层的 FFN 发射。这几层的 kernel 相同，只是各层这一批命中的不同专家数不同：每层各查一次价，slot 里是平均值，
/// 调用者把它放在盖住这几层的 [`repeat`](crate::unison::op::repeat) 里，乘回层数就是各层之和。
#[derive(Clone, Debug)]
pub struct OfficialMoeLayers {
    pub first_layer: u32,
    /// `[请求数 - 1][第几层]`：一批请求的验证行一共命中多少个不同的专家。
    pub distinct_experts: Vec<Vec<u32>>,
    /// 价格还取决于上下文长度（只服务一个请求的图）。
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

/// draft 图的一次发射：读 rows，产生 [rows 的行, output] 的张量。`work` 是全部请求合计的工作量（退役的行或窗口内的上下文），
/// kernel 按每个请求的平均计价；None 是固定工作量的发射。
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
