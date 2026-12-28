//! 投机解码 draft 模型的 op：整块 query 一次发射的滑窗 attention，和 DSpark 的 Markov 头。

use crate::unison::op::compound::dspark_markov_step::{DsparkMarkovStepConfig, DsparkMarkovStepInput, DsparkMarkovStepOp};
use crate::timing::bridge::DType;
use crate::timing::kernels::{ElementwiseKernelInput, ElementwiseSpec, SingleGemmKernelInput, SingleGemmSpec};
use crate::timing::kernels::{
    FlashinferAttnRectKernel, FlashinferAttnRectKernelConfig, FlashinferAttnRectKernelInput, FlashinferAttnRectSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dflash2DraftAttnLog, Dim, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{BuiltOp, OpDescription};
use crate::unison::op::AttentionHeads;

/// 块 attention 的一块 query 看多长的 KV。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockQueryKv {
    /// 平均上下文（向下取整）截到滑窗，再加整块自己；Input 记这次发射。
    MeanContextAndBlock,
    /// 每个请求的上下文各自截到滑窗，取平均（向上取整），块自己已在上下文里或不算；Input 记每个请求的矩形。
    ContextPerRequest,
}

/// draft 的块 attention → L1 `flashinfer_attn_rect`：每个请求（prefill 的和 decode 的）block_len 个 query 行，对自己的上下文加整块做非因果
/// attention，整个批次一次发射。请求的上下文是这一步之后目标模型的长度，KV 长见 [`BlockQueryKv`]。没有请求时写零。
///
/// reads 的第一个是 query（给行数）；key / value 不从 cache 里读时跟在后面。cache_dtype 是 kernel 里 query 和 KV 的 dtype。
/// 返回 [rows, query_heads·head_dim] 的 output_dtype。
#[allow(clippy::too_many_arguments)]
pub fn sliding_window_block_attention(name: &str, reads: &[Tensor], heads: &AttentionHeads, cache_dtype: DType, output_dtype: DType, block_len: u32,
    sliding_window: u32, kv: BlockQueryKv) -> Tensor {
    let query_info = dsl::tensor_info(reads[0]);
    let output_width = heads.query_heads.clone() * heads.head_dim.clone();
    assert!(query_info.last_fixed_dimension().get() >= output_width.get(), "{name}: {} 的宽度不够 query_heads·head_dim", query_info.name);
    let op_description = SlidingWindowBlockAttentionOpDescription {
        config: FlashinferAttnRectKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            q_dtype: cache_dtype,
            kv_dtype: cache_dtype,
            o_dtype: output_dtype,
        },
        block_len,
        sliding_window,
        kv,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![query_info.shape[0].clone(), Extent::Fixed(output_width)], dtype: output_dtype };
    dsl::record_op(name, Box::new(op_description), reads.to_vec(), vec![output], vec![])[0]
}

struct SlidingWindowBlockAttentionOpDescription {
    config: FlashinferAttnRectKernelConfig,
    block_len: u32,
    sliding_window: u32,
    kv: BlockQueryKv,
}

impl OpDescription for SlidingWindowBlockAttentionOpDescription {
    fn fold_key(&self) -> String {
        format!("flashinfer_attn_rect {:?} block_len={} sliding_window={} kv={:?}", self.config, self.block_len, self.sliding_window, self.kv)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<FlashinferAttnRectSpec>(call_name, config.compute_dtype())?;
        let kernel = FlashinferAttnRectKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSlidingWindowBlockAttentionOp { name, kernel, block_len: self.block_len, sliding_window: self.sliding_window, kv: self.kv }))
    }
}

struct BuiltSlidingWindowBlockAttentionOp {
    name: String,
    kernel: FlashinferAttnRectKernel,
    block_len: u32,
    sliding_window: u32,
    kv: BlockQueryKv,
}

/// Each request's context at its end, with every row of this iteration. Prefill requests come first.
fn request_contexts(batch: &IterationBatch) -> impl Iterator<Item = u32> + '_ {
    batch.prefill_chunk_pairs.iter().map(|&(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens)
        .chain(batch.decode_requests.iter().map(|request| request.kv_len))
}

/// The one launch the whole batch is packed into.
fn one_launch_input(batch: &IterationBatch, block_len: u32, sliding_window: u32, kv: BlockQueryKv) -> FlashinferAttnRectKernelInput {
    let num_requests = request_contexts(batch).count() as u32;
    let requests = u64::from(num_requests.max(1));
    let kv_len = match kv {
        BlockQueryKv::MeanContextAndBlock => ((request_contexts(batch).map(u64::from).sum::<u64>() / requests) as u32).min(sliding_window) + block_len,
        BlockQueryKv::ContextPerRequest => request_contexts(batch).map(|context| u64::from(context.min(sliding_window))).sum::<u64>().div_ceil(requests) as u32,
    };
    FlashinferAttnRectKernelInput { num_requests, q_len: block_len, kv_len }
}

impl BuiltOp for BuiltSlidingWindowBlockAttentionOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = one_launch_input(batch, self.block_len, self.sliding_window, self.kv);
        let metrics = if active && input.num_requests > 0 { self.kernel.eval(&input) } else { LeafMetrics::ZERO };
        evaluator.push(metrics, || match self.kv {
            BlockQueryKv::MeanContextAndBlock => input.into(),
            BlockQueryKv::ContextPerRequest => Dflash2DraftAttnLog { rectangles: request_contexts(batch).map(|context| (self.block_len, context.min(self.sliding_window))).collect() }.into(),
        });
    }
}

/// DSpark 的 Markov 头 → 现有复合 L2 op `DsparkMarkovStepOp`（gather、w2 gemm、加 bias、argmax 四个 slot）。
/// 位置之间有数据依赖，step_count 步串行、每步每请求一行，编成 `Scale{step_count}`。
/// w1: [vocab, rank]，w2: [vocab, rank]。返回 draft 出的 token id。
pub fn dspark_markov_steps(name: &str, base_logits: Tensor, w1: Tensor, w2: Tensor, step_count: u32) -> Tensor {
    let w2_info = dsl::tensor_info(w2);
    let [vocab_size, markov_rank] = [w2_info.shape[0].fixed().get(), w2_info.shape[1].fixed().get()];
    let config = DsparkMarkovStepConfig { gpu_name: dsl::gpu_name(), vocab_size, markov_rank, gemm_backends: Vec::new(), elementwise_backends: Vec::new() };
    let output = NewOutput { name: format!("{name}.token_ids"), shape: vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(Dim::param("draft_tokens", step_count))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(DsparkMarkovStepsOpDescription { config, step_count }), vec![base_logits, w1, w2], vec![output], vec![])[0]
}

struct DsparkMarkovStepsOpDescription {
    config: DsparkMarkovStepConfig,
    step_count: u32,
}

impl OpDescription for DsparkMarkovStepsOpDescription {
    fn fold_key(&self) -> String {
        format!("dspark_markov_steps {:?} ×{}", self.config, self.step_count)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        // w2 是 bf16 gemm，其余三个是字节占位。
        config.gemm_backends = backend_defaults.backends_for::<SingleGemmSpec>(call_name, Some(DType::Bf16))?;
        config.elementwise_backends = backend_defaults.backends_for::<ElementwiseSpec>(call_name, None)?;
        Ok(Box::new(BuiltDsparkMarkovStepsOp { step: DsparkMarkovStepOp::build(name, config, bridge)?, step_count: self.step_count }))
    }
}

struct BuiltDsparkMarkovStepsOp {
    step: DsparkMarkovStepOp,
    step_count: u32,
}

impl BuiltOp for BuiltDsparkMarkovStepsOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Scale { n: self.step_count, child: Box::new(self.step.compile(builder)) }
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_requests = batch.request_count;
        if active {
            self.step.eval(&DsparkMarkovStepInput { num_requests }, evaluator);
            return;
        }
        // slot 顺序照 `DsparkMarkovStepOp::compile`：gather、w2、加 bias、argmax。
        evaluator.push(LeafMetrics::ZERO, || ElementwiseKernelInput { num_tokens: num_requests }.into());
        evaluator.push(LeafMetrics::ZERO, || SingleGemmKernelInput { m: num_requests }.into());
        evaluator.push(LeafMetrics::ZERO, || ElementwiseKernelInput { num_tokens: num_requests }.into());
        evaluator.push(LeafMetrics::ZERO, || ElementwiseKernelInput { num_tokens: num_requests }.into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unison::batch::DecodeRequest;

    #[test]
    fn a_batch_of_blocks_is_priced_at_its_mean_window() {
        let launch = |contexts: &[u32]| {
            let batch = IterationBatch { decode_requests: contexts.iter().map(|&context| DecodeRequest::single(context)).collect(), ..Default::default() };
            let input = one_launch_input(&batch, 8, 2_048, BlockQueryKv::ContextPerRequest);
            (input.num_requests, input.q_len, input.kv_len)
        };
        assert_eq!(launch(&[100]), (1, 8, 100));
        // The mean 200.5, rounded up.
        assert_eq!(launch(&[100, 301]), (2, 8, 201));
        // 5000 is cut to the window before the mean: (100 + 2048) / 2.
        assert_eq!(launch(&[100, 5_000]), (2, 8, 1_074));
        assert_eq!(launch(&[]).0, 0);
    }
}
