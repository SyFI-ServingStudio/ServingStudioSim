//! Ops of speculative decoding's draft models: sliding-window attention with a whole query block in one launch, and DSpark's Markov head.

use crate::compound::dspark_markov_step::{DsparkMarkovStepConfig, DsparkMarkovStepInput, DsparkMarkovStepOp};
use kernel::bridge::DType;
use kernel::kernels::{ElementwiseKernelInput, ElementwiseSpec, SingleGemmKernelInput, SingleGemmSpec};
use kernel::kernels::{
    FlashinferAttnRectKernel, FlashinferAttnRectKernelConfig, FlashinferAttnRectKernelInput, FlashinferAttnRectSpec,
};
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dflash2DraftAttnLog, Dim, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge, Probe};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Approximation, Extent, NewOutput, Tensor};
use crate::{BuiltOp, OpDescription, OpLaunches};
use crate::AttentionHeads;

/// How long a KV one query block of the block attention sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockQueryKv {
    /// Each request's context clipped to the sliding window, then averaged (rounded down), plus the whole block; the Input records this launch.
    MeanContextAndBlock,
    /// Each request's context clipped to the sliding window, then averaged (rounded up); the block is already in the context or
    /// not counted. The Input records each request's rectangle.
    ContextPerRequest,
}

/// The draft's block attention → L1 `flashinfer_attn_rect`: each request (prefill and decode) has block_len query rows that
/// attend non-causally to its context plus the whole block, one launch per batch. A request's context is the target model's
/// length after this step; [`BlockQueryKv`] gives the KV length. Writes zero without requests.
///
/// reads starts with query (which gives the row count), followed by key / value when they are not read from the cache.
/// cache_dtype is the dtype of query and KV in the kernel. Returns [rows, query_heads·head_dim] in output_dtype.
#[allow(clippy::too_many_arguments)]
pub fn sliding_window_block_attention(name: &str, reads: &[Tensor], heads: &AttentionHeads, cache_dtype: DType, output_dtype: DType, block_len: u32,
    sliding_window: u32, kv: BlockQueryKv) -> Tensor {
    let query_info = dsl::tensor_info(reads[0]);
    let output_width = heads.query_heads.clone() * heads.head_dim.clone();
    assert!(query_info.last_fixed_dimension().get() >= output_width.get(), "{name}: {} is narrower than query_heads·head_dim", query_info.name);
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
    let context_in_window: u64 = request_contexts(batch).map(|context| u64::from(context.min(sliding_window))).sum();
    let kv_len = match kv {
        BlockQueryKv::MeanContextAndBlock => (context_in_window / requests) as u32 + block_len,
        BlockQueryKv::ContextPerRequest => context_in_window.div_ceil(requests) as u32,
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
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        one_launch_input(batch, self.block_len, self.sliding_window, self.kv).num_requests > 0
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of([one_launch_input(batch, self.block_len, self.sliding_window, self.kv)]))
    }
}

/// DSpark's Markov head → the composite L2 op `DsparkMarkovStepOp` (four slots: gather, w2 GEMM, bias add, argmax). Positions
/// depend on each other's data, so step_count steps run serially with one row per request each, compiled to `Scale{step_count}`.
/// w1: [vocab, rank], w2: [vocab, rank]. Returns the drafted token IDs.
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
    fn approximation(&self) -> Option<Approximation> {
        Some(Approximation::PriceOnly("the previous token's embedding row, the bias addition and the argmax are priced by the bytes they read and write; only the projection is measured"))
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        // w2 is a bf16 GEMM; the other three are byte placeholders.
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
        // Slot order as in `DsparkMarkovStepOp::compile`: gather, w2, bias add, argmax.
        evaluator.push(LeafMetrics::ZERO, || ElementwiseKernelInput { num_tokens: num_requests }.into());
        evaluator.push(LeafMetrics::ZERO, || SingleGemmKernelInput { m: num_requests }.into());
        evaluator.push(LeafMetrics::ZERO, || ElementwiseKernelInput { num_tokens: num_requests }.into());
        evaluator.push(LeafMetrics::ZERO, || ElementwiseKernelInput { num_tokens: num_requests }.into());
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        batch.request_count > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use language::batch::DecodeRequest;

    #[test]
    fn a_batch_of_blocks_is_priced_at_its_mean_window() {
        let launch_as = |contexts: &[u32], kv| {
            let batch = IterationBatch { decode_requests: contexts.iter().map(|&context| DecodeRequest::single(context)).collect(), ..Default::default() };
            let input = one_launch_input(&batch, 8, 2_048, kv);
            (input.num_requests, input.q_len, input.kv_len)
        };
        let launch = |contexts: &[u32]| launch_as(contexts, BlockQueryKv::ContextPerRequest);
        assert_eq!(launch(&[100]), (1, 8, 100));
        // The mean 200.5, rounded up.
        assert_eq!(launch(&[100, 301]), (2, 8, 201));
        // 5000 is cut to the window before the mean: (100 + 2048) / 2.
        assert_eq!(launch(&[100, 5_000]), (2, 8, 1_074));
        assert_eq!(launch(&[]).0, 0);
        // The same mean, rounded down, plus the block.
        assert_eq!(launch_as(&[512, 4_096], BlockQueryKv::MeanContextAndBlock), (2, 8, 1_280 + 8));
        assert_eq!(launch_as(&[100, 301], BlockQueryKv::MeanContextAndBlock), (2, 8, 200 + 8));
    }
}
