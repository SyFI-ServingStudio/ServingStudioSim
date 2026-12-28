//! Sparse MLA over sliding-window KV plus (optionally) the top-k of compressed KV; q's RoPE and output quantization are in the same launch:
//! - [`compressed_sparse_mla_prefill`] / [`compressed_sparse_mla_decode`] → L1 `compressed_sparse_mla_rope_cast`;
//! - [`sparse_mla_norm_rope_cast_prefill`] → L1 `sparse_mla_norm_rope_cast_prefill` (KV already read from the cache into contiguous bf16).

use crate::timing::bridge::DType;
use crate::timing::kernels::compressed_sparse_mla_rope_cast::prefill_chunk_plan;
use crate::timing::kernels::{CompressedSparseMlaRopeCastKernel, CompressedSparseMlaRopeCastKernelConfig, CompressedSparseMlaRopeCastKernelInput, CompressedSparseMlaRopeCastSpec, SparseMlaNormRopeCastPrefillKernel, SparseMlaNormRopeCastPrefillKernelConfig, SparseMlaNormRopeCastPrefillKernelInput, SparseMlaNormRopeCastPrefillSpec};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge, Probe};
use crate::unison::batch::IterationBatch;
use crate::unison::dsl::{self, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, SlotLaunches};

/// Attention geometry and the formats of the two caches. The head count follows from the query width.
#[derive(Clone, Debug)]
pub struct WindowedSparseMla {
    pub head_dim: Dim,
    pub rope_dim: Dim,
    pub window_size: u32,
    /// 0: sliding window only.
    pub compress_ratio: u32,
    pub index_topk: u32,
    pub swa_cache_format: &'static str,
    pub compressed_cache_format: &'static str,
    pub output_dtype: DType,
}

/// Inputs to the engine's rule for splitting a batch of prefill requests into launches.
#[derive(Clone, Copy, Debug)]
pub struct PrefillChunkPlanner {
    pub max_model_len: u32,
    pub max_num_batched_tokens: u32,
    pub prefill_chunk_size: u32,
}

/// The batch's prefill requests: (query rows, context including the query).
fn query_context_pairs(batch: &IterationBatch) -> Vec<(u32, u32)> {
    batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| (append, prefix + append)).collect()
}

fn heads(name: &str, query: Tensor, attention: &WindowedSparseMla) -> Dim {
    let width = dsl::tensor_info(query).last_fixed_dimension().clone();
    assert_eq!(width.get() % attention.head_dim.get(), 0, "{name}: query width should be heads·head_dim");
    width / attention.head_dim.clone()
}

fn check_output(name: &str, query: Tensor, attention: &WindowedSparseMla, output: Tensor) {
    assert_eq!((output.shape(), output.dtype()), (query.shape(), attention.output_dtype), "{name}: output should have the query's shape and the attention's output dtype");
}

fn record(name: &str, mode: &str, query: Tensor, index: Option<Tensor>, attention: &WindowedSparseMla, planner: Option<PrefillChunkPlanner>, output: Tensor) {
    check_output(name, query, attention, output);
    let description = CompressedSparseMlaOpDescription {
        config: CompressedSparseMlaRopeCastKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            mode: mode.to_string(),
            compress_ratio: attention.compress_ratio,
            window_size: attention.window_size,
            index_topk: attention.index_topk,
            num_heads: heads(name, query, attention),
            head_dim: attention.head_dim.clone(),
            rope_dim: attention.rope_dim.clone(),
            q_dtype: query.dtype(),
            swa_cache_format: attention.swa_cache_format.to_string(),
            compressed_cache_format: if attention.compress_ratio == 0 { "none".to_string() } else { attention.compressed_cache_format.to_string() },
            output_dtype: attention.output_dtype,
        },
        planner,
    };
    let mut reads = vec![query];
    reads.extend(index);
    dsl::record_op(name, Box::new(description), reads, vec![], vec![output]);
}

/// The batch's prefill requests: the engine splits them into launches by planner, and the times add up. query is [rows, heads·head_dim];
/// index is each row's top-k (absent at ratio 0). output is shared by the whole batch; this writes the prefill rows.
pub fn compressed_sparse_mla_prefill(name: &str, query: Tensor, index: Option<Tensor>, attention: &WindowedSparseMla, planner: PrefillChunkPlanner, output: Tensor) {
    record(name, "prefill", query, index, attention, Some(planner), output);
}

/// The batch's decode requests: each row is one (1, context) request; one launch, written into output's decode rows.
pub fn compressed_sparse_mla_decode(name: &str, query: Tensor, index: Option<Tensor>, attention: &WindowedSparseMla, output: Tensor) {
    record(name, "decode", query, index, attention, None, output);
}

struct CompressedSparseMlaOpDescription {
    config: CompressedSparseMlaRopeCastKernelConfig,
    /// Prefill only.
    planner: Option<PrefillChunkPlanner>,
}

impl OpDescription for CompressedSparseMlaOpDescription {
    fn fold_key(&self) -> String {
        format!("compressed_sparse_mla_rope_cast {:?} planner={:?}", self.config, self.planner)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<CompressedSparseMlaRopeCastSpec>(call_name, config.compute_dtype())?;
        let kernel = CompressedSparseMlaRopeCastKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltCompressedSparseMlaOp { name, kernel, planner: self.planner }))
    }
}

struct BuiltCompressedSparseMlaOp {
    name: String,
    kernel: CompressedSparseMlaRopeCastKernel,
    planner: Option<PrefillChunkPlanner>,
}

impl BuiltCompressedSparseMlaOp {
    /// Requests of this part, (query rows, context including the query). Decode has one per row: a verify row sees the context before it.
    fn requests(&self, batch: &IterationBatch) -> Vec<(u32, u32)> {
        if self.planner.is_some() {
            return query_context_pairs(batch);
        }
        batch.decode_requests.iter()
            .flat_map(|request| (0..request.query_len).map(|row| (1, request.kv_len - request.query_len + row + 1)))
            .collect()
    }
    /// The engine splits prefill into several launches; decode is one.
    fn launches(&self, batch: &IterationBatch) -> impl Iterator<Item = CompressedSparseMlaRopeCastKernelInput> {
        let (requests, config) = (self.requests(batch), &self.kernel.config);
        let chunks = match self.planner {
            _ if requests.is_empty() => Vec::new(),
            Some(planner) => prefill_chunk_plan(&requests, config.compress_ratio, config.window_size, planner.max_model_len, planner.max_num_batched_tokens, planner.prefill_chunk_size),
            None => std::iter::once(0..requests.len()).collect(),
        };
        chunks.into_iter().map(move |chunk| CompressedSparseMlaRopeCastKernelInput { query_context_pairs: requests[chunk].to_vec() })
    }
}

impl BuiltOp for BuiltCompressedSparseMlaOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let mut metrics = LeafMetrics::ZERO;
        if active {
            self.launches(batch).for_each(|input| metrics.add_fanin(self.kernel.eval(&input)));
        }
        evaluator.push(metrics, || CompressedSparseMlaRopeCastKernelInput { query_context_pairs: self.requests(batch) }.into());
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        !self.requests(batch).is_empty()
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<SlotLaunches> {
        Some(SlotLaunches { inputs: self.launches(batch).map(Into::into).collect(), repeat: 1, restricted_backends: Vec::new() })
    }
}

/// The batch's prefill requests in one launch; window and compressed kv are bf16 already read into contiguous memory. index is [rows,
/// window + top-k]. value_groups is the output projection's group count (L1 `n_wv_group`). output is shared by the batch; this fills its
/// prefill rows.
pub fn sparse_mla_norm_rope_cast_prefill(name: &str, query: Tensor, kv: &[Tensor], index: Option<Tensor>, attention: &WindowedSparseMla, value_groups: u32,
    max_rows: u32, max_context: u32, output: Tensor) {
    check_output(name, query, attention, output);
    let description = SparseMlaNormRopeCastPrefillOpDescription {
        config: SparseMlaNormRopeCastPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            window_size: attention.window_size,
            compress_ratio: attention.compress_ratio,
            index_topk: if attention.compress_ratio == 0 { 0 } else { attention.index_topk },
            num_heads: heads(name, query, attention),
            head_dim: attention.head_dim.clone(),
            rope_dim: attention.rope_dim.clone(),
            n_wv_group: value_groups,
            enable_q_norm: false,
            q_dtype: query.dtype(),
            kv_dtype: DType::Bf16,
            output_dtype: attention.output_dtype,
            max_tokens_per_rank: max_rows,
            max_context,
        },
    };
    let mut reads = vec![query];
    reads.extend_from_slice(kv);
    reads.extend(index);
    dsl::record_op(name, Box::new(description), reads, vec![], vec![output]);
}

struct SparseMlaNormRopeCastPrefillOpDescription {
    config: SparseMlaNormRopeCastPrefillKernelConfig,
}

impl OpDescription for SparseMlaNormRopeCastPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("sparse_mla_norm_rope_cast_prefill {:?}", self.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<SparseMlaNormRopeCastPrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = SparseMlaNormRopeCastPrefillKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSparseMlaNormRopeCastPrefillOp { name, kernel }))
    }
}

struct BuiltSparseMlaNormRopeCastPrefillOp {
    name: String,
    kernel: SparseMlaNormRopeCastPrefillKernel,
}

impl BuiltOp for BuiltSparseMlaNormRopeCastPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, SparseMlaNormRopeCastPrefillKernelInput { query_context_pairs: query_context_pairs(batch) }, active, evaluator);
    }
}
