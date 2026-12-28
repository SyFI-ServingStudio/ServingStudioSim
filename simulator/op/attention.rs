//! Inference attention → the composite L2 op `FlashInferAttentionOp` (three slots: kv_cache_append, prefill, decode).
//!
//! Inside `dsl::when` with a false predicate, `FlashInferAttentionOp::eval` is not called: three zero metrics are written in its slot
//! order, each with the Input its rules give (built only when Inputs are recorded), and no kernel is timed.

use crate::compound::flashinfer_attention::{prefill_inputs, FlashInferAttentionConfig, FlashInferAttentionInput, FlashInferAttentionOp};
use kernel::bridge::DType;
use kernel::kernels::{FlashinferAttnDecodeKernelInput, FlashinferAttnDecodeSpec, FlashinferAttnPrefillSpec, KvCacheAppendKernelInput, KvCacheAppendSpec};
use kernel::{AttnPrefillLog, BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, LeafMetrics, PerfApiBridge};
use language::batch::{IterationBatch, RequestSet};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::{BuiltOp, OpDescription, OpLaunches};

/// Head counts on this rank. The component shards by TP before passing them in, so the formula's source stays with the `Dim`.
#[derive(Clone, Debug)]
pub struct AttentionHeads {
    pub query_heads: Dim,
    pub kv_heads: Dim,
    pub head_dim: Dim,
}

/// Physical layout of the paged KV cache. Set by the deployment.
#[derive(Clone, Debug)]
pub struct PagedKvCache {
    pub dtype: DType,
    pub block_size: u32,
    pub layout: String,
    pub scale_granularity: String,
}

/// Causal attention: writes this iteration's new keys/values into the KV cache, then runs prefill or decode for each request.
/// Output [rows, query_heads·head_dim].
pub fn attention(name: &str, query: Tensor, key: Tensor, value: Tensor, heads: &AttentionHeads, cache: &PagedKvCache, requests: RequestSet) -> Tensor {
    let query_info = dsl::tensor_info(query);
    let query_width = heads.query_heads.get() * heads.head_dim.get();
    let kv_width = heads.kv_heads.get() * heads.head_dim.get();
    assert_eq!(query_info.last_fixed_dimension().get(), query_width, "{name}: width of {} should be query_heads·head_dim", query_info.name);
    assert_eq!(dsl::tensor_info(key).last_fixed_dimension().get(), kv_width, "{name}: key width should be kv_heads·head_dim");
    assert_eq!(dsl::tensor_info(value).last_fixed_dimension().get(), kv_width, "{name}: value width should be kv_heads·head_dim");
    let is_fp8_cache = matches!(cache.dtype, DType::Fp8E4m3 | DType::Fp8E5m2);
    let op_description = AttentionOpDescription {
        config: FlashInferAttentionConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            dtype: query_info.dtype,
            fp8: is_fp8_cache,
            kv_cache_append_backends: Vec::new(),
            kv_cache_block_size: cache.block_size,
            kv_cache_layout: cache.layout.clone(),
            kv_scale_granularity: cache.scale_granularity.clone(),
        },
        requests,
    };
    let output_width = heads.query_heads.clone() * heads.head_dim.clone();
    let output = NewOutput { name: format!("{name}.output"), shape: vec![query_info.shape[0].clone(), Extent::Fixed(output_width)], dtype: query_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![query, key, value], vec![output], vec![])[0]
}

struct AttentionOpDescription {
    config: FlashInferAttentionConfig,
    requests: RequestSet,
}

impl OpDescription for AttentionOpDescription {
    fn fold_key(&self) -> String {
        format!("flashinfer_attention {:?} requests={:?}", self.config, self.requests)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        // Look up each of the three inner kernels. Compute dtypes follow how FlashInferAttentionOp builds its configs: append uses the
        // input dtype, the prefill query is fp8 when fp8 is on, the decode query is dtype. Prefill and decode share one backend list.
        let mut config = self.config.clone();
        config.kv_cache_append_backends = backend_defaults.backends_for::<KvCacheAppendSpec>(call_name, Some(config.dtype))?;
        let prefill_query_dtype = if config.fp8 { DType::Fp8E4m3 } else { config.dtype };
        let prefill_backends = backend_defaults.backends_for::<FlashinferAttnPrefillSpec>(call_name, Some(prefill_query_dtype))?;
        let decode_backends = backend_defaults.backends_for::<FlashinferAttnDecodeSpec>(call_name, Some(config.dtype))?;
        if prefill_backends != decode_backends {
            return Err(BuildError::InvalidProgram {
                program: name,
                reason: format!("FlashInfer attention shares one list of candidate backends between prefill and decode, but the deployment gives different ones: prefill {prefill_backends:?}, decode {decode_backends:?}"),
            });
        }
        config.backends = prefill_backends;
        let op = FlashInferAttentionOp::build(name, config, bridge)?;
        Ok(Box::new(BuiltAttentionOp { op, requests: self.requests }))
    }
}

struct BuiltAttentionOp {
    op: FlashInferAttentionOp,
    requests: RequestSet,
}

impl BuiltOp for BuiltAttentionOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.op.compile(builder)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let RequestSet::All = self.requests;
        if !active {
            // Same three slots and Inputs as FlashInferAttentionOp::eval: append records the tokens newly written to the cache (the sum of
            // prefill appends plus one per decode request), prefill records every (prefix, append), and decode is one cell (requests, sum
            // of KV lengths). Each is 0 when it has no requests.
            evaluator.push(LeafMetrics::ZERO, || {
                let prefill_tokens: u32 = batch.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).sum();
                KvCacheAppendKernelInput { num_tokens: prefill_tokens + batch.decode_request_count() }.into()
            });
            evaluator.push(LeafMetrics::ZERO, || AttnPrefillLog { prefill_chunk_pairs: batch.prefill_chunk_pairs.clone() }.into());
            evaluator.push(LeafMetrics::ZERO, || {
                FlashinferAttnDecodeKernelInput { batch_size: batch.decode_request_count(), total_tokens: batch.decode_requests.iter().map(|request| request.kv_len).sum() }.into()
            });
            return;
        }
        let input = FlashInferAttentionInput {
            prefill_chunk_pairs: batch.prefill_chunk_pairs.clone(),
            decode_kv_lens: batch.decode_kv_lens(),
        };
        self.op.eval(&input, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, slot: usize) -> bool {
        let (has_prefill, has_decode) = (!batch.prefill_chunk_pairs.is_empty(), !batch.decode_requests.is_empty());
        [has_prefill || has_decode, has_prefill, has_decode][slot]
    }
    fn slot_launches(&self, batch: &IterationBatch, slot: usize) -> Option<OpLaunches> {
        (slot == 1).then(|| OpLaunches::of(prefill_inputs(&batch.prefill_chunk_pairs)))
    }
}
