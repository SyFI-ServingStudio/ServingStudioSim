//! 推理 attention → 现有复合 L2 op `FlashInferAttentionOp`（kv_cache_append + prefill + decode 三个 slot）。
//!
//! 在 `dsl::when` 里且谓词不成立时不调用 `FlashInferAttentionOp::eval`：按它铸 slot 的顺序写三个零指标，
//! 每个 slot 的 Input 照它的规则构造（只在记录 Input 时构造），不对任何 kernel 求时。

use crate::unison::op::compound::flashinfer_attention::{FlashInferAttentionConfig, FlashInferAttentionInput, FlashInferAttentionOp};
use crate::timing::bridge::DType;
use crate::timing::kernels::{FlashinferAttnDecodeKernelInput, FlashinferAttnDecodeSpec, FlashinferAttnPrefillSpec, KvCacheAppendKernelInput, KvCacheAppendSpec};
use crate::timing::{AttnPrefillLog, BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, LeafMetrics, PerfApiBridge};
use crate::unison::batch::{IterationBatch, RequestSet};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{BuiltOp, OpDescription};

/// 这个 rank 上的头数。组件按 TP 切好再传进来，公式来源跟着 `Dim` 走。
#[derive(Clone, Debug)]
pub struct AttentionHeads {
    pub query_heads: Dim,
    pub kv_heads: Dim,
    pub head_dim: Dim,
}

/// 分页 KV cache 的物理约定。部署决定。
#[derive(Clone, Debug)]
pub struct PagedKvCache {
    pub dtype: DType,
    pub block_size: u32,
    pub layout: String,
    pub scale_granularity: String,
}

/// causal attention：先把这一迭代新 token 的 key/value 写进 KV cache，再对每个请求做 prefill 或 decode。
/// 输出 [rows, query_heads·head_dim]。
pub fn attention(name: &str, query: Tensor, key: Tensor, value: Tensor, heads: &AttentionHeads, cache: &PagedKvCache, requests: RequestSet) -> Tensor {
    let query_info = dsl::tensor_info(query);
    let query_width = heads.query_heads.get() * heads.head_dim.get();
    let kv_width = heads.kv_heads.get() * heads.head_dim.get();
    assert_eq!(query_info.last_fixed_dimension().get(), query_width, "{name}: {} 的宽度应为 query_heads·head_dim", query_info.name);
    assert_eq!(dsl::tensor_info(key).last_fixed_dimension().get(), kv_width, "{name}: key 的宽度应为 kv_heads·head_dim");
    assert_eq!(dsl::tensor_info(value).last_fixed_dimension().get(), kv_width, "{name}: value 的宽度应为 kv_heads·head_dim");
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
        // 内部三个 kernel 各查一次。compute dtype 照 FlashInferAttentionOp 建 config 的规则：append 是输入 dtype，
        // prefill 的 query 在 fp8 时是 fp8，decode 的 query 是 dtype。prefill 和 decode 共用 config 的一组 backends。
        let mut config = self.config.clone();
        config.kv_cache_append_backends = backend_defaults.backends_for::<KvCacheAppendSpec>(call_name, Some(config.dtype))?;
        let prefill_query_dtype = if config.fp8 { DType::Fp8E4m3 } else { config.dtype };
        let prefill_backends = backend_defaults.backends_for::<FlashinferAttnPrefillSpec>(call_name, Some(prefill_query_dtype))?;
        let decode_backends = backend_defaults.backends_for::<FlashinferAttnDecodeSpec>(call_name, Some(config.dtype))?;
        if prefill_backends != decode_backends {
            return Err(BuildError::InvalidProgram {
                program: name,
                reason: format!("FlashInfer attention 的 prefill 和 decode 共用一组候选 backend，部署给的不同：prefill {prefill_backends:?}，decode {decode_backends:?}"),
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
            // 照 FlashInferAttentionOp::eval 的三个 slot 和 Input：append 记这一迭代新写进 cache 的 token 数
            // （prefill 的 append 之和 + 每个 decode 请求一个），prefill 记全部 (prefix, append)，
            // decode 合成一格 (请求数, KV 长度之和)。没有对应请求时都是 0，与原 op 一致。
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
}
