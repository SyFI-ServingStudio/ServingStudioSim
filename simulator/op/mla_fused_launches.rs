//! What a decoder layer with sparse MLA runs between its large kernels, each several steps in one launch:
//! - [`mla_query_norm_fp8_quant`] and [`mla_latent_norm_rope_cache_write`], after the down-projections → L1 `mla_norm_rope_cache_write`;
//! - [`mla_rope_cache_write_query_concat`], RoPE, the KV write and the assembled query of BF16 sparse attention → L1 of that name;
//! - [`mla_query_rope_fp8_quant`], the query of sparse attention → L1 of that name;
//! - [`batched_gemm_group_fp8_quant`], the value projection and o_proj's quantization → L1 of that name;
//! - [`merge_key_banks`], attention over two banks of keys → L1 `attention_state_merge`;
//! - [`moe_nvfp4_input_staging`], the inputs of MegaMoE → L1 of that name.

use kernel::bridge::DType;
use kernel::kernels::{
    AttentionStateMergeKernelConfig, AttentionStateMergeKernelInput, AttentionStateMergeSpec, BatchedGemmGroupFp8QuantKernelConfig, BatchedGemmGroupFp8QuantKernelInput,
    BatchedGemmGroupFp8QuantSpec, MlaNormRopeCacheWriteKernelConfig, MlaNormRopeCacheWriteKernelInput, MlaNormRopeCacheWriteSpec, MlaQueryRopeFp8QuantKernelConfig,
    MlaQueryRopeFp8QuantKernelInput, MlaQueryRopeFp8QuantSpec, MlaRopeCacheWriteQueryConcatKernelConfig, MlaRopeCacheWriteQueryConcatKernelInput, MlaRopeCacheWriteQueryConcatSpec, MoeNvfp4InputStagingKernelConfig, MoeNvfp4InputStagingKernelInput, MoeNvfp4InputStagingSpec,
};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Approximation, Extent, NewOutput, Tensor};

use crate::quant::record_scale;
use crate::SingleKernelOp;

const LINEAR_QUANT_GROUP: u32 = 128;
const PACKED_SCALES: &str = "ue8m0_packed_int32";

/// RMSNorm of the query latent [rows, q_lora_rank] and its FP8 quantization, one scale per 128 values. `cache_dtype` is that of the
/// latent cache the launch's other half writes ([`mla_latent_norm_rope_cache_write`]).
pub fn mla_query_norm_fp8_quant(name: &str, query_latent: Tensor, norm: Tensor, cache_dtype: DType) -> Tensor {
    let info = dsl::tensor_info(query_latent);
    let description = MlaNormRopeCacheWrite {
        config: norm_rope_config(info.last_fixed_dimension().clone(), Dim::lit(0), Dim::lit(0), cache_dtype),
        rows: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: info.shape.clone(), dtype: DType::Fp8E4m3 };
    let quantized = dsl::record_op(name, Box::new(description), vec![query_latent, norm], vec![output], vec![])[0];
    record_scale(quantized, LINEAR_QUANT_GROUP, PACKED_SCALES);
    quantized
}

/// A sparse indexer's key [rows, index_head_dim] and the weight of its LayerNorm.
#[derive(Clone, Copy)]
pub struct IndexKey {
    pub key: Tensor,
    pub norm: Tensor,
}

/// RMSNorm of the KV latent, RoPE of its key and the write of both to a paged cache of `cache_dtype` (the cache is not a DSL tensor). In a
/// layer with an indexer the same launch normalizes the index key, writes it to the index cache and clears the rows' top-k.
pub fn mla_latent_norm_rope_cache_write(name: &str, latent: Tensor, rope_key: Tensor, norm: Tensor, index_key: Option<IndexKey>, cache_dtype: DType) {
    let info = dsl::tensor_info(latent);
    let description = MlaNormRopeCacheWrite {
        config: norm_rope_config(Dim::lit(0), info.last_fixed_dimension().clone(), rope_key.last_dim(), cache_dtype),
        rows: info.row_count_source(),
    };
    let reads = [latent, rope_key, norm].into_iter().chain(index_key.into_iter().flat_map(|index| [index.key, index.norm])).collect();
    dsl::record_op(name, Box::new(description), reads, vec![], vec![]);
    if index_key.is_some() {
        dsl::approximate_last_call(Approximation::PriceOnly("measured without the index key; the launch also normalizes and stores one 128-value key per row"));
    }
}

fn norm_rope_config(q_dim: Dim, latent_dim: Dim, rope_dim: Dim, cache_dtype: DType) -> MlaNormRopeCacheWriteKernelConfig {
    MlaNormRopeCacheWriteKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), q_dim, latent_dim, rope_dim, cache_dtype }
}

#[derive(Clone, Debug)]
struct MlaNormRopeCacheWrite {
    config: MlaNormRopeCacheWriteKernelConfig,
    rows: RowCountSource,
}

impl SingleKernelOp for MlaNormRopeCacheWrite {
    type Spec = MlaNormRopeCacheWriteSpec;

    fn config(&self) -> &MlaNormRopeCacheWriteKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MlaNormRopeCacheWriteKernelInput {
        MlaNormRopeCacheWriteKernelInput { num_tokens: batch.resolve_row_count(self.rows) }
    }
}

/// Rotates the query's and the key's rope parts, writes the latent and its key to the paged cache (not a DSL tensor), and returns the query
/// [rows, heads·(latent + rope)]. absorbed: [rows, heads·latent], query_rope: [rows, heads·rope], latent: [rows, latent],
/// rope_key: [rows, rope].
pub fn mla_rope_cache_write_query_concat(name: &str, absorbed: Tensor, query_rope: Tensor, latent: Tensor, rope_key: Tensor, heads: Dim) -> Tensor {
    let info = dsl::tensor_info(absorbed);
    let (latent_dim, rope_dim) = (latent.last_dim(), rope_key.last_dim());
    assert_eq!((info.last_fixed_dimension().get(), query_rope.last_dim().get()), (heads.get() * latent_dim.get(), heads.get() * rope_dim.get()), "{name}: the query's width does not match the head count");
    let description = MlaRopeCacheWriteQueryConcat {
        config: MlaRopeCacheWriteQueryConcatKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: heads.clone(),
            latent_dim: latent_dim.clone(),
            rope_dim: rope_dim.clone(),
            dtype: info.dtype,
        },
        rows: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.query"), shape: vec![info.shape[0].clone(), Extent::Fixed(heads * (latent_dim + rope_dim))], dtype: info.dtype };
    dsl::record_op(name, Box::new(description), vec![absorbed, query_rope, latent, rope_key], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct MlaRopeCacheWriteQueryConcat {
    config: MlaRopeCacheWriteQueryConcatKernelConfig,
    rows: RowCountSource,
}

impl SingleKernelOp for MlaRopeCacheWriteQueryConcat {
    type Spec = MlaRopeCacheWriteQueryConcatSpec;

    fn config(&self) -> &MlaRopeCacheWriteQueryConcatKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MlaRopeCacheWriteQueryConcatKernelInput {
        MlaRopeCacheWriteQueryConcatKernelInput { num_tokens: batch.resolve_row_count(self.rows) }
    }
}

/// A sparse indexer's query [rows, heads·head_dim] and the weight of each head [rows, heads].
#[derive(Clone, Copy)]
pub struct IndexQuery {
    pub query: Tensor,
    pub head_weights: Tensor,
}

/// Rotates the rope half of the queries [rows, heads·rope] and packs it with the absorbed half [rows, heads·latent] as one FP8 query. In a
/// layer with an indexer the same launch rotates and quantizes the indexer's query and multiplies its scales into the head weights.
/// Returns (query [rows, heads·(latent + rope)], the indexer's, if any).
pub fn mla_query_rope_fp8_quant(name: &str, absorbed: Tensor, query_rope: Tensor, heads: Dim, index: Option<IndexQuery>) -> (Tensor, Option<IndexQuery>) {
    let info = dsl::tensor_info(absorbed);
    let (latent_dim, rope_dim) = (info.last_fixed_dimension().clone() / heads.clone(), query_rope.last_dim() / heads.clone());
    let (num_index_heads, index_head_dim) = match index {
        Some(index) => (index.head_weights.last_dim(), index.query.last_dim() / index.head_weights.last_dim()),
        None => (Dim::lit(0), Dim::lit(0)),
    };
    let description = MlaQueryRopeFp8Quant {
        config: MlaQueryRopeFp8QuantKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: heads.clone(),
            latent_dim: latent_dim.clone(),
            rope_dim: rope_dim.clone(),
            num_index_heads,
            index_head_dim,
        },
        rows: info.row_count_source(),
    };
    let output = |part: &str, width: Dim, dtype: DType| NewOutput { name: format!("{name}.{part}"), shape: vec![info.shape[0].clone(), Extent::Fixed(width)], dtype };
    let mut outputs = vec![output("query", heads * (latent_dim + rope_dim), DType::Fp8E4m3)];
    let mut reads = vec![absorbed, query_rope];
    if let Some(index) = index {
        reads.extend([index.query, index.head_weights]);
        outputs.extend([output("index_query", index.query.last_dim(), DType::Fp8E4m3), output("index_head_weights", index.head_weights.last_dim(), DType::Fp32)]);
    }
    let outputs = dsl::record_op(name, Box::new(description), reads, outputs, vec![]);
    (outputs[0], index.map(|_| IndexQuery { query: outputs[1], head_weights: outputs[2] }))
}

#[derive(Clone, Debug)]
struct MlaQueryRopeFp8Quant {
    config: MlaQueryRopeFp8QuantKernelConfig,
    rows: RowCountSource,
}

impl SingleKernelOp for MlaQueryRopeFp8Quant {
    type Spec = MlaQueryRopeFp8QuantSpec;

    fn config(&self) -> &MlaQueryRopeFp8QuantKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MlaQueryRopeFp8QuantKernelInput {
        MlaQueryRopeFp8QuantKernelInput { num_tokens: batch.resolve_row_count(self.rows) }
    }
}

/// [`batched_gemm`](crate::dsa::batched_gemm) whose result is quantized to FP8 in the same launch, one scale per 128 values: input
/// [rows, heads·k], weight [heads, n, k], output [rows, heads·n] fp8.
pub fn batched_gemm_group_fp8_quant(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    let (input_info, weight_info) = (dsl::tensor_info(input), dsl::tensor_info(weight));
    let [heads, n, k] = match weight_info.shape.as_slice() {
        [heads, n, k] => [heads.fixed().clone(), n.fixed().clone(), k.fixed().clone()],
        _ => panic!("{name}: {} should be [heads, n, k]", weight_info.name),
    };
    assert_eq!(input_info.last_fixed_dimension().get(), heads.get() * k.get(), "{name}: width of {} should be heads·k", input_info.name);
    let description = BatchedGemmGroupFp8Quant {
        config: BatchedGemmGroupFp8QuantKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_batches: heads.clone(), n: n.clone(), k, dtype: weight_info.dtype },
        rows: input_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![input_info.shape[0].clone(), Extent::Fixed(heads * n)], dtype: DType::Fp8E4m3 };
    let quantized = dsl::record_op(name, Box::new(description), vec![input, weight], vec![output], vec![])[0];
    record_scale(quantized, LINEAR_QUANT_GROUP, PACKED_SCALES);
    quantized
}

#[derive(Clone, Debug)]
struct BatchedGemmGroupFp8Quant {
    config: BatchedGemmGroupFp8QuantKernelConfig,
    rows: RowCountSource,
}

impl SingleKernelOp for BatchedGemmGroupFp8Quant {
    type Spec = BatchedGemmGroupFp8QuantSpec;

    fn config(&self) -> &BatchedGemmGroupFp8QuantKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> BatchedGemmGroupFp8QuantKernelInput {
        BatchedGemmGroupFp8QuantKernelInput { m: batch.resolve_row_count(self.rows) }
    }
}

/// Merges attention over two disjoint banks of keys into attention over both: the outputs [rows, heads·head_dim], weighted by their
/// softmax sums. The sums [rows, heads] are not tensors here, because the attention launches do not return them.
pub fn merge_key_banks(name: &str, first: Tensor, second: Tensor, heads: Dim) -> Tensor {
    let info = dsl::tensor_info(first);
    dsl::expect_shape(name, second, &info.shape);
    let description = MergeKeyBanks {
        config: AttentionStateMergeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            head_dim: info.last_fixed_dimension().clone() / heads.clone(),
            num_heads: heads,
            dtype: info.dtype,
        },
        rows: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: info.shape.clone(), dtype: info.dtype };
    dsl::record_op(name, Box::new(description), vec![first, second], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct MergeKeyBanks {
    config: AttentionStateMergeKernelConfig,
    rows: RowCountSource,
}

impl SingleKernelOp for MergeKeyBanks {
    type Spec = AttentionStateMergeSpec;

    fn config(&self) -> &AttentionStateMergeKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> AttentionStateMergeKernelInput {
        AttentionStateMergeKernelInput { num_tokens: batch.resolve_row_count(self.rows) }
    }
}

/// Fills MegaMoE's buffers: hidden [rows, hidden] quantized to NVFP4, the selected experts' ids and weights copied, the scales of this
/// rank's experts and, with `shared_dtype`, the shared expert's quantized input. Returns the NVFP4 activations; the shared expert's copy
/// is not a tensor here.
pub fn moe_nvfp4_input_staging(name: &str, hidden: Tensor, selected: &[Tensor], experts_per_token: u32, local_experts: u32, shared_dtype: Option<DType>) -> Tensor {
    let info = dsl::tensor_info(hidden);
    let description = MoeNvfp4InputStaging {
        config: MoeNvfp4InputStagingKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden_size: info.last_fixed_dimension().clone(),
            top_k: experts_per_token,
            num_local_experts: local_experts,
            shared_dtype,
        },
        rows: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.activations"), shape: info.shape.clone(), dtype: DType::Nvfp4E2m1 };
    let reads = [hidden].into_iter().chain(selected.iter().copied()).collect();
    let staged = dsl::record_op(name, Box::new(description), reads, vec![output], vec![])[0];
    record_scale(staged, 16, "linear_e4m3");
    staged
}

#[derive(Clone, Debug)]
struct MoeNvfp4InputStaging {
    config: MoeNvfp4InputStagingKernelConfig,
    rows: RowCountSource,
}

impl SingleKernelOp for MoeNvfp4InputStaging {
    type Spec = MoeNvfp4InputStagingSpec;

    fn config(&self) -> &MoeNvfp4InputStagingKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MoeNvfp4InputStagingKernelInput {
        MoeNvfp4InputStagingKernelInput { num_tokens: batch.resolve_row_count(self.rows) }
    }
}
