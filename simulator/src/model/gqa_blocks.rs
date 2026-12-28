//! Shared parts of a GQA decoder: the linear (bf16, or fp8 with the activation quantized before the GEMM), the attention sublayer and
//! the SwiGLU MLP sublayer. Each stage (norm + QKV, attention, o_proj) can be called alone, for the layerwise programs of AFD.

use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RequestSet;
use crate::unison::dsl::{self, Tensor};
use crate::op::{self, AttentionHeads, CommunicationGroup, GemmOutput, PagedKvCache};

/// What the engine does with each sublayer's output, for `dsl::omitted_launch`.
pub const RESIDUAL_NOT_ADDED: &str = "the engine adds the sublayer's output to its input; the addition is not recorded and the next call reads the output alone";

/// A linear with weight [n, k]. With an fp8 weight the activation is quantized first (one scale per 128 elements), and the slots are
/// `{name}.input_quant` and `{name}.gemm`; otherwise there is only `{name}`.
pub struct Linear {
    weight: Tensor,
}

impl Linear {
    pub fn new(weight_name: &str, output_width: Dim, input_width: Dim, dtype: DType) -> Self {
        Linear { weight: dsl::parameter(&format!("{weight_name}.weight"), vec![output_width, input_width], dtype) }
    }

    pub fn forward(&self, name: &str, input: Tensor) -> Tensor {
        if self.weight.dtype() != DType::Fp8E4m3 {
            return op::gemm(name, input, self.weight.transposed(), GemmOutput::New);
        }
        let quantized = op::fp8_per_token_group_quant(&format!("{name}.input_quant"), input, 128, "ue8m0_column_major");
        op::gemm(&format!("{name}.gemm"), quantized, self.weight.transposed(), GemmOutput::New)
    }
}

/// Attention shape on one TP rank.
#[derive(Clone)]
pub struct GqaShape {
    pub hidden: Dim,
    pub heads: AttentionHeads,
    pub activation_dtype: DType,
    pub linear_dtype: DType,
    pub kv_cache: PagedKvCache,
}

impl GqaShape {
    /// Column-parallel QKV: each rank holds query_heads/tp query heads and kv_heads/tp KV heads; hidden is not sharded.
    pub fn sharded_heads(query_heads: &Dim, kv_heads: &Dim, head_dim: &Dim, tensor_parallel_size: &Dim) -> AttentionHeads {
        let tp_size = tensor_parallel_size.get();
        assert!(query_heads.get() % tp_size == 0, "{query_heads} query heads are not divisible by tp {tp_size}");
        assert!(kv_heads.get() % tp_size == 0, "{kv_heads} KV heads are not divisible by tp {tp_size}");
        AttentionHeads {
            query_heads: query_heads.clone() / tensor_parallel_size.clone(),
            kv_heads: kv_heads.clone() / tensor_parallel_size.clone(),
            head_dim: head_dim.clone(),
        }
    }

    pub fn query_width(&self) -> Dim {
        self.heads.query_heads.clone() * self.heads.head_dim.clone()
    }

    pub fn kv_width(&self) -> Dim {
        self.heads.kv_heads.clone() * self.heads.head_dim.clone()
    }
}

/// vLLM's paged KV cache, 16 tokens per block.
pub fn paged_kv_cache(dtype: DType) -> PagedKvCache {
    PagedKvCache { dtype, block_size: 16, layout: "NHD".to_string(), scale_granularity: "tensor".to_string() }
}

/// The three parts of the packed QKV projection output.
#[derive(Clone, Copy)]
pub struct QueryKeyValue {
    pub query: Tensor,
    pub key: Tensor,
    pub value: Tensor,
}

pub struct GqaAttentionBlock {
    pub input_norm: Tensor,
    qkv_proj: Linear,
    o_proj: Linear,
    shape: GqaShape,
}

impl GqaAttentionBlock {
    pub fn new(weight_prefix: &str, shape: GqaShape) -> Self {
        let heads = &shape.heads;
        GqaAttentionBlock {
            input_norm: dsl::parameter(&format!("{weight_prefix}.input_norm.weight"), vec![shape.hidden.clone()], shape.activation_dtype),
            qkv_proj: Linear::new(&format!("{weight_prefix}.qkv_proj"), (heads.query_heads.clone() + 2 * heads.kv_heads.clone()) * heads.head_dim.clone(),
                shape.hidden.clone(), shape.linear_dtype),
            // Row-parallel o_proj: reads this rank's query heads, writes a partial sum of hidden.
            o_proj: Linear::new(&format!("{weight_prefix}.o_proj"), shape.hidden.clone(), shape.query_width(), shape.linear_dtype),
            shape,
        }
    }

    pub fn normalize_and_project(&self, prefix: &str, hidden: Tensor) -> QueryKeyValue {
        self.project(prefix, op::rms_norm(&format!("{prefix}.input_norm"), hidden, self.input_norm, None))
    }

    fn project(&self, prefix: &str, normed: Tensor) -> QueryKeyValue {
        let qkv = self.qkv_proj.forward(&format!("{prefix}.qkv_proj"), normed);
        dsl::define_parts(qkv, &[("query", self.shape.query_width()), ("key", self.shape.kv_width()), ("value", self.shape.kv_width())]);
        QueryKeyValue { query: dsl::part(qkv, "query"), key: dsl::part(qkv, "key"), value: dsl::part(qkv, "value") }
    }

    pub fn attend(&self, name: &str, qkv: QueryKeyValue) -> Tensor {
        attend(name, qkv, &self.shape)
    }

    /// The o_proj output is this TP rank's partial sum; the caller records the all-reduce.
    pub fn project_output(&self, prefix: &str, attention: Tensor) -> Tensor {
        self.o_proj.forward(&format!("{prefix}.o_proj"), attention)
    }

    /// The whole sublayer: norm, QKV, attention, o_proj. Returns the partial sum.
    pub fn forward(&self, prefix: &str, hidden: Tensor) -> Tensor {
        self.forward_normed(prefix, op::rms_norm(&format!("{prefix}.input_norm"), hidden, self.input_norm, None))
    }

    /// [`forward`](Self::forward) for an input that is already normalized (as part of the previous sublayer's all-reduce).
    pub fn forward_normed(&self, prefix: &str, normed: Tensor) -> Tensor {
        let qkv = self.project(prefix, normed);
        let attention = self.attend(&format!("{prefix}.attn"), qkv);
        self.project_output(prefix, attention)
    }
}

/// Appends to the KV cache, then runs prefill or decode attention for each request.
pub fn attend(name: &str, qkv: QueryKeyValue, shape: &GqaShape) -> Tensor {
    dsl::omitted_launch("rope", &[qkv.query, qkv.key], "the engine applies RoPE to the query and the key; it is not recorded");
    op::attention(name, qkv.query, qkv.key, qkv.value, &shape.heads, &shape.kv_cache, RequestSet::All)
}

/// SwiGLU MLP sublayer: column-parallel gate‖up and row-parallel down; each rank holds intermediate/tp.
pub struct SwigluMlpBlock {
    post_norm: Tensor,
    up_gate_proj: Linear,
    down_proj: Linear,
    intermediate: Dim,
    tensor_parallel: CommunicationGroup,
}

impl SwigluMlpBlock {
    pub fn new(weight_prefix: &str, hidden: &Dim, intermediate: &Dim, dtype: DType, tensor_parallel_size: &Dim, tensor_parallel: CommunicationGroup) -> Self {
        assert!(intermediate.get() % tensor_parallel_size.get() == 0, "intermediate {intermediate} is not divisible by tp {}", tensor_parallel_size.get());
        let intermediate = intermediate.clone() / tensor_parallel_size.clone();
        SwigluMlpBlock {
            post_norm: dsl::parameter(&format!("{weight_prefix}.post_norm.weight"), vec![hidden.clone()], dtype),
            up_gate_proj: Linear::new(&format!("{weight_prefix}.up_gate_proj"), 2 * intermediate.clone(), hidden.clone(), dtype),
            down_proj: Linear::new(&format!("{weight_prefix}.down_proj"), hidden.clone(), intermediate.clone(), dtype),
            intermediate,
            tensor_parallel,
        }
    }

    pub fn forward(&self, prefix: &str, hidden: Tensor) -> Tensor {
        let normed = op::rms_norm(&format!("{prefix}.post_norm"), hidden, self.post_norm, None);
        let gate_up = self.up_gate_proj.forward(&format!("{prefix}.up_gate_proj"), normed);
        let activated = op::swiglu(&format!("{prefix}.activation"), gate_up, self.intermediate.clone());
        let partial_mlp_output = self.down_proj.forward(&format!("{prefix}.down_proj"), activated);
        op::all_reduce(&format!("{prefix}.tp_allreduce"), partial_mlp_output, self.tensor_parallel)
    }
}
