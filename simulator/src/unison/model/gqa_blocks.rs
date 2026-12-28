//! GQA decoder 的公共组件：linear（bf16，或先量化激活再乘的 fp8）、attention 子层、SwiGLU MLP 子层。
//! 每个组件的一段（norm + QKV、attention、o_proj）可以单独调用，整迭代模型和 AFD 的逐层程序共用。

use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RequestSet;
use crate::unison::dsl::{self, Tensor};
use crate::unison::op::{self, AttentionHeads, CommunicationGroup, GemmOutput, PagedKvCache};

/// What the engine does with each sublayer's output, for `dsl::omitted_launch`.
pub const RESIDUAL_NOT_ADDED: &str = "the engine adds the sublayer's output to its input; the addition is not recorded and the next call reads the output alone";

/// 一个 linear：weight [n, k]。weight 是 fp8 时，先发射激活量化（每 128 个元素一个 scale）再乘，slot 是 `{name}.input_quant` 和
/// `{name}.gemm`；否则只有 `{name}`。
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

/// 一个 TP rank 上的 attention 形状。
#[derive(Clone)]
pub struct GqaShape {
    pub hidden: Dim,
    pub heads: AttentionHeads,
    pub activation_dtype: DType,
    pub linear_dtype: DType,
    pub kv_cache: PagedKvCache,
}

impl GqaShape {
    /// 列并行的 QKV：每 rank 拿 query_heads/tp 个 query 头、kv_heads/tp 个 KV 头，hidden 不切。
    pub fn sharded_heads(query_heads: &Dim, kv_heads: &Dim, head_dim: &Dim, tensor_parallel_size: &Dim) -> AttentionHeads {
        let tp_size = tensor_parallel_size.get();
        assert!(query_heads.get() % tp_size == 0, "query 头数 {query_heads} 不能被 tp {tp_size} 整除");
        assert!(kv_heads.get() % tp_size == 0, "KV 头数 {kv_heads} 不能被 tp {tp_size} 整除");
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

/// vLLM 的 16 token 一块的分页 KV cache。
pub fn paged_kv_cache(dtype: DType) -> PagedKvCache {
    PagedKvCache { dtype, block_size: 16, layout: "NHD".to_string(), scale_granularity: "tensor".to_string() }
}

/// 打包的 QKV 投影输出的三段。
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
            // 行并行的 o_proj：输入是每 rank 的 query 头，输出 hidden 的部分和。
            o_proj: Linear::new(&format!("{weight_prefix}.o_proj"), shape.hidden.clone(), shape.query_width(), shape.linear_dtype),
            shape,
        }
    }

    pub fn normalize_and_project(&self, prefix: &str, hidden: Tensor) -> QueryKeyValue {
        let normed = op::rms_norm(&format!("{prefix}.input_norm"), hidden, self.input_norm, None);
        let qkv = self.qkv_proj.forward(&format!("{prefix}.qkv_proj"), normed);
        dsl::define_parts(qkv, &[("query", self.shape.query_width()), ("key", self.shape.kv_width()), ("value", self.shape.kv_width())]);
        QueryKeyValue { query: dsl::part(qkv, "query"), key: dsl::part(qkv, "key"), value: dsl::part(qkv, "value") }
    }

    pub fn attend(&self, name: &str, qkv: QueryKeyValue) -> Tensor {
        attend(name, qkv, &self.shape)
    }

    /// o_proj 的输出是各 TP rank 的部分和，求和由调用方写。
    pub fn project_output(&self, prefix: &str, attention: Tensor) -> Tensor {
        self.o_proj.forward(&format!("{prefix}.o_proj"), attention)
    }

    /// 整个子层：norm、QKV、attention、o_proj。返回部分和。
    pub fn forward(&self, prefix: &str, hidden: Tensor) -> Tensor {
        let qkv = self.normalize_and_project(prefix, hidden);
        let attention = self.attend(&format!("{prefix}.attn"), qkv);
        self.project_output(prefix, attention)
    }
}

/// 写 KV cache，再对每个请求做 prefill 或 decode。
pub fn attend(name: &str, qkv: QueryKeyValue, shape: &GqaShape) -> Tensor {
    dsl::omitted_launch("rope", &[qkv.query, qkv.key], "the engine applies RoPE to the query and the key; it is not recorded");
    op::attention(name, qkv.query, qkv.key, qkv.value, &shape.heads, &shape.kv_cache, RequestSet::All)
}

/// SwiGLU MLP 子层：列并行的 gate‖up、行并行的 down，每 rank 拿 intermediate/tp。
pub struct SwigluMlpBlock {
    post_norm: Tensor,
    up_gate_proj: Linear,
    down_proj: Linear,
    intermediate: Dim,
    tensor_parallel: CommunicationGroup,
}

impl SwigluMlpBlock {
    pub fn new(weight_prefix: &str, hidden: &Dim, intermediate: &Dim, dtype: DType, tensor_parallel_size: &Dim, tensor_parallel: CommunicationGroup) -> Self {
        assert!(intermediate.get() % tensor_parallel_size.get() == 0, "intermediate {intermediate} 不能被 tp {} 整除", tensor_parallel_size.get());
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
