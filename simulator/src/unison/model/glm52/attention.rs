//! 稀疏 MLA + DSA indexer，一个 rank 的头（indexer 和 latent KV 每个 rank 一份完整的）。照 `worklet/vllm_glm52_dsa_attn_local.rs`。

use crate::unison::model::glm52::config::Glm52ModelCfg;
use crate::unison::op::compound::vllm_prefill_chunks::{VLLM_INDEXER_MAX_LOGITS_MB, VllmPrefillBudget};
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Approximation, Tensor};
use crate::unison::op::{self, dsa::batched_gemm, DecodeContext, DecodeIndexing, GemmOutput, LaunchLog, PagedIndexCache, SparseDecodeContext, SparseLatentAttention, TokenIndexer};

use super::batch::{has_rows, INDEXER_PREFILL, PADDED_DECODE_ROWS};

const CACHE_BLOCK_SIZE: u32 = 64;
const QUANT_GROUP: u32 = 128;
const QUANT_SCALE_FORMAT: &str = "ue8m0_column_major";

/// 引擎在稀疏 attention 上用的一组 kernel。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionKernels {
    /// vLLM 的 TRT-LLM fp8：latent 存 fp8，prefill 全部请求一次发射，下标换槽号是单独的 kernel。
    TrtllmFp8,
    /// vLLM 的 FlashMLA bf16：latent 存 bf16，prefill 每个请求一次发射。
    FlashMlaBf16,
    /// SGLang 的 fp8：latent 存 fp8，RoPE、拼 query 和量化是 q_absorb 之后的一次发射，下标直接给稀疏 attention；indexer 的 query
    /// 转 RoPE 时就量化，key 的 norm 和 RoPE 并进写 cache。
    SglangFp8,
}

impl AttentionKernels {
    fn latent_dtype(self) -> DType {
        match self {
            AttentionKernels::TrtllmFp8 | AttentionKernels::SglangFp8 => DType::Fp8E4m3,
            AttentionKernels::FlashMlaBf16 => DType::Bf16,
        }
    }
}

/// 部署对 attention 的选择。
#[derive(Clone, Debug)]
pub struct AttentionPath {
    /// 切头的 rank 数。
    pub tensor_parallel_size: u32,
    pub max_model_len: u32,
    /// 每个 decode 请求发射的行数。
    pub verify_width: u32,
    /// 线性层权重的精度；fp8 时每个 gemm 之前先量化激活。
    pub linear_dtype: DType,
    /// top-k 用逐点测量的曲线（否则是 uniform 拟合）；两种都按平均上下文计价。
    pub decode_topk_measured: bool,
    pub kernels: AttentionKernels,
    /// indexer 打分的 kernel 按几个头计价；None 就是模型的头数。
    pub scoring_heads: Option<u32>,
    /// indexer 给 prefill 行打分时，这些行就是批次里 decode 行之后的那些（vLLM 把 decode 请求排在前面）。为假时不知道是哪些行：打分按上下文
    /// 分片、query 从别的 rank 来，或没有核对过引擎的行序。
    pub prefill_rows_follow_decode: bool,
}

struct IndexerWeights {
    q_proj: Tensor,
    key_and_weights: Tensor,
    key_norm: Tensor,
}

/// 带 indexer 的层算一次，之后共享它的层（IndexShare）直接用。
#[derive(Clone, Copy)]
pub struct SelectedTokens {
    /// 选出的下标 [rows, index_topk]。
    pub indices: Tensor,
    /// 打分用的 query [rows, 头数·(head_dim + scale)]，fp8：indexer 按上下文分片时发给别的 rank。
    /// 下标从上一个流水线 stage 收来时没有。
    pub indexer_query: Option<Tensor>,
}

impl dsl::Stash for SelectedTokens {
    fn tensor_ids(&self) -> Vec<Tensor> {
        (self.indices, self.indexer_query).tensor_ids()
    }
}

/// 主路径算好、attention 要用的几个张量。
struct Projected {
    input: Tensor,
    q_a: Tensor,
    query: Tensor,
    latent: Tensor,
    rope_key: Tensor,
}

pub struct SparseMlaBlock {
    pub input_norm: Tensor,
    fused_qkv_a: Tensor,
    q_a_norm: Tensor,
    kv_a_norm: Tensor,
    q_b: Tensor,
    q_absorb: Tensor,
    v_up: Tensor,
    o_proj: Tensor,
    /// 自己算 top-k 的层才有。
    indexer_weights: Option<IndexerWeights>,
    indexer: TokenIndexer,
    /// 打分的 kernel 看到的 indexer：只有头数可能不同（[`AttentionPath::scoring_heads`]）。
    scoring: TokenIndexer,
    sparse: SparseLatentAttention,
    heads: Dim,
    q_lora: Dim,
    kv_lora: Dim,
    nope: Dim,
    rope: Dim,
    max_position: Dim,
    path: AttentionPath,
}

impl SparseMlaBlock {
    pub fn new(layer: usize, model: &Glm52ModelCfg, computes_index: bool, path: &AttentionPath) -> Self {
        let hidden = model.hidden_dim.clone();
        let heads = model.num_attention_heads.clone() / Dim::param("tp", path.tensor_parallel_size);
        let (q_lora, kv_lora) = (model.q_lora_rank.clone(), model.kv_lora_rank.clone());
        let (nope, rope, v_head) = (model.qk_nope_head_dim.clone(), model.rope_dim.clone(), model.v_head_dim.clone());
        let (index_heads, index_head_dim) = (model.model_num_index_heads.clone(), model.index_head_dim.clone());
        let weight = |name: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("layers.{layer}.attention.{name}.weight"), shape, dtype);
        let linear = |name: &str, shape: Vec<Dim>| weight(name, shape, path.linear_dtype);
        let indexer = TokenIndexer {
            heads: index_heads.clone(),
            head_dim: index_head_dim.clone(),
            top_k: model.index_top_k,
            max_model_len: path.max_model_len,
            cache: PagedIndexCache {
                block_size: CACHE_BLOCK_SIZE,
                quant_block_size: 128,
                cache_dtype: DType::Fp8E4m3,
                append_scale_format: if path.kernels == AttentionKernels::SglangFp8 { "fp32" } else { "ue8m0" },
                cache_format: "page_planar_fp8_fp32_scale",
            },
            // SGLang launches once per request.
            prefill_budget: (path.kernels != AttentionKernels::SglangFp8)
                .then(|| VllmPrefillBudget::new(1, u64::from(VLLM_INDEXER_MAX_LOGITS_MB) << 20, path.max_model_len)),
        };
        let scoring_heads = path.scoring_heads.map_or(index_heads.clone(), |heads| Dim::param("scoring_heads", heads));
        SparseMlaBlock {
            input_norm: weight("input_norm", vec![hidden.clone()], DType::Bf16),
            fused_qkv_a: linear("fused_qkv_a", vec![q_lora.clone() + kv_lora.clone() + rope.clone(), hidden.clone()]),
            q_a_norm: weight("q_a_norm", vec![q_lora.clone()], DType::Bf16),
            kv_a_norm: weight("kv_a_norm", vec![kv_lora.clone()], DType::Bf16),
            q_b: linear("q_b", vec![heads.clone() * (nope.clone() + rope.clone()), q_lora.clone()]),
            q_absorb: weight("q_absorb", vec![heads.clone(), kv_lora.clone(), nope.clone()], DType::Bf16),
            v_up: weight("v_up", vec![heads.clone(), v_head.clone(), kv_lora.clone()], DType::Bf16),
            o_proj: linear("o_proj", vec![hidden.clone(), heads.clone() * v_head]),
            indexer_weights: computes_index.then(|| IndexerWeights {
                q_proj: linear("indexer.q_proj", vec![index_heads.clone() * index_head_dim.clone(), q_lora.clone()]),
                key_and_weights: linear("indexer.key_and_weights", vec![index_head_dim.clone() + index_heads.clone(), hidden]),
                key_norm: weight("indexer.key_norm", vec![index_head_dim.clone()], DType::Bf16),
            }),
            scoring: TokenIndexer { heads: scoring_heads, ..indexer.clone() },
            indexer,
            sparse: SparseLatentAttention {
                latent_dim: kv_lora.clone(),
                rope_dim: rope.clone(),
                selected_k: model.index_top_k,
                softmax_scale_denominator: f64::from(nope.get() + rope.get()).sqrt().round() as u32,
                max_model_len: path.max_model_len,
            },
            heads,
            q_lora,
            kv_lora,
            nope,
            rope,
            max_position: model.max_context.clone(),
            path: path.clone(),
        }
    }

    pub fn computes_index(&self) -> bool {
        self.indexer_weights.is_some()
    }

    fn linear(&self, name: &str, input: Tensor, weight: Tensor) -> Tensor {
        let input = if weight.dtype() == input.dtype() { input } else { op::fp8_per_token_group_quant(&format!("{name}_input_quant"), input, QUANT_GROUP, QUANT_SCALE_FORMAT) };
        op::gemm(name, input, weight.transposed(), GemmOutput::New)
    }

    /// 在 attention 的批次上调用。上一个子层的输出加进残差流、归一化，再做 attention；selected 是最近一个带 indexer 的层选出的下标，
    /// 自己算的层把它换成新的。返回 [Tokens, hidden]，还没有跨切头的 rank 求和。没有行的 rank 写零（indexer 的分片除外，见
    /// [`INDEXER_PREFILL`]）。
    pub fn forward(&self, sublayer_output: Tensor, residual: Tensor, selected: &mut Option<SelectedTokens>) -> Tensor {
        let input = dsl::when(&has_rows(RowCountSource::Tokens), || op::residual_rms_norm("attention.input_add_rms_norm", sublayer_output, residual, self.input_norm));
        self.forward_normed(input, selected)
    }

    /// 同 [`forward`](Self::forward)，输入已经归一化（这一步并进了上一个子层末尾的 all-reduce）。
    pub fn forward_normed(&self, input: Tensor, selected: &mut Option<SelectedTokens>) -> Tensor {
        let projected = dsl::when(&has_rows(RowCountSource::Tokens), || self.project(input));
        if let Some(weights) = &self.indexer_weights {
            *selected = Some(self.select_tokens(weights, projected.input, projected.q_a));
        }
        let indices = selected.expect("第一层自己算 top-k").indices;
        dsl::when(&has_rows(RowCountSource::Tokens), || self.attend(&projected, indices))
    }

    fn project(&self, input: Tensor) -> Projected {
        let compressed = self.linear("attention.fused_qkv_a", input, self.fused_qkv_a);
        dsl::define_parts(compressed, &[("q", self.q_lora.clone()), ("latent", self.kv_lora.clone()), ("rope_key", self.rope.clone())]);
        let q_a = op::rms_norm("attention.q_a_norm", dsl::part(compressed, "q"), self.q_a_norm, None);
        let query = self.linear("attention.q_b", q_a, self.q_b);
        let latent = op::rms_norm("attention.kv_a_norm", dsl::part(compressed, "latent"), self.kv_a_norm, None);
        let rope_key = dsl::part(compressed, "rope_key");
        let query = match self.path.kernels {
            AttentionKernels::SglangFp8 => query,
            _ => op::mla_query_rope("attention.rope", query, rope_key, self.heads.clone(), self.max_position.clone()),
        };
        dsl::define_parts(query, &[("nope", self.heads.clone() * self.nope.clone()), ("rope", self.heads.clone() * self.rope.clone())]);
        Projected { input, q_a, query, latent, rope_key }
    }

    fn attend(&self, projected: &Projected, indices: Tensor) -> Tensor {
        let Projected { query, latent, rope_key, .. } = *projected;
        let absorbed = batched_gemm("attention.q_absorb", dsl::part(query, "nope"), self.q_absorb);
        let (query, slots, attended) = if self.path.kernels == AttentionKernels::SglangFp8 {
            let quantized = op::mla_rope_quantize("attention.rope_quantize", absorbed, dsl::part(query, "rope"), latent, rope_key, self.heads.clone(), self.max_position.clone());
            op::mla_cache_append("attention.mla_cache_append", quantized.latent, quantized.rope_key, DType::Fp8E4m3, CACHE_BLOCK_SIZE, "plain");
            (quantized.query, indices, op::sparse_mla_prefill("attention.sparse_prefill", quantized.query, indices, self.heads.clone(), &self.sparse))
        } else {
            self.append_and_prefill(absorbed, dsl::part(query, "rope"), latent, rope_key, indices)
        };
        op::sparse_mla_spec_verify_with("attention.sparse_decode", query, slots, attended, self.heads.clone(), &self.sparse, self.path.verify_width, SparseDecodeContext::MeanPlusDeviation);
        let value = batched_gemm("attention.v_up", attended, self.v_up);
        self.linear("attention.o_proj", value, self.o_proj)
    }

    /// vLLM：拼 query、latent 写进 cache、下标换槽号，再做 prefill 请求的稀疏 attention。返回 (拼好的 query, 槽号, prefill 的输出)。
    fn append_and_prefill(&self, absorbed: Tensor, query_rope: Tensor, latent: Tensor, rope_key: Tensor, indices: Tensor) -> (Tensor, Tensor, Tensor) {
        // 拼成 (latent, rope) 一行。
        let latent_dtype = self.path.kernels.latent_dtype();
        let query_width = self.heads.clone() * (self.kv_lora.clone() + self.rope.clone());
        let query_bytes = query_width.clone() * absorbed.dtype().size_bytes();
        let query = op::elementwise_with_bytes("attention.query_concat", &[absorbed, query_rope], RowCountSource::Tokens, query_bytes.clone(), query_bytes,
            query_width, latent_dtype);
        if latent_dtype != absorbed.dtype() {
            query.approximated(Approximation::Undefined("only the bytes of the concatenation are priced; the sparse attention's wrapper converts the query to fp8, which is not recorded"));
        }
        op::mla_cache_append("attention.mla_cache_append", latent, rope_key, latent_dtype, CACHE_BLOCK_SIZE, "plain");
        let (slots, attended) = match self.path.kernels {
            AttentionKernels::SglangFp8 => unreachable!("拼 query 和换槽号都并进了别的发射"),
            AttentionKernels::TrtllmFp8 => {
                let slots = op::sparse_index_remap("attention.index_remap", indices, self.path.max_model_len, CACHE_BLOCK_SIZE, self.path.verify_width);
                (slots, op::sparse_mla_prefill("attention.sparse_prefill", query, slots, self.heads.clone(), &self.sparse))
            }
            AttentionKernels::FlashMlaBf16 => {
                // 原 arch 按字节流估这一步：读 int64 的下标和每 128 个下标一个 int32 块号，写 int32 的槽号。
                let selected = indices.last_dim();
                let read_bytes = selected.clone() * 8 + selected.clone() / Dim::lit(128) * 4;
                let slots = op::elementwise_with_bytes("attention.index_remap", &[indices], RowCountSource::Tokens, read_bytes, selected.clone() * 4, selected, DType::Fp32);
                (slots, op::sparse_mla_causal_tail_prefill("attention.sparse_prefill", query, slots, self.heads.clone(), &self.sparse))
            }
        };
        (query, slots, attended)
    }

    /// DSA indexer：每行选出 index_topk 个 token。
    fn select_tokens(&self, weights: &IndexerWeights, input: Tensor, q_a: Tensor) -> SelectedTokens {
        let has_rows_here = has_rows(RowCountSource::Tokens);
        let (query, head_weights, indices) = dsl::when(&has_rows_here, || self.project_index_query(weights, input, q_a));
        let indexer = &self.indexer;
        let prefill_query = self.prefill_rows(query, "indexer.prefill_query");
        let prefill_weights = self.prefill_rows(head_weights, "indexer.prefill_weights");
        let prefill_indices = self.prefill_rows(indices, "indexer.prefill_indices");
        dsl::on_batch(INDEXER_PREFILL, || {
            op::gather_prefill_index_keys("indexer.prefill_key_gather", indexer);
            let logits = op::causal_tail_mqa_logits_with("indexer.prefill_logits", prefill_query, prefill_weights, &self.scoring, LaunchLog::All);
            op::causal_tail_topk_with("indexer.prefill_topk", logits, prefill_indices, indexer, LaunchLog::All);
        });
        dsl::when(&has_rows_here, || self.select_for_decode(query, head_weights, indices));
        SelectedTokens { indices, indexer_query: Some(query) }
    }

    /// [`INDEXER_PREFILL`] 打分的那些行。
    fn prefill_rows(&self, value: Tensor, name: &str) -> Tensor {
        if !self.path.prefill_rows_follow_decode {
            return dsl::on_batch(INDEXER_PREFILL, || dsl::view_with_rows(value, RowCountSource::Tokens, name));
        }
        let after_decode = dsl::view_rows_after(value, RowCountSource::DecodeRows, RowCountSource::PrefillTokens, &format!("{name}.after_decode"));
        dsl::on_batch(INDEXER_PREFILL, || dsl::view_leading_rows(after_decode, RowCountSource::Tokens, name))
    }

    /// 投影、RoPE、量化，把 key 写进 index cache，并清空下标缓冲。返回 (query, 每个头的权重, 下标缓冲)。
    fn project_index_query(&self, weights: &IndexerWeights, input: Tensor, q_a: Tensor) -> (Tensor, Tensor, Tensor) {
        let indexer = &self.indexer;
        let (heads, head_dim) = (indexer.heads.clone(), indexer.head_dim.clone());
        let query = self.linear("indexer.q_proj", q_a, weights.q_proj);
        // key 和每个 indexer 头一个权重打包在一个投影里。它的输入和 fused_qkv_a 是同一个张量，fp8 时用那次量化的结果。
        let projected_input = op::approximate_dtype("indexer.shared_input_quant", input, weights.key_and_weights.dtype(),
            Approximation::PriceOnly("reuses the quantized input of fused_qkv_a, where the quantization is priced"));
        let packed = op::gemm("indexer.key_and_weights", projected_input, weights.key_and_weights.transposed(), GemmOutput::New);
        dsl::define_parts(packed, &[("key", head_dim.clone()), ("weights", heads.clone())]);
        let (key, query, head_weights) = match self.path.kernels {
            AttentionKernels::SglangFp8 => {
                let (query, head_weights) = op::dsa_index_query_rope_quant("indexer.query_rope_quant", query, dsl::part(packed, "weights"), self.rope.clone());
                (dsl::part(packed, "key"), query, head_weights)
            }
            _ => self.rotate_and_quantize(weights, query, packed),
        };
        op::dsa_index_cache_append("indexer.cache_append", key, indexer.cache);
        let index_bytes = Dim::param("index_topk", indexer.top_k) * 4;
        let indices = op::elementwise_with_bytes("indexer.topk_buffer_fill", &[], RowCountSource::Tokens, Dim::lit(0), index_bytes, Dim::param("index_topk", indexer.top_k), DType::Fp32);
        (query, head_weights, indices)
    }

    /// vLLM 的 indexer 预处理，每步一个 torch.compile 出来的 kernel：key 的 norm、q 和 k 的 RoPE、q 的量化、scale 乘进权重。
    /// 返回 (key, 量化后的 query, 每个头的权重)。
    fn rotate_and_quantize(&self, weights: &IndexerWeights, query: Tensor, packed: Tensor) -> (Tensor, Tensor, Tensor) {
        let (heads, head_dim) = (self.indexer.heads.clone(), self.indexer.head_dim.clone());
        let bf16 = DType::Bf16.size_bytes();
        let key_bytes = head_dim.clone() * bf16;
        let key = op::elementwise_with_bytes("indexer.key_layer_norm", &[dsl::part(packed, "key"), weights.key_norm], RowCountSource::Tokens, key_bytes.clone(), key_bytes,
            head_dim.clone(), DType::Bf16);
        // torch.compile 把转完之后重新拼 q、k 的 cat 一起融合：q、k 整个读写一遍，外加每个 rope 元素一对 cos/sin。
        let query_width = heads.clone() * head_dim.clone();
        let rotated_width = query_width.clone() + head_dim.clone();
        let rotated_bytes = rotated_width.clone() * bf16;
        let rotated = op::elementwise_with_bytes("indexer.rope", &[query, key], RowCountSource::Tokens, rotated_bytes.clone() + self.rope.clone() * 2 * bf16, rotated_bytes,
            rotated_width, DType::Bf16);
        dsl::define_parts(rotated, &[("query", query_width.clone()), ("key", head_dim)]);
        // 每个头一个 fp32 scale，跟在 fp8 的值后面。
        let scale_bytes = heads.clone() * DType::Fp32.size_bytes();
        let quantized = op::elementwise("indexer.q_quant", &[dsl::part(rotated, "query")], vec![query_width.clone() + scale_bytes.clone()], DType::Fp8E4m3);
        dsl::define_parts(quantized, &[("values", query_width), ("scales", scale_bytes)]);
        let head_weights = op::elementwise("indexer.weight_scale", &[dsl::part(packed, "weights"), dsl::part(quantized, "scales")], vec![heads], DType::Fp32);
        (dsl::part(rotated, "key"), quantized, head_weights)
    }

    /// decode 请求的打分和 top-k，写进 indices 里它们的行。
    fn select_for_decode(&self, query: Tensor, head_weights: Tensor, indices: Tensor) {
        let indexer = &self.indexer;
        let index_bytes = Dim::param("index_topk", indexer.top_k) * 4;
        // 每个请求行数不同的 decode 批次才要先拼成等长、选完再拆开；现在的部署都不需要，行数为 0。
        let packs = has_rows(PADDED_DECODE_ROWS);
        // 每个头 head_dim 个 fp8 值加一个 fp32 scale。
        let packed_bytes = indexer.heads.clone() * (indexer.head_dim.clone() + DType::Fp32.size_bytes());
        dsl::when(&packs, || op::elementwise_with_bytes("indexer.decode_pack", &[query], PADDED_DECODE_ROWS, packed_bytes.clone(), packed_bytes.clone(), packed_bytes, DType::Fp8E4m3));
        let decode = DecodeIndexing {
            rows_per_request: self.path.verify_width,
            tokens_per_key: 1,
            logits_context: DecodeContext::Mean,
            topk_context: DecodeContext::Mean,
            logits_context_mode: "uniform",
            topk_context_mode: if self.path.decode_topk_measured { "uniform_measured" } else { "uniform" },
            page_mapping: "unique_scattered",
        };
        let logits = op::paged_index_logits_decode("indexer.decode_logits", query, head_weights, &self.scoring, &decode);
        op::paged_index_topk_decode("indexer.decode_topk", logits, indices, indexer, &decode);
        dsl::when(&packs, || op::elementwise_with_bytes("indexer.decode_unpack", &[indices], PADDED_DECODE_ROWS, index_bytes.clone(), index_bytes, indices.last_dim(), DType::Fp32));
    }
}

