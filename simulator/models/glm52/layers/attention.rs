//! Sparse MLA + DSA indexer, for one rank's heads (every rank has the whole indexer and the whole latent KV).
//!
//! vLLM breaks the CUDA graph inside attention. The projections, norms, RoPE and the indexer's quantization before the break and o_proj after
//! it launch the graph's rows (the attention batch's `PaddedTokens`); from the cache writes through V-up the step runs on its own rows
//! (`Tokens`). A uniform decode step replays one graph without the break, and then `Tokens` are the graph's rows as well
//! ([`crate::batch::with_graph_rows`]). In an eager step the two counts are equal.

use crate::config::Glm52ModelCfg;
use op::compound::vllm_prefill_chunks::{VLLM_INDEXER_MAX_LOGITS_MB, VllmPrefillBudget};
use kernel::bridge::DType;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Approximation, Stash, Tensor};
use op::{self, dsa::batched_gemm, DecodeIndexing, GemmOutput, HostRowCache, LaunchLog, PagedIndexCache, SparseDecodeContext, SparseLatentAttention, TokenIndexer};

use crate::batch::{has_rows, INDEXER_PREFILL};

const CACHE_BLOCK_SIZE: u32 = 64;
const QUANT_GROUP: u32 = 128;
const QUANT_SCALE_FORMAT: &str = "ue8m0_column_major";

/// The set of kernels an engine uses for sparse attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionKernels {
    /// vLLM with TRT-LLM fp8: fp8 latent, one launch for all prefill requests, a separate kernel to remap indices to cache slots.
    TrtllmFp8,
    /// vLLM with FlashMLA bf16: bf16 latent, one launch per prefill request.
    FlashMlaBf16,
    /// SGLang fp8: fp8 latent; one launch after q_absorb does RoPE, query concat and quantization; sparse attention takes the indices
    /// directly. The indexer query is quantized while RoPE is applied, and the key's norm and RoPE are part of the cache write.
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

/// What the deployment chooses for attention.
#[derive(Clone, Debug)]
pub struct AttentionPath {
    /// Ranks that split the heads.
    pub tensor_parallel_size: u32,
    pub max_model_len: u32,
    /// Rows launched per decode request.
    pub verify_width: u32,
    /// Dtype of the linear weights; with fp8 the activation is quantized before each gemm.
    pub linear_dtype: DType,
    /// Price top-k from the curve measured point by point (otherwise from the uniform fit); both use the mean context.
    pub decode_topk_measured: bool,
    pub kernels: AttentionKernels,
    /// Heads the indexer's scoring kernel is priced with; None means the model's head count.
    pub scoring_heads: Option<u32>,
    /// The prefill rows the indexer scores are the batch's rows after the decode rows (vLLM puts decode requests first). False when it is
    /// not known which rows they are: scoring is sharded by context and the query comes from other ranks, or the engine's row order is
    /// unverified.
    pub prefill_rows_follow_decode: bool,
    /// The latent is in host memory, with a buffer per request on the GPU (SGLang HiSparse); None keeps it on the GPU.
    pub host_latent: Option<HostRowCache>,
}

#[derive(Clone, Copy)]
struct IndexerWeights {
    q_proj: Tensor,
    key_and_weights: Tensor,
    key_norm: Tensor,
}

/// Computed once by a layer with an indexer; the layers that share it (IndexShare) then use it as is.
#[derive(Clone, Copy, Stash)]
pub struct SelectedTokens {
    /// Selected indices [rows, index_topk].
    pub indices: Tensor,
    /// The query used for scoring [rows, heads·(head_dim + scale)], fp8: sent to the other ranks when the indexer is sharded by context.
    /// None when the indices came from the previous pipeline stage.
    pub indexer_query: Option<Tensor>,
    /// With the latent in host memory: the selected rows the buffers missed, which the layers that share the selection copy.
    pub missing_rows: Option<Tensor>,
}

/// Tensors the main path computes and attention needs.
struct Projected {
    input: Tensor,
    q_a: Tensor,
    query: Tensor,
    latent: Tensor,
    rope_key: Tensor,
}

#[derive(Clone)]
pub struct SparseMlaBlock {
    pub input_norm: Tensor,
    fused_qkv_a: Tensor,
    q_a_norm: Tensor,
    kv_a_norm: Tensor,
    q_b: Tensor,
    q_absorb: Tensor,
    v_up: Tensor,
    o_proj: Tensor,
    /// Only in layers that compute their own top-k.
    indexer_weights: Option<IndexerWeights>,
    /// The per-request latent buffer, with [`AttentionPath::host_latent`].
    latent_buffer: Option<Tensor>,
    indexer: TokenIndexer,
    /// The indexer as the scoring kernel sees it: only the head count can differ ([`AttentionPath::scoring_heads`]).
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
                // The engine fuses wk with the bf16 weights_proj, so it converts an fp8 wk to bf16 when it loads it.
                key_and_weights: dsl::parameter_converted_from(&format!("layers.{layer}.attention.indexer.key_and_weights.weight"),
                    vec![index_head_dim.clone() + index_heads.clone(), hidden], DType::Bf16, Some(path.linear_dtype)),
                key_norm: weight("indexer.key_norm", vec![index_head_dim.clone()], DType::Bf16),
            }),
            latent_buffer: path.host_latent.as_ref().map(|cache| cache.buffer(&format!("layers.{layer}.attention.latent_buffer"), kv_lora.clone() + rope.clone())),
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

    /// The same weights for a pass that launches one row per decode request, with its own top-k or sharing an earlier pass's.
    pub fn one_row_pass(&self, computes_index: bool) -> Self {
        SparseMlaBlock {
            indexer_weights: self.indexer_weights.filter(|_| computes_index),
            path: AttentionPath { verify_width: 1, ..self.path.clone() },
            ..self.clone()
        }
    }

    pub fn computes_index(&self) -> bool {
        self.indexer_weights.is_some()
    }

    fn linear(&self, name: &str, input: Tensor, weight: Tensor) -> Tensor {
        let input = if weight.dtype() == input.dtype() { input } else { op::fp8_per_token_group_quant(&format!("{name}_input_quant"), input, QUANT_GROUP, QUANT_SCALE_FORMAT) };
        op::gemm(name, input, weight.transposed(), GemmOutput::New)
    }

    /// Call on the attention batch, with inputs [rows, hidden]. Adds the previous sublayer's output to the residual stream,
    /// normalizes, then runs attention. selected holds the indices from the latest layer with an indexer; a layer that computes its own
    /// replaces it. Returns [PaddedTokens, hidden], not yet summed over the ranks that split the heads. A rank with no rows writes zero
    /// (except for the indexer's shards, see [`INDEXER_PREFILL`]).
    pub fn forward(&self, sublayer_output: Tensor, residual: Tensor, selected: &mut Option<SelectedTokens>) -> Tensor {
        let graph_rows = |value: Tensor, name: &str| dsl::view_with_rows(value, RowCountSource::PaddedTokens, name);
        let (sublayer_output, residual) = (graph_rows(sublayer_output, "attention.input_rows"), graph_rows(residual, "attention.residual_rows"));
        let input = dsl::when(&has_rows(RowCountSource::PaddedTokens), || op::residual_rms_norm("attention.input_add_rms_norm", sublayer_output, residual, self.input_norm));
        self.forward_normed(input, selected)
    }

    /// [`forward`](Self::forward) for an input that is already normalized (as part of the previous sublayer's all-reduce).
    pub fn forward_normed(&self, input: Tensor, selected: &mut Option<SelectedTokens>) -> Tensor {
        let input = dsl::view_with_rows(input, RowCountSource::PaddedTokens, "attention.normed_rows");
        let has_graph_rows = has_rows(RowCountSource::PaddedTokens);
        let projected = dsl::when(&has_graph_rows, || self.project(input));
        if let Some(weights) = &self.indexer_weights {
            let computed = self.select_tokens(weights, projected.input, projected.q_a);
            *selected = Some(SelectedTokens { missing_rows: self.admit_missing_rows(computed.indices), ..computed });
        }
        let indices = selected.expect("the first layer computes its own top-k").indices;
        let value = dsl::when(&has_rows(RowCountSource::Tokens), || self.attend(&projected, indices));
        let value = dsl::view_with_rows(value, RowCountSource::PaddedTokens, "attention.output_rows");
        dsl::when(&has_graph_rows, || self.linear("attention.o_proj", value, self.o_proj))
    }

    /// Loads the selected rows the requests' buffers miss from host memory, when the latent is there. The attention kernels do not name the
    /// cache they read, and still remap the indices, which the admission has already turned into slots.
    fn admit_missing_rows(&self, indices: Tensor) -> Option<Tensor> {
        let (cache, buffer) = (self.path.host_latent.as_ref()?, self.latent_buffer?);
        Some(op::host_row_cache_admit("attention.host_latent_admit", cache, indices, buffer))
    }

    /// The same for a layer that shares an earlier selection: that layer's rows only have to be copied. Call before its attention, on the
    /// attention batch.
    pub fn copy_missing_rows(&self, missing_rows: Tensor) {
        let (cache, buffer) = (self.path.host_latent.as_ref().expect("the latent is in host memory"), self.latent_buffer.expect("the latent is in host memory"));
        op::host_row_cache_copy("attention.host_latent_copy", cache, missing_rows, buffer);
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

    /// The part outside a broken graph: q_absorb, cache write, sparse attention, V-up. Returns [Tokens, heads·v_head].
    fn attend(&self, projected: &Projected, indices: Tensor) -> Tensor {
        let own_rows = |value: Tensor, name: &str| dsl::view_with_rows(value, RowCountSource::Tokens, &format!("attention.own_{name}"));
        let (query_nope, query_rope) = (own_rows(dsl::part(projected.query, "nope"), "query_nope"), own_rows(dsl::part(projected.query, "rope"), "query_rope"));
        let (latent, rope_key) = (own_rows(projected.latent, "latent"), own_rows(projected.rope_key, "rope_key"));
        let absorbed = batched_gemm("attention.q_absorb", query_nope, self.q_absorb);
        let (query, slots, attended) = if self.path.kernels == AttentionKernels::SglangFp8 {
            let quantized = op::mla_rope_quantize("attention.rope_quantize", absorbed, query_rope, latent, rope_key, self.heads.clone(), self.max_position.clone());
            op::mla_cache_append("attention.mla_cache_append", quantized.latent, quantized.rope_key, DType::Fp8E4m3, CACHE_BLOCK_SIZE, "plain");
            (quantized.query, indices, op::sparse_mla_prefill("attention.sparse_prefill", quantized.query, indices, self.heads.clone(), &self.sparse))
        } else {
            self.append_and_prefill(absorbed, query_rope, latent, rope_key, indices)
        };
        op::sparse_mla_spec_verify_with("attention.sparse_decode", query, slots, attended, self.heads.clone(), &self.sparse, self.path.verify_width, SparseDecodeContext::MeanPlusDeviation);
        batched_gemm("attention.v_up", attended, self.v_up)
    }

    /// vLLM: concat the query, write the latent to the cache, remap indices to slots, then sparse attention for the prefill requests.
    /// Returns (query, slots, prefill output).
    fn append_and_prefill(&self, absorbed: Tensor, query_rope: Tensor, latent: Tensor, rope_key: Tensor, indices: Tensor) -> (Tensor, Tensor, Tensor) {
        // One row is (latent, rope).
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
            AttentionKernels::SglangFp8 => unreachable!("query concat and index remap are part of other launches"),
            AttentionKernels::TrtllmFp8 => {
                let slots = op::sparse_index_remap("attention.index_remap", indices, self.path.max_model_len, CACHE_BLOCK_SIZE, self.path.verify_width);
                (slots, op::sparse_mla_prefill("attention.sparse_prefill", query, slots, self.heads.clone(), &self.sparse))
            }
            AttentionKernels::FlashMlaBf16 => {
                // An estimate from the bytes moved: reads int64 indices and one int32 block number per 128 indices, writes int32 slots.
                let selected = indices.last_dim();
                let read_bytes = selected.clone() * 8 + selected.clone() / Dim::lit(128) * 4;
                let slots = op::elementwise_with_bytes("attention.index_remap", &[indices], RowCountSource::Tokens, read_bytes, selected.clone() * 4, selected, DType::Fp32);
                (slots, op::sparse_mla_causal_tail_prefill("attention.sparse_prefill", query, slots, self.heads.clone(), &self.sparse))
            }
        };
        (query, slots, attended)
    }

    /// DSA indexer: selects index_topk tokens for each row.
    fn select_tokens(&self, weights: &IndexerWeights, input: Tensor, q_a: Tensor) -> SelectedTokens {
        let has_rows_here = has_rows(RowCountSource::Tokens);
        let (key, query, head_weights) = dsl::when(&has_rows(RowCountSource::PaddedTokens), || self.project_index_query(weights, input, q_a));
        let own_rows = |value: Tensor, name: &str| dsl::view_with_rows(value, RowCountSource::Tokens, &format!("indexer.own_{name}"));
        let (key, query, head_weights) = (own_rows(key, "key"), own_rows(query, "query"), own_rows(head_weights, "head_weights"));
        let indices = dsl::when(&has_rows_here, || self.append_index_key(key));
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
        SelectedTokens { indices, indexer_query: Some(query), missing_rows: None }
    }

    /// The rows that [`INDEXER_PREFILL`] scores.
    fn prefill_rows(&self, value: Tensor, name: &str) -> Tensor {
        if !self.path.prefill_rows_follow_decode {
            return dsl::on_batch(INDEXER_PREFILL, || dsl::view_with_rows(value, RowCountSource::Tokens, name));
        }
        let after_decode = dsl::view_rows_after(value, RowCountSource::DecodeRows, RowCountSource::PrefillTokens, &format!("{name}.after_decode"));
        dsl::on_batch(INDEXER_PREFILL, || dsl::view_leading_rows(after_decode, RowCountSource::Tokens, name))
    }

    /// Projection, RoPE, quantization. Returns (key, query, head weights).
    fn project_index_query(&self, weights: &IndexerWeights, input: Tensor, q_a: Tensor) -> (Tensor, Tensor, Tensor) {
        let indexer = &self.indexer;
        let (heads, head_dim) = (indexer.heads.clone(), indexer.head_dim.clone());
        let query = self.linear("indexer.q_proj", q_a, weights.q_proj);
        // One projection gives the key and a weight per indexer head.
        let packed = op::gemm("indexer.key_and_weights", input, weights.key_and_weights.transposed(), GemmOutput::New);
        dsl::define_parts(packed, &[("key", head_dim.clone()), ("weights", heads.clone())]);
        match self.path.kernels {
            AttentionKernels::SglangFp8 => {
                let (query, head_weights) = op::dsa_index_query_rope_quant("indexer.query_rope_quant", query, dsl::part(packed, "weights"), self.rope.clone());
                (dsl::part(packed, "key"), query, head_weights)
            }
            _ => self.rotate_and_quantize(weights, query, packed),
        }
    }

    /// Writes the index cache and clears the index buffer, which it returns.
    fn append_index_key(&self, key: Tensor) -> Tensor {
        let indexer = &self.indexer;
        op::dsa_index_cache_append("indexer.cache_append", key, indexer.cache);
        let index_bytes = Dim::param("index_topk", indexer.top_k) * 4;
        op::elementwise_with_bytes("indexer.topk_buffer_fill", &[], RowCountSource::Tokens, Dim::lit(0), index_bytes, Dim::param("index_topk", indexer.top_k), DType::Fp32)
    }

    /// vLLM's indexer preprocessing, one torch.compile kernel per step: key norm, RoPE of q and k, quantization of q, scales multiplied
    /// into the weights. Returns (key, quantized query, weight of each head).
    fn rotate_and_quantize(&self, weights: &IndexerWeights, query: Tensor, packed: Tensor) -> (Tensor, Tensor, Tensor) {
        let (heads, head_dim) = (self.indexer.heads.clone(), self.indexer.head_dim.clone());
        let bf16 = DType::Bf16.size_bytes();
        let key_bytes = head_dim.clone() * bf16;
        let key = op::elementwise_with_bytes("indexer.key_layer_norm", &[dsl::part(packed, "key"), weights.key_norm], RowCountSource::PaddedTokens, key_bytes.clone(), key_bytes,
            head_dim.clone(), DType::Bf16);
        // torch.compile also fuses the cat after RoPE: q and k are read and written whole, plus one cos/sin pair per rope element.
        let query_width = heads.clone() * head_dim.clone();
        let rotated_width = query_width.clone() + head_dim.clone();
        let rotated_bytes = rotated_width.clone() * bf16;
        let rotated = op::elementwise_with_bytes("indexer.rope", &[query, key], RowCountSource::PaddedTokens, rotated_bytes.clone() + self.rope.clone() * 2 * bf16, rotated_bytes,
            rotated_width, DType::Bf16);
        dsl::define_parts(rotated, &[("query", query_width.clone()), ("key", head_dim)]);
        // One fp32 scale per head, after the fp8 values.
        let scale_bytes = heads.clone() * DType::Fp32.size_bytes();
        let quantized = op::elementwise("indexer.q_quant", &[dsl::part(rotated, "query")], vec![query_width.clone() + scale_bytes.clone()], DType::Fp8E4m3);
        dsl::define_parts(quantized, &[("values", query_width), ("scales", scale_bytes)]);
        let head_weights = op::elementwise("indexer.weight_scale", &[dsl::part(packed, "weights"), dsl::part(quantized, "scales")], vec![heads], DType::Fp32);
        (dsl::part(rotated, "key"), quantized, head_weights)
    }

    /// Scores and top-k of the decode requests, written to their rows of indices.
    fn select_for_decode(&self, query: Tensor, head_weights: Tensor, indices: Tensor) {
        let indexer = &self.indexer;
        let decode = DecodeIndexing {
            rows_per_request: self.path.verify_width,
            tokens_per_key: 1,
            logits_context_mode: "uniform",
            topk_context_mode: if self.path.decode_topk_measured { "uniform_measured" } else { "uniform" },
            page_mapping: "unique_scattered",
        };
        let logits = op::paged_index_logits_decode("indexer.decode_logits", query, head_weights, &self.scoring, &decode);
        op::paged_index_topk_decode("indexer.decode_topk", logits, indices, indexer, &decode);
    }
}

