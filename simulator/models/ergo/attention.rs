//! Both residual layouts project the same local heads. The target attention variant owns
//! Q quantization, the cache write and both paged reads. The output is always BF16.

use kernel::bridge::DType;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Extent, Tensor};
use op::{self, AttentionHeads, DecodeWindow, PagedKvCache, VarlenAttentionHeads};

use super::batch::{has_rows, CACHED_PREFIX_ROWS, DECODE_LONG, DECODE_LONGEST, DECODE_MAIN};
use super::config::TargetAttention;
use super::model::{Deployment, SandwichNorm};

pub struct AttentionBlock {
    rows_per_request: u32,
    /// None is global attention.
    sliding_window: Option<u32>,
    heads: AttentionHeads,
    attention: TargetAttention,
    pub(super) qkv: Tensor,
    query_norm: Tensor,
    key_norm: Tensor,
    pub(super) output: Tensor,
    pub(super) norm: SandwichNorm,
}

impl AttentionBlock {
    pub fn new(layer: usize, deployment: &Deployment) -> Self {
        let model = &deployment.model;
        let is_global = (layer as u32 + 1).is_multiple_of(model.global_attention_every_n_layers);
        let ranks = Dim::param("tp", deployment.tensor_parallel_size);
        let heads = AttentionHeads {
            query_heads: Dim::param("heads", model.num_attention_heads) / ranks.clone(),
            kv_heads: Dim::param("kv_heads", model.num_key_value_heads) / ranks,
            head_dim: Dim::param("head_dim", model.head_dim),
        };
        let hidden = deployment.hidden.clone();
        let query_width = heads.query_heads.clone() * heads.head_dim.clone();
        let kv_width = heads.kv_heads.clone() * heads.head_dim.clone();
        let weight = |name: &str, shape: Vec<Dim>| dsl::parameter(&format!("layers.{layer}.attention.{name}.weight"), shape, DType::Bf16);
        AttentionBlock {
            sliding_window: (!is_global).then_some(model.local_attention_window),
            attention: deployment.attention,
            qkv: weight("wqkv", vec![query_width.clone() + kv_width * 2, hidden.clone()]),
            query_norm: dsl::parameter(&format!("layers.{layer}.attention.q_norm.weight"), vec![heads.head_dim.clone()], DType::Fp32),
            key_norm: dsl::parameter(&format!("layers.{layer}.attention.k_norm.weight"), vec![heads.head_dim.clone()], DType::Fp32),
            output: weight("wo", vec![hidden, query_width]),
            norm: SandwichNorm::new(&format!("layers.{layer}.post_attn_norm"), deployment),
            heads,
            rows_per_request: deployment.rows_per_request,
        }
    }

    pub(super) fn attend_qkv(&self, qkv: Tensor) -> Tensor {
        let query_width = self.heads.query_heads.clone() * self.heads.head_dim.clone();
        let kv_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone();
        dsl::variant("attention", self.attention, [
            (TargetAttention::MixedKv, &|| self.attend_mixed_kv(qkv, query_width.clone(), kv_width.clone())),
            (TargetAttention::PagedFp8, &|| self.attend_paged_fp8(qkv, query_width.clone(), kv_width.clone())),
        ])
    }

    fn attend_mixed_kv(&self, qkv: Tensor, query_width: Dim, kv_width: Dim) -> Tensor {
        dsl::define_parts(qkv, &[("query_key", query_width.clone() + kv_width.clone()), ("value", kv_width.clone())]);
        // Q and K norm. Sliding-window layers also apply rope, global layers do not; both are priced at the same bytes.
        let query_key = op::elementwise("qk_norm_rope", &[dsl::part(qkv, "query_key")], vec![query_width.clone() + kv_width.clone()], DType::Bf16);
        dsl::define_parts(query_key, &[("query", query_width), ("key", kv_width)]);
        self.mixed_kv(dsl::part(query_key, "query"), dsl::part(query_key, "key"), dsl::part(qkv, "value"))
    }

    /// SGLang normalizes q and k apart, each with a copy out of the QKV rows and a norm in place (`srt/models/ergo.py`, `_norm_heads`):
    /// four launches a layer in its B300 capture. Sliding-window layers then rotate both in one launch.
    fn attend_paged_fp8(&self, qkv: Tensor, query_width: Dim, kv_width: Dim) -> Tensor {
        dsl::define_parts(qkv, &[("query", query_width.clone()), ("key", kv_width.clone()), ("value", kv_width.clone())]);
        let normed = |part: &str, copy: &str, norm: &str, weight: Tensor, width: &Dim| {
            let rows = op::elementwise(copy, &[dsl::part(qkv, part)], vec![width.clone()], DType::Bf16);
            op::per_head_rms_norm(norm, rows, weight)
        };
        let mut query = normed("query", "q_copy", "q_norm", self.query_norm, &query_width);
        let mut key = normed("key", "k_copy", "k_norm", self.key_norm, &kv_width);
        if self.sliding_window.is_some() {
            let rotated = op::elementwise("qk_rope", &[query, key], vec![query_width.clone() + kv_width.clone()], DType::Bf16);
            dsl::define_parts(rotated, &[("query", query_width), ("key", kv_width)]);
            (query, key) = (dsl::part(rotated, "query"), dsl::part(rotated, "key"));
        }
        self.paged_fp8(query, key, dsl::part(qkv, "value"))
    }

    /// One batch of decode requests (including graph padding). The rows need not be contiguous.
    fn decode_batch(&self, batch: &'static str, name: &str, query: Tensor, kv_dtype: DType, attended: Tensor) {
        dsl::on_batch(batch, || {
            let rows = |value: Tensor, local: &str| dsl::view_with_rows(value, RowCountSource::PaddedTokens, &format!("{name}.{local}"));
            // SGLang passes cache_seqlens_int32 unchanged and sets window_left = 511.
            // The mixed-KV path only uses these sub-batches for global attention.
            let window = self.sliding_window.map_or(DecodeWindow::Global, DecodeWindow::Masked);
            op::paged_batch_decode(name, rows(query, "query"), kv_dtype, rows(attended, "attended"), self.rows_per_request, window, None, &self.heads);
        });
    }

    /// SGLang trtllm_mha uses the generation kernel for target verification (k + 1
    /// queries per request) and the context kernel for extends. Both read the FP8 pools.
    fn paged_fp8(&self, query: Tensor, key: Tensor, value: Tensor) -> Tensor {
        let query = op::fused_fp8_qkv_kv_cache("kv_append", query, key, value, &self.heads);
        let attended = dsl::uninitialized_activation("attended", query.shape(), DType::Bf16, false);
        let kv_dtype = self.attention.kv_dtype(self.sliding_window.is_none());
        self.decode_batch(DECODE_MAIN, "attn_decode", query, kv_dtype, attended);
        op::paged_batch_prefill("attn_prefill", query, kv_dtype, attended, self.sliding_window, &self.heads);
        attended
    }

    /// vLLM skips quantization on sliding-window layers, and converts a global cached prefix back to BF16 for prefill.
    fn mixed_kv(&self, query: Tensor, key: Tensor, value: Tensor) -> Tensor {
        let cache = PagedKvCache {
            dtype: self.attention.kv_dtype(self.sliding_window.is_none()),
            block_size: self.attention.block_tokens(),
            layout: "nhd".to_string(),
            scale_granularity: "tensor".to_string(),
        };
        let AttentionHeads { query_heads, kv_heads, head_dim } = self.heads.clone();
        let append_heads = VarlenAttentionHeads { query_heads, kv_heads, head_dim: head_dim.clone(), value_head_dim: head_dim };
        op::kv_cache_append("kv_append", key, value, &append_heads, &cache);

        let attended = dsl::uninitialized_activation("attended", query.shape(), DType::Bf16, false);
        if self.sliding_window.is_some() {
            op::paged_batch_decode("attn_decode", query, cache.dtype, attended, self.rows_per_request, self.sliding_window, None, &self.heads);
        } else {
            self.decode_batch(DECODE_MAIN, "attn_decode", query, cache.dtype, attended);
            self.decode_batch(DECODE_LONGEST, "attn_decode_tier0", query, cache.dtype, attended);
            self.decode_batch(DECODE_LONG, "attn_decode_tier1", query, cache.dtype, attended);
            // The prefill kernel reads only bf16, so the cached FP8 prefix is dequantized first.
            dsl::when(&has_rows(CACHED_PREFIX_ROWS), || {
                let cached_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone() * 2;
                // Written to the KV cache by earlier iterations.
                let cached = dsl::input_port("cached_prefix", vec![Extent::BatchRows(CACHED_PREFIX_ROWS), Extent::Fixed(cached_width.clone())], cache.dtype, false);
                op::elementwise("prefill_kv_dequant", &[cached], vec![cached_width], DType::Bf16);
            });
        }
        op::paged_batch_prefill("attn_prefill", query, DType::Bf16, attended, self.sliding_window, &self.heads);
        attended
    }
}
