//! Attention shared by both residual layouts. Every fourth layer uses global attention and an FP8 cache.
//! Other layers use a sliding window, RoPE and a BF16 cache.

use kernel::bridge::DType;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Extent, Tensor};
use op::{self, AttentionHeads, PagedKvCache, VarlenAttentionHeads};

use super::batch::{has_rows, CACHED_PREFIX_ROWS, DECODE_LONG, DECODE_LONGEST, DECODE_MAIN};
use super::model::{Deployment, SandwichNorm};

pub struct AttentionBlock {
    rows_per_request: u32,
    /// None is global attention.
    sliding_window: Option<u32>,
    heads: AttentionHeads,
    cache: PagedKvCache,
    pub(super) qkv: Tensor,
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
            // The engine's `kv_cache_dtype_skip_layers = ["sliding_window"]`: sliding-window layers do not quantize their cache.
            cache: PagedKvCache {
                dtype: if is_global { DType::Fp8E4m3 } else { DType::Bf16 },
                block_size: deployment.kv_block_tokens,
                layout: "nhd".to_string(),
                scale_granularity: "tensor".to_string(),
            },
            qkv: weight("wqkv", vec![query_width.clone() + kv_width * 2, hidden.clone()]),
            output: weight("wo", vec![hidden, query_width]),
            norm: SandwichNorm::new(&format!("layers.{layer}.post_attn_norm"), deployment),
            heads,
            rows_per_request: deployment.rows_per_request,
        }
    }

    pub(super) fn attend_qkv(&self, qkv: Tensor) -> Tensor {
        let query_width = self.heads.query_heads.clone() * self.heads.head_dim.clone();
        let kv_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone();
        dsl::define_parts(qkv, &[("query_key", query_width.clone() + kv_width.clone()), ("value", kv_width.clone())]);
        // Q and K norm. Sliding-window layers also apply rope, global layers do not; both are priced at the same bytes.
        let query_key = op::elementwise("qk_norm_rope", &[dsl::part(qkv, "query_key")], vec![query_width.clone() + kv_width.clone()], DType::Bf16);
        dsl::define_parts(query_key, &[("query", query_width), ("key", kv_width)]);
        let AttentionHeads { query_heads, kv_heads, head_dim } = self.heads.clone();
        let append_heads = VarlenAttentionHeads { query_heads, kv_heads, head_dim: head_dim.clone(), value_head_dim: head_dim };
        op::kv_cache_append("kv_append", dsl::part(query_key, "key"), dsl::part(qkv, "value"), &append_heads, &self.cache);
        self.attend(dsl::part(query_key, "query"))
    }

    /// Decode and prefill requests launch separately and write their own rows of the output.
    fn attend(&self, query: Tensor) -> Tensor {
        let attended = dsl::uninitialized_activation("attended", query.shape(), DType::Bf16, false);
        let decode = |name: &str, query: Tensor, attended: Tensor| {
            op::paged_batch_decode(name, query, self.cache.dtype, attended, self.rows_per_request, self.sliding_window, None, &self.heads)
        };
        if self.sliding_window.is_some() {
            decode("attn_decode", query, attended);
        } else {
            // Requests are split over three launches by context length; the rows of a launch are not contiguous.
            let launch = |batch: &'static str, name: &str| dsl::on_batch(batch, || {
                let rows = |value: Tensor, local: &str| dsl::view_with_rows(value, RowCountSource::PaddedTokens, &format!("{name}.{local}"));
                decode(name, rows(query, "query"), rows(attended, "attended"));
            });
            launch(DECODE_MAIN, "attn_decode");
            launch(DECODE_LONGEST, "attn_decode_tier0");
            launch(DECODE_LONG, "attn_decode_tier1");
            // The prefill kernel reads only bf16, so the cached FP8 prefix is dequantized first.
            dsl::when(&has_rows(CACHED_PREFIX_ROWS), || {
                let cached_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone() * 2;
                // Written to the KV cache by earlier iterations.
                let cached = dsl::input_port("cached_prefix", vec![Extent::BatchRows(CACHED_PREFIX_ROWS), Extent::Fixed(cached_width.clone())], self.cache.dtype, false);
                op::elementwise("prefill_kv_dequant", &[cached], vec![cached_width], DType::Bf16);
            });
        }
        op::paged_batch_prefill("attn_prefill", query, DType::Bf16, attended, self.sliding_window, &self.heads);
        attended
    }
}
