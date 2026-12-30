//! The attention sublayer: GQA. Every fourth layer is global (FP8 cache, no position encoding), the others use a 512 sliding window (bf16
//! cache). The residual stream's rows are split over the group's ranks: gathered before the projection, scattered after it. The sandwich
//! norm after the sublayer is here too; it also writes the FFN's input.

use kernel::bridge::DType;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Extent, Tensor};
use op::{self, AttentionHeads, GemmOutput, PagedKvCache, RowsPerRank, VarlenAttentionHeads};

use super::batch::{
    has_rows, CACHED_PREFIX_ROWS, DECODE_LONG, DECODE_LONGEST, DECODE_MAIN, FUSED_GATHER_ROWS, FUSED_SCATTER_ROWS, GATHERED_ROWS, GATHERED_SHARD_ROWS,
    SCATTERED_ROWS, SCATTERED_SHARD_ROWS, SHARD_ROWS,
};
use super::model::{Deployment, GroupStream, SandwichNorm};

pub struct AttentionBlock {
    deployment: Deployment,
    /// None is global attention.
    sliding_window: Option<u32>,
    heads: AttentionHeads,
    cache: PagedKvCache,
    qkv: Tensor,
    output: Tensor,
    norm: SandwichNorm,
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
            deployment: deployment.clone(),
        }
    }

    /// The attention sublayer of one projection group.
    pub fn forward(&self, stream: GroupStream) -> GroupStream {
        let query_width = self.heads.query_heads.clone() * self.heads.head_dim.clone();
        let kv_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone();
        let qkv = self.project_in(stream.hidden);
        dsl::define_parts(qkv, &[("query_key", query_width.clone() + kv_width.clone()), ("value", kv_width.clone())]);
        // Q and K norm. Sliding-window layers also apply rope, global layers do not; both are priced at the same bytes.
        let query_key = op::elementwise("qk_norm_rope", &[dsl::part(qkv, "query_key")], vec![query_width.clone() + kv_width.clone()], DType::Bf16);
        dsl::define_parts(query_key, &[("query", query_width), ("key", kv_width)]);
        let AttentionHeads { query_heads, kv_heads, head_dim } = self.heads.clone();
        let append_heads = VarlenAttentionHeads { query_heads, kv_heads, head_dim: head_dim.clone(), value_head_dim: head_dim };
        op::kv_cache_append("kv_append", dsl::part(query_key, "key"), dsl::part(qkv, "value"), &append_heads, &self.cache);
        let attended = self.attend(dsl::part(query_key, "query"));
        self.norm.forward("post_attn_norm", GroupStream { hidden: self.project_out(attended), ..stream })
    }

    /// Each rank's rows → Q, K, V of all rows (this rank's heads).
    fn project_in(&self, normed: Tensor) -> Tensor {
        let group = &self.deployment.row_group;
        if self.deployment.replicated {
            return op::gemm("wqkv_gemm", normed, self.qkv.transposed(), GemmOutput::New);
        }
        let project = |rows: Tensor| {
            let qkv = op::gemm("wqkv_gemm", rows, self.qkv.transposed(), GemmOutput::New);
            dsl::view_with_rows(qkv, RowCountSource::PaddedTokens, "wqkv_output")
        };
        if group.rank_count == 1 {
            return project(dsl::view_with_rows(normed, GATHERED_ROWS, "wqkv_input"));
        }
        let gathered = dsl::when(&has_rows(GATHERED_ROWS), || {
            project(op::row_all_gather("wqkv_ag", &[normed], RowsPerRank::Even(GATHERED_SHARD_ROWS), GATHERED_ROWS, group))
        });
        let fuses = has_rows(FUSED_GATHER_ROWS);
        let fused = dsl::when(&fuses, || op::fused_all_gather_gemm("wqkv_fused_ag", normed, self.qkv, FUSED_GATHER_ROWS, RowCountSource::PaddedTokens, group));
        dsl::select(&fuses, fused, gathered, "qkv")
    }

    /// Attention output of all rows → each rank's rows.
    fn project_out(&self, attended: Tensor) -> Tensor {
        let group = &self.deployment.row_group;
        if self.deployment.replicated {
            let partial = op::gemm(
                "wo_gemm",
                attended,
                self.output.transposed(),
                GemmOutput::New,
            );
            return super::replicated::reduce("wo_ar", partial, self.deployment.group());
        }
        let project = || op::gemm("wo_gemm", dsl::view_with_rows(attended, SCATTERED_ROWS, "wo_input"), self.output.transposed(), GemmOutput::New);
        if group.rank_count == 1 {
            return dsl::view_with_rows(project(), SHARD_ROWS, "attention_output");
        }
        let scattered = dsl::when(&has_rows(SCATTERED_ROWS), || op::row_reduce_scatter("wo_rs", project(), RowsPerRank::Even(SCATTERED_SHARD_ROWS), SHARD_ROWS, group));
        let fuses = has_rows(FUSED_SCATTER_ROWS);
        let fused = dsl::when(&fuses, || op::fused_gemm_reduce_scatter("wo_fused_rs", attended, self.output, FUSED_SCATTER_ROWS, SHARD_ROWS, group));
        dsl::select(&fuses, fused, scattered, "attention_output")
    }

    /// Decode and prefill requests launch separately and write their own rows of the output.
    fn attend(&self, query: Tensor) -> Tensor {
        let attended = dsl::uninitialized_activation("attended", query.shape(), DType::Bf16, false);
        let decode = |name: &str, query: Tensor, attended: Tensor| {
            op::paged_batch_decode(name, query, self.cache.dtype, attended, self.deployment.rows_per_request, self.sliding_window, None, &self.heads)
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
