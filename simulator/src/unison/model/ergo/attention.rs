//! attention 子层：GQA，每四层一层全局（FP8 cache、没有位置编码），其余是 512 滑窗（bf16 cache）。残差流的行分在组内各 rank 上，
//! 投影前收齐、投影后散回。子层输出的夹心 norm 也在这里：它同时写出 FFN 的输入。

use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Extent, Tensor};
use crate::unison::op::{self, AttentionHeads, GemmOutput, PagedKvCache, RowsPerRank, VarlenAttentionHeads};

use super::batch::{
    has_rows, CACHED_PREFIX_ROWS, DECODE_LONG, DECODE_LONGEST, DECODE_MAIN, FUSED_GATHER_ROWS, FUSED_SCATTER_ROWS, GATHERED_ROWS, GATHERED_SHARD_ROWS,
    SCATTERED_ROWS, SCATTERED_SHARD_ROWS, SHARD_ROWS,
};
use super::model::{Deployment, GroupStream, SandwichNorm};

pub struct AttentionBlock {
    deployment: Deployment,
    /// None 是全局 attention。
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
            // 引擎的 `kv_cache_dtype_skip_layers = ["sliding_window"]`：滑窗层的 cache 不量化。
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

    /// 一个投影组的 attention 子层。
    pub fn forward(&self, stream: GroupStream) -> GroupStream {
        let query_width = self.heads.query_heads.clone() * self.heads.head_dim.clone();
        let kv_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone();
        let qkv = self.project_in(stream.hidden);
        dsl::define_parts(qkv, &[("query_key", query_width.clone() + kv_width.clone()), ("value", kv_width.clone())]);
        // Q、K 的 norm；滑窗层还有 rope，全局层没有，按同样的字节计价。
        let query_key = op::elementwise("qk_norm_rope", &[dsl::part(qkv, "query_key")], vec![query_width.clone() + kv_width.clone()], DType::Bf16);
        dsl::define_parts(query_key, &[("query", query_width), ("key", kv_width)]);
        let AttentionHeads { query_heads, kv_heads, head_dim } = self.heads.clone();
        let append_heads = VarlenAttentionHeads { query_heads, kv_heads, head_dim: head_dim.clone(), value_head_dim: head_dim };
        op::kv_cache_append("kv_append", dsl::part(query_key, "key"), dsl::part(qkv, "value"), &append_heads, &self.cache);
        let attended = self.attend(dsl::part(query_key, "query"));
        self.norm.forward("post_attn_norm", GroupStream { hidden: self.project_out(attended), ..stream })
    }

    /// 每个 rank 的行 → 全部行的 Q、K、V（这个 rank 的头）。
    fn project_in(&self, normed: Tensor) -> Tensor {
        let group = &self.deployment.row_group;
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

    /// 全部行的 attention 输出 → 每个 rank 的行。
    fn project_out(&self, attended: Tensor) -> Tensor {
        let group = &self.deployment.row_group;
        let project = || op::gemm("wo_gemm", dsl::view_with_rows(attended, SCATTERED_ROWS, "wo_input"), self.output.transposed(), GemmOutput::New);
        if group.rank_count == 1 {
            return dsl::view_with_rows(project(), SHARD_ROWS, "attention_output");
        }
        let scattered = dsl::when(&has_rows(SCATTERED_ROWS), || op::row_reduce_scatter("wo_rs", project(), RowsPerRank::Even(SCATTERED_SHARD_ROWS), SHARD_ROWS, group));
        let fuses = has_rows(FUSED_SCATTER_ROWS);
        let fused = dsl::when(&fuses, || op::fused_gemm_reduce_scatter("wo_fused_rs", attended, self.output, FUSED_SCATTER_ROWS, SHARD_ROWS, group));
        dsl::select(&fuses, fused, scattered, "attention_output")
    }

    /// decode 和 prefill 请求分开发射，各写输出里自己的行。
    fn attend(&self, query: Tensor) -> Tensor {
        let attended = dsl::uninitialized_activation("attended", query.shape(), DType::Bf16, false);
        let decode = |name: &str, query: Tensor, attended: Tensor| {
            op::paged_batch_decode(name, query, self.cache.dtype, attended, self.deployment.rows_per_request, self.sliding_window, None, &self.heads)
        };
        if self.sliding_window.is_some() {
            decode("attn_decode", query, attended);
        } else {
            // 请求按上下文长短分到三次发射，每次的行不相连。
            let launch = |batch: &'static str, name: &str| dsl::on_batch(batch, || {
                let rows = |value: Tensor, local: &str| dsl::view_with_rows(value, RowCountSource::PaddedTokens, &format!("{name}.{local}"));
                decode(name, rows(query, "query"), rows(attended, "attended"));
            });
            launch(DECODE_MAIN, "attn_decode");
            launch(DECODE_LONGEST, "attn_decode_tier0");
            launch(DECODE_LONG, "attn_decode_tier1");
            // prefill 的 kernel 只读 bf16：先把已缓存的 FP8 前缀还原。
            dsl::when(&has_rows(CACHED_PREFIX_ROWS), || {
                let cached_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone() * 2;
                // 之前的迭代写在 KV cache 里。
                let cached = dsl::input_port("cached_prefix", vec![Extent::BatchRows(CACHED_PREFIX_ROWS), Extent::Fixed(cached_width.clone())], self.cache.dtype, false);
                op::elementwise("prefill_kv_dequant", &[cached], vec![cached_width], DType::Bf16);
            });
        }
        op::paged_batch_prefill("attn_prefill", query, DType::Bf16, attended, self.sliding_window, &self.heads);
        attended
    }
}
