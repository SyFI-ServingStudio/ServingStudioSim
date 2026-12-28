//! Sparse GQA (QSA): an indexer without weights of its own picks the token groups each row attends to, and attention reads only those.
//! The projections and norms run in the graph on the padded rows; the indexer and attention run outside it, on the padded rows only when
//! the full graph is replayed. In the target's layers and the first MTP pass a decode request has draft tokens + 1 rows, in the later
//! MTP passes one; the row count is a kernel config, given by query_len of [`SparseAttention::forward`].

use crate::unison::model::qwen4_exp::config::Qwen4ExpModelCfg;
use crate::unison::model::qwen4_exp::config::Qwen4ExpVllmParallel;
use crate::unison::op::compound::sparse_gqa_indexer::ring_tokens;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Extent, Tensor};
use crate::unison::op::{self, AttentionHeads, GemmOutput, PagedKvCache, SparseGqaDecode, SparseGqaIndexer};

use super::batch::{EAGER_ROWS, LAUNCHED_DECODES};
use super::{linear_weight, ACTIVATION};

/// The cooperative top-k for few rows (a CUDA kernel shipped with vLLM; SM100 has it).
const COOPERATIVE_TOPK_BACKENDS: &[&str] = &["vllm_cuda_cooperative"];

pub struct SparseAttention {
    qkv_proj: Tensor,
    index_proj: Tensor,
    o_proj: Tensor,
    raw_key_ring: Tensor,
    heads: AttentionHeads,
    rotary_dim: Dim,
    indexer: SparseGqaIndexer,
    cache: PagedKvCache,
    longest_query_len: u32,
}

impl SparseAttention {
    /// `weights` prefixes the weight names; `kv_block_size` is the page size set by the hybrid KV allocator.
    pub fn new(weights: &str, model: &Qwen4ExpModelCfg, parallel: &Qwen4ExpVllmParallel, kv_block_size: u32) -> Self {
        assert_eq!(model.indexer_kv_heads, 1, "the indexer kernels have only one key head");
        let hidden = Dim::param("hidden", model.hidden);
        let heads = AttentionHeads {
            query_heads: Dim::param("qsa_heads", model.qsa_heads),
            kv_heads: Dim::param("qsa_kv_heads", model.qsa_kv_heads),
            head_dim: Dim::param("qsa_head_dim", model.qsa_head_dim),
        };
        let query_width = heads.query_heads.clone() * heads.head_dim.clone();
        let kv_width = heads.kv_heads.clone() * heads.head_dim.clone();
        let index_width = (model.indexer_heads + model.indexer_kv_heads) * model.indexer_head_dim;
        let ring = ring_tokens(model.indexer_compress_ratio, parallel.draft_tokens);
        let ring_shape = vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(ring.into()), Extent::Fixed(model.indexer_head_dim.into())];
        SparseAttention {
            qkv_proj: linear_weight(&format!("{weights}.qsa.qkv_proj"), 2 * query_width.clone() + 2 * kv_width, hidden.clone()),
            index_proj: linear_weight(&format!("{weights}.qsa.index_qk_proj"), index_width.into(), hidden.clone()),
            o_proj: linear_weight(&format!("{weights}.qsa.o_proj"), hidden, query_width),
            raw_key_ring: dsl::request_state(&format!("{weights}.qsa.raw_key_ring"), ring_shape, ACTIVATION),
            heads,
            rotary_dim: model.rotary_dim.into(),
            indexer: SparseGqaIndexer {
                query_heads: model.indexer_heads,
                head_dim: model.indexer_head_dim,
                compress_ratio: model.indexer_compress_ratio,
                token_topk: model.indexer_token_topk,
                max_position_embeddings: model.max_position_embeddings,
                max_model_len: parallel.max_model_len,
                kv_block_size,
                cache_dtype: parallel.indexer_kv_dtype.dtype(),
                cooperative_topk_backends: COOPERATIVE_TOPK_BACKENDS.to_vec(),
            },
            cache: PagedKvCache { dtype: parallel.kv_cache_dtype.dtype(), block_size: kv_block_size, layout: "NHD".to_string(), scale_granularity: "tensor".to_string() },
            longest_query_len: parallel.draft_tokens + 1,
        }
    }

    pub fn forward(&self, input: Tensor, query_len: u32) -> Tensor {
        let query_width = self.heads.query_heads.clone() * self.heads.head_dim.clone();
        let kv_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone();
        let packed = op::gemm("qsa.qkv_proj", input, self.qkv_proj.transposed(), GemmOutput::New);
        // `--language-model-only` removes the multimodal sectioned RoPE.
        let rotated = op::qk_rms_norm_rope_gate("qsa.qk_norm_rope_gate", packed, &self.heads, self.rotary_dim.clone(), false);
        dsl::define_parts(rotated, &[("gate", query_width.clone()), ("query", query_width), ("key", kv_width.clone()), ("value", kv_width)]);
        let index_query_key = op::gemm("qsa.index_qk_proj", input, self.index_proj.transposed(), GemmOutput::New);

        let decode = SparseGqaDecode { query_len, longest_query_len: self.longest_query_len, launched_requests: LAUNCHED_DECODES };
        let selection = op::sparse_gqa_indexer("qsa.indexer", dsl::view_with_rows(index_query_key, EAGER_ROWS, "qsa.eager_index_query_key"), self.raw_key_ring, &self.indexer, decode);
        let [query, key, value] = ["query", "key", "value"].map(|part| dsl::view_with_rows(dsl::part(rotated, part), EAGER_ROWS, &format!("qsa.eager_{part}")));
        let attended = op::sparse_gqa_attention("qsa.attention", query, key, value, selection, &self.heads, &self.cache, self.indexer.compress_ratio, RowCountSource::PaddedTokens, decode);
        dsl::omitted_launch("qsa.output_gate", &[attended, dsl::part(rotated, "gate")], "the engine multiplies the attention output by the gate; the multiplication is not recorded");
        op::gemm("qsa.o_proj", attended, self.o_proj.transposed(), GemmOutput::New)
    }
}
